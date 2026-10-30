#include "bench_launcher.hpp"
#include "pointer_chase_info.hpp"

#include <chrono>

namespace
{
    struct NormalizedSize
    {
        size_t n_elements = 0;
        size_t n_bytes = 0;
        bool valid = false;
    };

    struct AllocationPhase
    {
        void *ptr = nullptr;
        double time_us = 0.0;
    };

    struct PreparationPhase
    {
        double initialization_time_us = 0.0;
        double cache_flush_time_us = 0.0;
        double prefetch_time_us = 0.0;
    };

    static NormalizedSize normalize_size(size_t requested_bytes)
    {
        NormalizedSize size;

        if (requested_bytes < sizeof(bench::data_t))
        {
            return size;
        }

        size.n_elements = requested_bytes / sizeof(bench::data_t);
        size.n_bytes = size.n_elements * sizeof(bench::data_t);
        size.valid = true;

        return size;
    }

    static bool uses_random_access(const ExperimentCase &exp)
    {
        switch (exp.mode)
        {
        case ExperimentMode::SingleDevice:
            return exp.single_device.pattern == AccessPattern::Random;
        case ExperimentMode::ProducerConsumer:
            return exp.producer_consumer.consumer_pattern == AccessPattern::Random;
        case ExperimentMode::ExplicitCopy:
            return exp.explicit_copy.direction == CopyDirection::H2DThenGPURead &&
                   exp.explicit_copy.consumer_pattern == AccessPattern::Random;
        }

        return false;
    }

    static const RandomAccessPlan &require_random_plan(
        const RandomAccessPlan *random_plan)
    {
        if (random_plan == nullptr)
        {
            throw std::runtime_error("Random access requires a prepared plan");
        }

        return *random_plan;
    }

    static size_t default_pointer_chase_chains(
        const ExperimentCase &exp,
        size_t n,
        const GPULaunchConfig &gpu_config)
    {
        if (n == 0)
        {
            return 0;
        }

        if (exp.pointer_chase_chains > 0)
        {
            const size_t workers = std::min(exp.pointer_chase_chains, n);
            if (access_device_for_case(exp) == AccessDevice::GPU &&
                workers > static_cast<size_t>(gpu_config.grid_size) * gpu_config.block_size)
            {
                throw std::runtime_error("Pointer-chase worker count exceeds GPU launch capacity");
            }
            return workers;
        }

        if (access_device_for_case(exp) == AccessDevice::CPU)
        {
            return std::min(
                n,
                static_cast<size_t>(std::max<uint32_t>(1, exp.cpu_threads)));
        }

        const size_t launched_threads =
            static_cast<size_t>(gpu_config.grid_size) *
            static_cast<size_t>(gpu_config.block_size);
        const size_t minimum_chain_length = 1024;
        const size_t length_limited_chains =
            std::max<size_t>(1, n / minimum_chain_length);

        return std::min(
            n,
            std::min(std::max<size_t>(1, launched_threads), length_limited_chains));
    }

    static RandomAccessPlan make_random_access_plan(
        const ExperimentCase &exp,
        size_t n,
        const GPULaunchConfig &gpu_config)
    {
        if (!uses_random_access(exp))
        {
            throw std::runtime_error("Random plan requested for non-random case");
        }

        RandomAccessPlan plan;
        plan.kernel = exp.random_kernel;

        if (plan.kernel == RandomKernel::Shuffle)
        {
            plan.shuffle_indices = make_random_indices(n, exp.random_seed);
            return plan;
        }

        if (plan.kernel == RandomKernel::PointerChase)
        {
            plan.pointer_chase = make_pointer_chase_plan(
                n,
                exp.random_seed,
                default_pointer_chase_chains(exp, n, gpu_config),
                exp.pointer_chase_layout,
                exp.pointer_chase_chunk_size / sizeof(bench::data_t));
            return plan;
        }

        throw std::runtime_error("Random case has no random kernel selected");
    }

    static BenchmarkRow make_initial_row(const ExperimentCase &exp,
                                         int repetition,
                                         bool warmup)
    {
        BenchmarkRow row;

        row.experiment_mode = experiment_mode_to_string(exp.mode);
        row.allocator = allocator_to_string(exp.allocator);
        row.access_device = device_to_string(access_device_for_case(exp));
        row.random_kernel = random_kernel_to_string(exp.random_kernel);
        row.cpu_threads = exp.cpu_threads;
        row.access_repeats = exp.access_repeats;
        row.cpu_read_kernel = cpu_read_kernel_to_string(exp.cpu_read_kernel);
        row.access_pattern = access_label_for_case(exp);
        row.touch_mode = touch_mode_to_string(touch_mode_for_case(exp));
        row.managed_policy = managed_policy_to_string(managed_policy_for_case(exp));
        if (exp.mode == ExperimentMode::ExplicitCopy)
            row.copy_buffer_mode = copy_buffer_mode_to_string(exp.explicit_copy.buffer_mode);

        row.size_bytes = exp.size_bytes;
        row.size_label = size_label(exp.size_bytes);

        row.repetition = repetition;
        row.warmup = warmup;
        row.random_seed = exp.random_seed;

        return row;
    }

    static void fill_memory_info(BenchmarkRow &row)
    {
        SparkMemoryInfo spark_mem = read_spark_memory_info();
        CudaMemoryInfo cuda_mem = read_cuda_memory_info();

        row.spark_mem_available_kb = spark_mem.mem_available_kb;
        row.spark_swap_free_kb = spark_mem.swap_free_kb;
        row.spark_estimated_allocatable_kb = spark_mem.estimated_allocatable_kb();

        row.cuda_mem_free_bytes = cuda_mem.free_bytes;
        row.cuda_mem_total_bytes = cuda_mem.total_bytes;
    }

    static AllocationPhase allocate_phase(MemAllocator allocator, size_t bytes)
    {
        AllocationPhase phase;

        double t0 = now_us();

        phase.ptr = allocate_memory(allocator, bytes);

        if (allocator != MemAllocator::Malloc && !is_host_mapping(allocator))
        {
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        double t1 = now_us();

        phase.time_us = t1 - t0;

        return phase;
    }

    static double free_phase(MemAllocator allocator, void *&raw_ptr, size_t bytes)
    {
        if (raw_ptr == nullptr)
        {
            return 0.0;
        }

        double f0 = now_us();

        free_memory(allocator, raw_ptr, bytes);
        raw_ptr = nullptr;

        if (allocator != MemAllocator::Malloc && !is_host_mapping(allocator))
        {
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        double f1 = now_us();

        return f1 - f0;
    }

    static GPULaunchConfig make_optional_gpu_config(AccessDevice device)
    {
        if (device == AccessDevice::GPU)
        {
            return make_gpu_launch_config();
        }

        return GPULaunchConfig{};
    }

    static double initialize_memory(bench::data_t *data,
                                   size_t n,
                                   AccessDevice initializer,
                                   const GPULaunchConfig &gpu_config,
                                   uint32_t cpu_threads)
    {
        if (initializer == AccessDevice::CPU)
        {
            const double t0 = now_us();
            cpu_sequential_write(data, n, std::max<uint32_t>(1, cpu_threads));
            const double t1 = now_us();
            return t1 - t0;
        }

        double elapsed_time_us = 0.0;
        gpu_initialize_timed(data, n, gpu_config, &elapsed_time_us);
        return elapsed_time_us;
    }

    static double prefetch_managed_memory(bench::data_t *data, size_t bytes, ManagedPolicy managed_policy)
    {
        if (managed_policy != ManagedPolicy::PrefetchToCPU &&
            managed_policy != ManagedPolicy::PrefetchToGPU)
        {
            return 0.0;
        }

        // It uses a dedicated stream and synchronize only that stream, rather than synchronizing the whole device
        cudaStream_t stream{};
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        cudaMemLocation location{};

        if (managed_policy == ManagedPolicy::PrefetchToCPU)
        {
            location.type = cudaMemLocationTypeHost;
            location.id = 0; // Ignored for cudaMemLocationTypeHost.
        }
        else if (managed_policy == ManagedPolicy::PrefetchToGPU)
        {
            int device_id = 0;
            int concurrent_managed_access = 0;

            CUDA_CHECK(cudaGetDevice(&device_id));
            // Prefetching to a GPU requires "cudaDevAttrConcurrentManagedAccess" capability
            CUDA_CHECK(cudaDeviceGetAttribute(&concurrent_managed_access, cudaDevAttrConcurrentManagedAccess, device_id));

            if (!concurrent_managed_access)
            {
                CUDA_CHECK(cudaStreamDestroy(stream));
                throw std::runtime_error("PrefetchToGPU requires cudaDevAttrConcurrentManagedAccess != 0");
            }

            location.type = cudaMemLocationTypeDevice;
            location.id = device_id;
        }

        const double t0 = now_us();

        CUDA_CHECK(cudaMemPrefetchAsync(data, bytes, location, 0, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const double t1 = now_us();

        CUDA_CHECK(cudaStreamDestroy(stream));

        return t1 - t0;
    }

    static PreparationPhase prepare_single_device_memory(
        bench::data_t *data,
        size_t n,
        size_t bytes,
        const ExperimentCase &exp,
        const GPULaunchConfig &gpu_config)
    {
        PreparationPhase phase;
        const AccessDevice device = exp.single_device.device;
        const TouchMode touch_mode = exp.single_device.touch_mode;
        const AccessOp op = exp.single_device.op;

        if (op == AccessOp::Read && touch_mode == TouchMode::Cold)
        {
            if (device != AccessDevice::GPU)
            {
                throw std::runtime_error("Cold reads are only supported for GPU access");
            }

            if (exp.allocator == MemAllocator::CudaMalloc)
            {
                // cudaMalloc memory cannot be initialized by the CPU. Make
                // the data valid with the GPU, then evict it before reading.
                phase.initialization_time_us = initialize_memory(
                    data,
                    n,
                    AccessDevice::GPU,
                    gpu_config,
                    exp.cpu_threads);
                gpu_flush_cache_timed(gpu_config, &phase.cache_flush_time_us);
            }
            else
            {
                // Host-backed and managed allocations are initialized by the
                // CPU so managed GPU reads can observe CPU-resident pages.
                phase.initialization_time_us = initialize_memory(
                    data,
                    n,
                    AccessDevice::CPU,
                    gpu_config,
                    exp.cpu_threads);
            }
        }
        else if (touch_mode == TouchMode::Warm)
        {
            phase.initialization_time_us = initialize_memory(
                data,
                n,
                device,
                gpu_config,
                exp.cpu_threads);
        }

        if (exp.allocator == MemAllocator::CudaMallocManaged)
        {
            phase.prefetch_time_us = prefetch_managed_memory(
                data,
                bytes,
                exp.single_device.managed_policy);
        }

        return phase;
    }

    static bench::data_t run_cpu_access_phase(bench::data_t *data,
                                              size_t n,
                                              AccessPattern pattern,
                                              AccessOp op,
                                              TouchMode touch_mode,
                                              uint32_t access_repeats,
                                              CpuReadKernel cpu_read_kernel,
                                              double *access_time_us,
                                              uint32_t cpu_threads,
                                              const RandomAccessPlan *random_plan)
    {
        if (access_time_us == nullptr)
        {
            throw std::runtime_error("run_cpu_access_phase received null access_time_us pointer");
        }

        if (pattern == AccessPattern::Sequential && op == AccessOp::Write)
        {
            double a0 = now_us();
            bench::data_t checksum = cpu_sequential_write(data, n, cpu_threads);
            double a1 = now_us();
            *access_time_us = a1 - a0;
            return checksum;
        }

        if (pattern == AccessPattern::Sequential && op == AccessOp::Read)
        {
            if (touch_mode == TouchMode::Cold)
            {
                cpu_sequential_write(data, n, cpu_threads);
            }

            double a0 = now_us();
            bench::data_t checksum = 0;
            if (cpu_read_kernel == CpuReadKernel::CacheAware)
            {
                checksum = cpu_sequential_read_cache_aware(data, n, cpu_threads, access_repeats);
            }
            else
            {
                for (uint32_t repeat = 0; repeat < access_repeats; ++repeat)
                {
                    checksum += cpu_sequential_read(data, n, cpu_threads);
                }
            }
            double a1 = now_us();
            *access_time_us = a1 - a0;
            return checksum;
        }

        if (pattern == AccessPattern::Random && op == AccessOp::Read)
        {
            if (touch_mode == TouchMode::Cold)
            {
                cpu_sequential_write(data, n, cpu_threads);
            }

            const RandomAccessPlan &plan = require_random_plan(random_plan);

            if (cpu_read_kernel == CpuReadKernel::CacheAware)
            {
                throw std::runtime_error("cache_aware CPU read kernel only supports sequential_read");
            }

            double a0 = now_us();
            bench::data_t checksum = 0;
            if (plan.kernel == RandomKernel::Shuffle)
            {
                for (uint32_t repeat = 0; repeat < access_repeats; ++repeat)
                {
                    checksum += cpu_random_read(
                        data,
                        plan.shuffle_indices,
                        cpu_threads);
                }
            }
            else if (plan.kernel == RandomKernel::PointerChase)
            {
                checksum = cpu_pointer_chase_read(
                    data,
                    plan.pointer_chase,
                    cpu_threads,
                    access_repeats);
            }
            else
            {
                throw std::runtime_error("Unsupported CPU random kernel");
            }
            double a1 = now_us();
            *access_time_us = a1 - a0;
            return checksum;
        }

        if (pattern == AccessPattern::Random && op == AccessOp::Write)
        {
            const RandomAccessPlan &plan = require_random_plan(random_plan);

            double a0 = now_us();
            bench::data_t checksum = 0;
            if (plan.kernel == RandomKernel::Shuffle)
            {
                checksum = cpu_random_write(
                    data,
                    plan.shuffle_indices,
                    cpu_threads);
            }
            else if (plan.kernel == RandomKernel::PointerChase)
            {
                checksum = cpu_pointer_chase_write(
                    data,
                    plan.pointer_chase,
                    cpu_threads);
            }
            else
            {
                throw std::runtime_error("Unsupported CPU random kernel");
            }
            double a1 = now_us();
            *access_time_us = a1 - a0;
            return checksum;
        }

        throw std::runtime_error("Unsupported CPU access pattern/op");
    }

    static bench::data_t run_gpu_access_phase(bench::data_t *data,
                                              size_t n,
                                              AccessPattern pattern,
                                              AccessOp op,
                                              uint32_t access_repeats,
                                              const GPULaunchConfig &gpu_config,
                                              double *access_time_us,
                                              const RandomAccessPlan *random_plan,
                                              double *kernel_time_us)
    {


        return gpu_run_access(
            data,
            n,
            pattern,
            op,
            access_repeats,
            random_plan,
            gpu_config,
            access_time_us,
            kernel_time_us);
    }

    static void run_producer_phase(bench::data_t *data,
                                  size_t n,
                                  const ExperimentCase &exp,
                                  const GPULaunchConfig &gpu_config,
                                  double *producer_time_us)
    {
        if (producer_time_us == nullptr)
        {
            throw std::runtime_error("run_producer_phase received null producer_time_us pointer");
        }

        if (exp.producer_consumer.producer == AccessDevice::CPU)
        {
            double p0 = now_us();
            cpu_sequential_write(data, n, exp.cpu_threads);
            double p1 = now_us();
            *producer_time_us = p1 - p0;
            return;
        }

        if (exp.producer_consumer.producer == AccessDevice::GPU)
        {
            gpu_initialize_timed(data, n, gpu_config, producer_time_us);
            return;
        }

        throw std::runtime_error("Unsupported producer device");
    }

    static bench::data_t run_access_phase(bench::data_t *data,
                                          size_t n,
                                          const ExperimentCase &exp,
                                          AccessDevice device,
                                          uint32_t cpu_threads,
                                          TouchMode touch_mode,
                                          const GPULaunchConfig &gpu_config,
                                          double *access_time_us,
                                          const RandomAccessPlan *random_plan,
                                          double *kernel_time_us = nullptr)
    {
        if (exp.mode == ExperimentMode::ProducerConsumer)
        {
            const AccessPattern consumer_pattern = exp.producer_consumer.consumer_pattern;

            if (exp.producer_consumer.producer == AccessDevice::CPU &&
                exp.producer_consumer.consumer == AccessDevice::GPU)
            {

                return gpu_run_access(
                    data,
                    n,
                    consumer_pattern,
                    AccessOp::Read,
                    1,
                    random_plan,
                    gpu_config,
                    access_time_us);
            }

            if (exp.producer_consumer.producer == AccessDevice::GPU &&
                exp.producer_consumer.consumer == AccessDevice::CPU)
            {

                double a0 = now_us();
                bench::data_t checksum = 0;

                if (consumer_pattern == AccessPattern::Random)
                {
                    const RandomAccessPlan &plan = require_random_plan(random_plan);
                    if (plan.kernel == RandomKernel::Shuffle)
                    {
                        checksum = cpu_random_read(
                            data,
                            plan.shuffle_indices,
                            cpu_threads);
                    }
                    else if (plan.kernel == RandomKernel::PointerChase)
                    {
                        checksum = cpu_pointer_chase_read(
                            data,
                            plan.pointer_chase,
                            cpu_threads,
                            1);
                    }
                    else
                    {
                        throw std::runtime_error("Unsupported CPU random kernel");
                    }
                }
                else
                {
                    checksum = cpu_read_gpu_written(data, n, cpu_threads);
                }

                double a1 = now_us();
                *access_time_us = a1 - a0;
                return checksum;
            }

            throw std::runtime_error("Unsupported producer-consumer access case");
        }

        if (exp.mode != ExperimentMode::SingleDevice)
        {
            throw std::runtime_error("run_access_phase received non-access experiment case");
        }

        if (device == AccessDevice::CPU)
        {
            return run_cpu_access_phase(
                data,
                n,
                exp.single_device.pattern,
                exp.single_device.op,
                touch_mode,
                exp.access_repeats,
                exp.cpu_read_kernel,
                access_time_us,
                cpu_threads,
                random_plan);
        }

        if (device == AccessDevice::GPU)
        {
            return run_gpu_access_phase(
                data,
                n,
                exp.single_device.pattern,
                exp.single_device.op,
                exp.access_repeats,
                gpu_config,
                access_time_us,
                random_plan,
                kernel_time_us);
        }

        throw std::runtime_error("Unsupported access device");
    }

    static double compute_bandwidth_gb_s(size_t bytes, uint32_t access_repeats, double access_time_us)
    {
        if (access_time_us <= 0.0)
        {
            return 0.0;
        }

        double seconds = access_time_us / 1e6;
        double effective_bytes = static_cast<double>(bytes) * static_cast<double>(access_repeats);

        return effective_bytes / seconds / 1e9;
    }

    static void print_progress(const BenchmarkRow &row,
                               int repetition,
                               bool is_warmup,
                               bool verbose,
                               int case_num,
                               int total_cases)
    {
        if (!verbose)
        {
            // Compact output
            if (case_num % 50 == 0 || case_num == total_cases)
            {
                std::cout << "Progress: " << case_num << " / " << total_cases;
                if (row.status != "ok")
                {
                    std::cout << " [FAILED: " << row.status << "]";
                }
                std::cout << "\n";
            }
            return;
        }

        // Verbose output (original detailed format)
        std::cout << row.allocator << " "
                  << row.access_device << " "
                  << row.access_pattern << " "
                  << row.touch_mode << " "
                  << row.managed_policy << " "
                  << "copy_buffer_mode=" << row.copy_buffer_mode << " "
                  << "access_repeats=" << row.access_repeats << " "
                  << "cpu_read_kernel=" << row.cpu_read_kernel << " "
                  << "random_kernel=" << row.random_kernel << " "
                  << "pointer_chase_chains=" << row.pointer_chase_chains << " "
                  << row.size_label << " "
                  << "seed=" << row.random_seed << " "
                  << "rep=" << repetition << " "
                  << "warmup=" << (is_warmup ? "true" : "false") << " "
                  << "h2d_us=" << row.h2d_time_us << " "
                  << "d2h_us=" << row.d2h_time_us << " "
                  << "prefetch_us=" << row.prefetch_time_us << " "
                  << "initialization_us=" << row.initialization_time_us << " "
                  << "cache_flush_us=" << row.cache_flush_time_us << " "
                  << "access_us=" << row.access_time_us << " "
                  << "bandwidth_GB_s=" << row.bandwidth_gb_s << " ";

        if (row.experiment_mode == "producer_consumer")
        {
            std::cout << "producer_us=" << row.producer_time_us << " "
                      << "consumer_us=" << row.consumer_time_us << " "
                      << "end_to_end_us=" << row.end_to_end_time_us << " "
                      << "producer_bandwidth_GB_s=" << row.producer_bandwidth_gb_s << " "
                      << "consumer_bandwidth_GB_s=" << row.consumer_bandwidth_gb_s << " "
                      << "end_to_end_GB_s=" << row.end_to_end_throughput_gb_s << " ";
        }

        std::cout << "status=" << row.status << "\n";
    }

    static void print_experiment_case(const ExperimentCase &exp)
    {
        std::cout << "  "
                  << allocator_to_string(exp.allocator) << ","
                  << device_to_string(access_device_for_case(exp)) << ","
                  << "cpu_threads=" << exp.cpu_threads << ","
                  << "access_repeats=" << exp.access_repeats << ","
                  << "cpu_read_kernel=" << cpu_read_kernel_to_string(exp.cpu_read_kernel) << ","
                  << "random_kernel=" << random_kernel_to_string(exp.random_kernel) << ","
                  << "pointer_chase_chains=" << exp.pointer_chase_chains << ","
                  << "pointer_chase_layout=" << pointer_chase_layout_to_string(exp.pointer_chase_layout) << ","
                  << "pointer_chase_chunk_size=" << exp.pointer_chase_chunk_size << ","
                  << access_label_for_case(exp) << ","
                  << touch_mode_to_string(touch_mode_for_case(exp)) << ","
                  << managed_policy_to_string(managed_policy_for_case(exp)) << ","
                  << size_label(exp.size_bytes) << ","
                  << "copy_buffer_mode=" << (exp.mode == ExperimentMode::ExplicitCopy
                      ? copy_buffer_mode_to_string(exp.explicit_copy.buffer_mode) : "not_applicable") << ","
                  << "seed=" << exp.random_seed << ","
                  << "\n";
    }

    static void print_dry_run_plan(const BenchmarkConfig &config,
                                   const std::vector<ExperimentCase> &cases)
    {
        int runs_per_case = config.warmup + config.reps;
        size_t total_rows = cases.size() * static_cast<size_t>(runs_per_case);

        std::cout << "Dry run: no benchmark kernels will be executed.\n";
        std::cout << "\n";
        std::cout << "Warmup repetitions per case:   " << config.warmup << '\n';
        std::cout << "Measured repetitions per case: " << config.reps << '\n';
        std::cout << "Runs per case:                 " << runs_per_case << '\n';
        std::cout << "Generated experiment cases:    " << cases.size() << '\n';
        std::cout << "Total CSV rows if executed:    " << total_rows << '\n';
        std::cout << "Output CSV:                    " << config.output_csv << '\n';
        std::cout << '\n';
        std::cout << "Experiment cases:\n";

        for (const ExperimentCase &exp : cases)
        {
            print_experiment_case(exp);
        }
    }

    static BenchmarkRow run_transfer_one(const ExperimentCase &exp,
                                         int repetition,
                                         bool warmup,
                                         const RandomAccessPlan *random_plan,
                                         double index_generation_time_us,
                                         const std::string &index_generation_error)
    {
        BenchmarkRow row = make_initial_row(exp, repetition, warmup);

        row.index_generation_time_us = index_generation_time_us;
        row.pointer_chase_chains = random_plan != nullptr ? random_plan->chain_count() : 0;
        fill_memory_info(row);

        NormalizedSize size = normalize_size(exp.size_bytes);

        if (!size.valid)
        {
            row.status = "size_too_small";
            return row;
        }

        row.size_bytes = size.n_bytes;
        row.size_label = size_label(size.n_bytes);

        if (!index_generation_error.empty())
        {
            row.status = index_generation_error;
            return row;
        }

        try
        {
            TransferResult result = run_explicit_transfer_benchmark(
                exp.explicit_copy.direction,
                size.n_bytes,
                exp.cpu_threads,
                exp.explicit_copy.consumer_pattern,
                random_plan,
                exp.explicit_copy.buffer_mode);

            row.alloc_time_us = result.alloc_time_us;
            row.initialization_time_us = result.initialization_time_us;
            row.h2d_time_us = result.h2d_time_us;
            row.d2h_time_us = result.d2h_time_us;
            row.access_time_us = result.access_time_us;
            row.free_time_us = result.free_time_us;
            row.bandwidth_gb_s = result.bandwidth_gb_s;
            row.producer_time_us = result.producer_time_us;
            row.consumer_time_us = result.consumer_time_us;
            row.end_to_end_time_us = result.end_to_end_time_us;
            row.producer_bandwidth_gb_s = result.producer_bandwidth_gb_s;
            row.consumer_bandwidth_gb_s = result.consumer_bandwidth_gb_s;
            row.end_to_end_throughput_gb_s = result.end_to_end_throughput_gb_s;
            row.checksum = result.checksum;
        }
        catch (const std::exception &e)
        {
            row.status = e.what();
        }

        return row;
    }

} // namespace

BenchmarkRow run_one(const ExperimentCase &exp,
                     int repetition,
                     bool warmup,
                     const RandomAccessPlan *random_plan,
                     double index_generation_time_us,
                     const std::string &index_generation_error)
{
    AccessDevice device = access_device_for_case(exp);
    TouchMode touch_mode = touch_mode_for_case(exp);

    if (is_transfer_case(exp))
    {
        return run_transfer_one(exp, repetition, warmup, random_plan,
                                index_generation_time_us, index_generation_error);
    }

    BenchmarkRow row = make_initial_row(exp, repetition, warmup);

    fill_memory_info(row);
    row.index_generation_time_us = index_generation_time_us;
    row.pointer_chase_chains = random_plan != nullptr ? random_plan->chain_count() : 0;

    NormalizedSize size = normalize_size(exp.size_bytes);

    if (!size.valid)
    {
        row.status = "size_too_small";
        return row;
    }

    row.size_bytes = size.n_bytes;
    row.size_label = size_label(size.n_bytes);

    if (!index_generation_error.empty())
    {
        row.status = index_generation_error;
        return row;
    }

    void *raw_ptr = nullptr;

    try
    {
        /* ALLOCATION: cpu/gpu allocators */
        AllocationPhase allocation = allocate_phase(exp.allocator, size.n_bytes);
        raw_ptr = allocation.ptr;
        row.alloc_time_us = allocation.time_us;

        auto *data = static_cast<bench::data_t *>(raw_ptr);

        GPULaunchConfig gpu_config = make_optional_gpu_config(device);

        if (exp.mode == ExperimentMode::ProducerConsumer)
        {
            double cycle_start_us = now_us();

            run_producer_phase(
                data,
                size.n_elements,
                exp,
                gpu_config,
                &row.producer_time_us);

            row.checksum = run_access_phase(
                data,
                size.n_elements,
                exp,
                device,
                exp.cpu_threads,
                touch_mode,
                gpu_config,
                &row.consumer_time_us,
                random_plan);

            row.end_to_end_time_us = now_us() - cycle_start_us;
            row.producer_bandwidth_gb_s = compute_bandwidth_gb_s(
                size.n_bytes,
                1,
                row.producer_time_us);
            row.consumer_bandwidth_gb_s = compute_bandwidth_gb_s(
                size.n_bytes,
                1,
                row.consumer_time_us);
            row.end_to_end_throughput_gb_s = compute_bandwidth_gb_s(
                size.n_bytes,
                1,
                row.end_to_end_time_us);

            row.access_time_us = row.consumer_time_us;
            row.bandwidth_gb_s = row.consumer_bandwidth_gb_s;
        }
        else
        {
            PreparationPhase preparation = prepare_single_device_memory(
                data,
                size.n_elements,
                size.n_bytes,
                exp,
                gpu_config);
            row.initialization_time_us = preparation.initialization_time_us;
            row.cache_flush_time_us = preparation.cache_flush_time_us;
            row.prefetch_time_us = preparation.prefetch_time_us;

            if (is_host_mapping(exp.allocator))
                row.mapping_before = inspect_host_mapping(data, size.n_bytes);

            /* ACCESS: cpu/gpu read/write seq/random */
            row.checksum = run_access_phase(
                data,
                size.n_elements,
                exp,
                device,
                exp.cpu_threads,
                touch_mode,
                gpu_config,
                &row.access_time_us,
                random_plan,
                &row.pointer_chase_kernel_time_us);

            if (is_host_mapping(exp.allocator))
                row.mapping_after = inspect_host_mapping(data, size.n_bytes);

            if (device == AccessDevice::GPU && exp.random_kernel == RandomKernel::PointerChase)
            {
                const uint64_t count = size.n_elements;
                const uint64_t sum = count % 2 == 0
                                         ? (count / 2) * (count + 1)
                                         : count * ((count + 1) / 2);
                const uint32_t repeats = exp.single_device.op == AccessOp::Read ? exp.access_repeats : 1;
                if (row.checksum != sum * repeats)
                {
                    throw std::runtime_error("GPU pointer-chase checksum mismatch");
                }
            }

            /* BANDWIDTH CALCULATION */
            row.bandwidth_gb_s = compute_bandwidth_gb_s(
                size.n_bytes,
                exp.access_repeats,
                row.access_time_us);
        }

        /* DEALLOCATION */
        row.free_time_us = free_phase(
            exp.allocator,
            raw_ptr, size.n_bytes);
    }
    catch (const std::exception &e)
    {
        row.status = e.what();

        if (raw_ptr != nullptr)
        {
            try
            {
                free_phase(exp.allocator, raw_ptr, size.n_bytes);
            }
            catch (...)
            {
            }
        }
    }

    return row;
}

/**
 * @brief Run the benchmark with the given configuration & writing results to CSV.
 *
 * @param config
 */
void run_benchmark(const BenchmarkConfig &config)
{
    auto cases = generate_experiment_cases(config);

    // Validate hardware-dependent limits even for --dry-run, before building graphs.
    for (const auto &exp : cases)
    {
        if (is_host_mapping(exp.allocator))
        {
            int supported = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrPageableMemoryAccess, 0));
            if (!supported)
                throw std::runtime_error("mmap GPU access requires pageable memory access support");
        }
        if (exp.random_kernel == RandomKernel::PointerChase &&
            access_device_for_case(exp) == AccessDevice::GPU)
        {
            default_pointer_chase_chains(exp, exp.size_bytes / sizeof(bench::data_t),
                                         make_gpu_launch_config());
        }
    }

    // Just to check the config and print the plan (no running).
    if (config.dry_run)
    {
        print_dry_run_plan(config, cases);
        return;
    }

    std::string info_path = config.pointer_chase_info_output;
    if (info_path.empty() && (config.pointer_chase_layout != PointerChaseLayout::Global ||
        std::any_of(config.allocators.begin(), config.allocators.end(), is_host_mapping)))
    {
        info_path = config.output_csv + ".pointer_chase.jsonl";
    }
    if (info_path == config.output_csv)
    {
        throw std::runtime_error("Pointer-chase diagnostics and CSV must use different paths");
    }
    std::ofstream info;
    if (!info_path.empty())
    {
        // Append so application-replay profiling retains each process's diagnostics.
        info.open(info_path, std::ios::app);
        if (!info) throw std::runtime_error("Could not open pointer-chase diagnostics: " + info_path);
    }
    const std::string execution_id = std::to_string(
        std::chrono::system_clock::now().time_since_epoch().count());

    std::ofstream csv(config.output_csv);

    if (!csv)
    {
        throw std::runtime_error("Could not open output CSV: " + config.output_csv);
    }

    write_csv_header(csv);

    const int total_runs = static_cast<int>(cases.size()) * (config.warmup + config.reps);

    int current_run = 0;
    int current_case = 0;

    if (!config.verbose)
    {
        std::cout << "Total cases: " << cases.size() << '\n'
                  << "Warmup: " << config.warmup
                  << ", Repetitions: " << config.reps << '\n'
                  << "Total runs: " << total_runs << "\n\n"
                  << std::flush;
    }

    for (const ExperimentCase &exp : cases)
    {
        ++current_case;

        if (!config.verbose)
        {
            std::cout << "Running case " << current_case
                      << " / " << cases.size() << '\n'
                      << std::flush;
        }

        const NormalizedSize prepared_size = normalize_size(exp.size_bytes);
        const bool random_case = uses_random_access(exp);
        RandomAccessPlan random_plan;
        double index_generation_time_us = 0.0;
        std::string index_generation_error;

        if (random_case && prepared_size.valid)
        {
            const double index_start_us = now_us();
            try
            {
                GPULaunchConfig plan_gpu_config{};
                if (access_device_for_case(exp) == AccessDevice::GPU)
                {
                    plan_gpu_config = make_gpu_launch_config();
                }

                random_plan = make_random_access_plan(
                    exp,
                    prepared_size.n_elements,
                    plan_gpu_config);
            }
            catch (const std::exception &e)
            {
                index_generation_error = e.what();
            }
            index_generation_time_us = now_us() - index_start_us;
        }

        const auto *random_plan_ptr = random_case ? &random_plan : nullptr;

        const int total_runs_per_case = config.warmup + config.reps;

        for (int r = 0; r < total_runs_per_case; ++r)
        {
            ++current_run;

            const bool is_warmup = r < config.warmup;
            const int repetition = is_warmup ? r : r - config.warmup;

            BenchmarkRow row = run_one(
                exp,
                repetition,
                is_warmup,
                random_plan_ptr,
                index_generation_time_us,
                index_generation_error);

            write_csv_row(csv, row);
            if (info.is_open() && exp.mode == ExperimentMode::SingleDevice &&
                exp.single_device.device == AccessDevice::GPU &&
                exp.random_kernel == RandomKernel::PointerChase)
            {
                write_pointer_chase_info(info, execution_id, current_run, exp, row,
                                          random_plan.pointer_chase);
                if (!info) throw std::runtime_error("Could not write pointer-chase diagnostics");
            }

            if (config.verbose)
            {
                print_progress(row, repetition, is_warmup,
                               config.verbose, current_run, total_runs);
                std::cout << std::flush;
            }
        }
    }

    std::cout << "\nResults written to: " << config.output_csv << '\n'
              << std::flush;
    if (!info_path.empty())
    {
        std::cout << "Pointer-chase diagnostics: " << info_path << '\n';
    }
}
