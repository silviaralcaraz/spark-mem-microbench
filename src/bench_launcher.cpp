#include "bench_launcher.hpp"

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

    static BenchmarkRow make_initial_row(const ExperimentCase &exp,
                                         int repetition,
                                         bool warmup)
    {
        BenchmarkRow row;

        row.experiment_mode = experiment_mode_to_string(exp.mode);
        row.allocator = allocator_to_string(exp.allocator);
        row.access_device = device_to_string(access_device_for_case(exp));
        row.cpu_threads = exp.cpu_threads;
        row.access_repeats = exp.access_repeats;
        row.cpu_read_kernel = cpu_read_kernel_to_string(exp.cpu_read_kernel);
        row.access_pattern = access_label_for_case(exp);
        row.touch_mode = touch_mode_to_string(touch_mode_for_case(exp));
        row.managed_policy = managed_policy_to_string(managed_policy_for_case(exp));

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

        if (allocator != MemAllocator::Malloc)
        {
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        double t1 = now_us();

        phase.time_us = t1 - t0;

        return phase;
    }

    static double free_phase(MemAllocator allocator, void *&raw_ptr)
    {
        if (raw_ptr == nullptr)
        {
            return 0.0;
        }

        double f0 = now_us();

        free_memory(allocator, raw_ptr);
        raw_ptr = nullptr;

        if (allocator != MemAllocator::Malloc)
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

    static void warm_memory(bench::data_t *data,
                            size_t n,
                            const ExperimentCase &exp,
                            AccessDevice device,
                            TouchMode touch_mode,
                            const GPULaunchConfig &gpu_config,
                            uint32_t cpu_threads)
    {
        if (touch_mode != TouchMode::Warm)
        {
            return;
        }

        if (exp.mode == ExperimentMode::ProducerConsumer)
        {
            if (exp.producer_consumer.producer == AccessDevice::CPU &&
                exp.producer_consumer.consumer == AccessDevice::GPU)
            {
                // CPU writes data that GPU will later read. This producer-side setup is not timed.
                cpu_sequential_write(data, n, 1);
                return;
            }

            if (exp.producer_consumer.producer == AccessDevice::GPU &&
                exp.producer_consumer.consumer == AccessDevice::CPU)
            {
                gpu_initialize(data, n, gpu_config);
                return;
            }
        }

        if (device == AccessDevice::CPU)
        {
            cpu_sequential_write(data, n, cpu_threads);
        }
        else
        {
            gpu_initialize(data, n, gpu_config);
        }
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

    static bench::data_t run_cpu_access_phase(bench::data_t *data,
                                              size_t n,
                                              AccessPattern pattern,
                                              AccessOp op,
                                              TouchMode touch_mode,
                                              uint64_t random_seed,
                                              uint32_t access_repeats,
                                              CpuReadKernel cpu_read_kernel,
                                              double *access_time_us,
                                              uint32_t cpu_threads)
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

            std::vector<bench::index_t> indices = make_random_indices(n, random_seed);

            if (cpu_read_kernel == CpuReadKernel::CacheAware)
            {
                throw std::runtime_error("cache_aware CPU read kernel only supports sequential_read");
            }

            double a0 = now_us();
            bench::data_t checksum = 0;
            for (uint32_t repeat = 0; repeat < access_repeats; ++repeat)
            {
                checksum += cpu_random_read(data, indices, cpu_threads);
            }
            double a1 = now_us();
            *access_time_us = a1 - a0;
            return checksum;
        }

        if (pattern == AccessPattern::Random && op == AccessOp::Write)
        {
            std::vector<bench::index_t> indices = make_random_indices(n, random_seed);

            double a0 = now_us();
            bench::data_t checksum = cpu_random_write(data, indices, cpu_threads);
            double a1 = now_us();
            *access_time_us = a1 - a0;
            return checksum;
        }

        throw std::runtime_error("Unsupported CPU access pattern/op");
    }

    static void prepare_gpu_read_input_if_needed(bench::data_t *data,
                                                 size_t n,
                                                 AccessPattern pattern,
                                                 AccessOp op,
                                                 TouchMode touch_mode,
                                                 const GPULaunchConfig &gpu_config)
    {
        if (touch_mode != TouchMode::Cold)
        {
            return;
        }

        if (op == AccessOp::Read &&
            (pattern == AccessPattern::Sequential || pattern == AccessPattern::Random))
        {
            gpu_initialize(data, n, gpu_config);
        }
    }

    static bench::data_t run_gpu_access_phase(bench::data_t *data,
                                              size_t n,
                                              AccessPattern pattern,
                                              AccessOp op,
                                              TouchMode touch_mode,
                                              uint64_t random_seed,
                                              uint32_t access_repeats,
                                              const GPULaunchConfig &gpu_config,
                                              double *access_time_us)
    {
        prepare_gpu_read_input_if_needed(
            data,
            n,
            pattern,
            op,
            touch_mode,
            gpu_config);

        std::vector<bench::index_t> indices;

        if (pattern == AccessPattern::Random)
        {
            indices = make_random_indices(n, random_seed);
        }

        const std::vector<bench::index_t> *indices_ptr =
            pattern == AccessPattern::Random ? &indices : nullptr;

        return gpu_run_access(
            data,
            n,
            pattern,
            op,
            access_repeats,
            indices_ptr,
            gpu_config,
            access_time_us);
    }

    static bench::data_t run_access_phase(bench::data_t *data,
                                          size_t n,
                                          const ExperimentCase &exp,
                                          AccessDevice device,
                                          uint32_t cpu_threads,
                                          TouchMode touch_mode,
                                          uint64_t random_seed,
                                          const GPULaunchConfig &gpu_config,
                                          double *access_time_us)
    {
        if (exp.mode == ExperimentMode::ProducerConsumer)
        {
            const AccessPattern consumer_pattern = exp.producer_consumer.consumer_pattern;

            if (exp.producer_consumer.producer == AccessDevice::CPU &&
                exp.producer_consumer.consumer == AccessDevice::GPU)
            {
                std::vector<bench::index_t> indices;
                if (consumer_pattern == AccessPattern::Random)
                {
                    indices = make_random_indices(n, random_seed);
                }

                const std::vector<bench::index_t> *indices_ptr =
                    consumer_pattern == AccessPattern::Random ? &indices : nullptr;

                return gpu_run_access(
                    data,
                    n,
                    consumer_pattern,
                    AccessOp::Read,
                    1,
                    indices_ptr,
                    gpu_config,
                    access_time_us);
            }

            if (exp.producer_consumer.producer == AccessDevice::GPU &&
                exp.producer_consumer.consumer == AccessDevice::CPU)
            {
                std::vector<bench::index_t> indices;
                if (consumer_pattern == AccessPattern::Random)
                {
                    indices = make_random_indices(n, random_seed);
                }

                double a0 = now_us();
                bench::data_t checksum = 0;

                if (consumer_pattern == AccessPattern::Random)
                {
                    checksum = cpu_random_read(data, indices, cpu_threads);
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
                random_seed,
                exp.access_repeats,
                exp.cpu_read_kernel,
                access_time_us,
                cpu_threads);
        }

        if (device == AccessDevice::GPU)
        {
            return run_gpu_access_phase(
                data,
                n,
                exp.single_device.pattern,
                exp.single_device.op,
                touch_mode,
                random_seed,
                exp.access_repeats,
                gpu_config,
                access_time_us);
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
                  << "access_repeats=" << row.access_repeats << " "
                  << "cpu_read_kernel=" << row.cpu_read_kernel << " "
                  << row.size_label << " "
                  << "seed=" << row.random_seed << " "
                  << "rep=" << repetition << " "
                  << "warmup=" << (is_warmup ? "true" : "false") << " "
                  << "h2d_us=" << row.h2d_time_us << " "
                  << "d2h_us=" << row.d2h_time_us << " "
                  << "prefetch_us=" << row.prefetch_time_us << " "
                  << "access_us=" << row.access_time_us << " "
                  << "bandwidth_GB_s=" << row.bandwidth_gb_s << " "
                  << "status=" << row.status << "\n";
    }

    static void print_experiment_case(const ExperimentCase &exp)
    {
        std::cout << "  "
                  << allocator_to_string(exp.allocator) << ","
                  << device_to_string(access_device_for_case(exp)) << ","
                  << "cpu_threads=" << exp.cpu_threads << ","
                  << "access_repeats=" << exp.access_repeats << ","
                  << "cpu_read_kernel=" << cpu_read_kernel_to_string(exp.cpu_read_kernel) << ","
                  << access_label_for_case(exp) << ","
                  << touch_mode_to_string(touch_mode_for_case(exp)) << ","
                  << managed_policy_to_string(managed_policy_for_case(exp)) << ","
                  << size_label(exp.size_bytes) << ","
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
                                         bool warmup)
    {
        BenchmarkRow row = make_initial_row(exp, repetition, warmup);

        fill_memory_info(row);

        NormalizedSize size = normalize_size(exp.size_bytes);

        if (!size.valid)
        {
            row.status = "size_too_small";
            return row;
        }

        row.size_bytes = size.n_bytes;
        row.size_label = size_label(size.n_bytes);

        try
        {
            TransferResult result = run_explicit_transfer_benchmark(
                exp.explicit_copy.direction,
                size.n_bytes);

            row.alloc_time_us = result.alloc_time_us;
            row.h2d_time_us = result.h2d_time_us;
            row.d2h_time_us = result.d2h_time_us;
            row.access_time_us = result.access_time_us;
            row.free_time_us = result.free_time_us;
            row.bandwidth_gb_s = result.bandwidth_gb_s;
            row.checksum = result.checksum;
        }
        catch (const std::exception &e)
        {
            row.status = e.what();
        }

        return row;
    }

} // namespace

BenchmarkRow run_one(const ExperimentCase &exp, int repetition, bool warmup)
{
    AccessDevice device = access_device_for_case(exp);
    TouchMode touch_mode = touch_mode_for_case(exp);
    ManagedPolicy managed_policy = managed_policy_for_case(exp);

    if (is_transfer_case(exp))
    {
        return run_transfer_one(exp, repetition, warmup);
    }

    BenchmarkRow row = make_initial_row(exp, repetition, warmup);

    fill_memory_info(row);

    NormalizedSize size = normalize_size(exp.size_bytes);

    if (!size.valid)
    {
        row.status = "size_too_small";
        return row;
    }

    row.size_bytes = size.n_bytes;
    row.size_label = size_label(size.n_bytes);

    void *raw_ptr = nullptr;

    try
    {
        /* ALLOCATION: cpu/gpu allocators */
        AllocationPhase allocation = allocate_phase(exp.allocator, size.n_bytes);
        raw_ptr = allocation.ptr;
        row.alloc_time_us = allocation.time_us;

        auto *data = static_cast<bench::data_t *>(raw_ptr);

        GPULaunchConfig gpu_config = make_optional_gpu_config(device);

        /* OPT: WARM ITERS */
        warm_memory(data, size.n_elements, exp, device, touch_mode, gpu_config, exp.cpu_threads);

        /* PREFETCHING (only with cudaMallocManaged) */
        if (exp.allocator == MemAllocator::CudaMallocManaged)
        {
            row.prefetch_time_us = prefetch_managed_memory(
                data,
                size.n_bytes,
                managed_policy);
        }

        /* ACCESS: cpu/gpu read/write seq/random */
        row.checksum = run_access_phase(
            data,
            size.n_elements,
            exp,
            device,
            exp.cpu_threads,
            touch_mode,
            exp.random_seed,
            gpu_config,
            &row.access_time_us);

        /* BANDWIDTH CALCULATION */
        row.bandwidth_gb_s = compute_bandwidth_gb_s(
            size.n_bytes,
            exp.access_repeats,
            row.access_time_us);

        /* DEALLOCATION */
        row.free_time_us = free_phase(
            exp.allocator,
            raw_ptr);
    }
    catch (const std::exception &e)
    {
        row.status = e.what();

        if (raw_ptr != nullptr)
        {
            try
            {
                free_phase(exp.allocator, raw_ptr);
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

    // Just to check the config and print the plan (no running).
    if (config.dry_run)
    {
        print_dry_run_plan(config, cases);
        return;
    }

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

        const int total_runs_per_case = config.warmup + config.reps;

        for (int r = 0; r < total_runs_per_case; ++r)
        {
            ++current_run;

            const bool is_warmup = r < config.warmup;
            const int repetition = is_warmup ? r : r - config.warmup;

            BenchmarkRow row = run_one(exp, repetition, is_warmup);

            write_csv_row(csv, row);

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
}
