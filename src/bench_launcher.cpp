#include "bench_launcher.hpp"

static double prefetch_managed_memory(uint64_t *data,
                                      size_t bytes,
                                      ManagedPolicy managed_policy)
{
    if (managed_policy != ManagedPolicy::PrefetchToCPU &&
        managed_policy != ManagedPolicy::PrefetchToGPU)
    {
        return 0.0;
    }

    cudaMemLocation location{};
    unsigned int flags = 0;
    cudaStream_t stream = 0;

    if (managed_policy == ManagedPolicy::PrefetchToCPU)
    {
        location.type = cudaMemLocationTypeHost;
        location.id = 0;
    }
    else if (managed_policy == ManagedPolicy::PrefetchToGPU)
    {
        int device_id = 0;
        CUDA_CHECK(cudaGetDevice(&device_id));

        location.type = cudaMemLocationTypeDevice;
        location.id = device_id;
    }

    double p0 = now_us();

    CUDA_CHECK(cudaMemPrefetchAsync(data, bytes, location, flags, stream));
    CUDA_CHECK(cudaDeviceSynchronize());

    double p1 = now_us();

    return p1 - p0;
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

BenchmarkRow run_one(MemAllocator allocator,
                     AccessDevice device,
                     AccessPattern pattern,
                     TouchMode touch_mode,
                     ManagedPolicy managed_policy,
                     size_t bytes,
                     int repetition,
                     bool warmup)
{
    BenchmarkRow row;

    row.allocator = allocator_to_string(allocator);
    row.access_device = device_to_string(device);
    row.access_pattern = pattern_to_string(pattern);
    row.touch_mode = touch_mode_to_string(touch_mode);
    row.managed_policy = managed_policy_to_string(managed_policy);
    row.size_bytes = bytes;
    row.size_label = size_label(bytes);
    row.repetition = repetition;
    row.warmup = warmup;

    fill_memory_info(row);

    if (bytes < sizeof(uint64_t))
    {
        row.status = "size_too_small";
        return row;
    }

    size_t n = bytes / sizeof(uint64_t);
    bytes = n * sizeof(uint64_t);

    row.size_bytes = bytes;
    row.size_label = size_label(bytes);

    void *raw_ptr = nullptr;

    try
    {
        // ------------------------------------------------------------
        // Allocation
        // ------------------------------------------------------------
        double t0 = now_us();

        raw_ptr = allocate_memory(allocator, bytes);

        if (allocator != MemAllocator::Malloc)
        {
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        double t1 = now_us();
        row.alloc_time_us = t1 - t0;

        auto *data = static_cast<uint64_t *>(raw_ptr);

        // ------------------------------------------------------------
        // GPU launch config
        // ------------------------------------------------------------
        GpuLaunchConfig gpu_config;

        if (device == AccessDevice::GPU)
        {
            gpu_config = make_gpu_launch_config();
        }

        // ------------------------------------------------------------
        // Warm pre-touch / initialization
        // ------------------------------------------------------------
        if (touch_mode == TouchMode::Warm)
        {
            if (device == AccessDevice::CPU)
            {
                cpu_sequential_write(data, n);
            }
            else
            {
                gpu_initialize(data, n, gpu_config);
            }
        }

        // ------------------------------------------------------------
        // Managed-memory prefetch
        // ------------------------------------------------------------
        if (allocator == MemAllocator::CudaMallocManaged)
        {
            row.prefetch_time_us = prefetch_managed_memory(
                data,
                bytes,
                managed_policy);
        }

        // ------------------------------------------------------------
        // CPU access benchmark
        // ------------------------------------------------------------
        if (device == AccessDevice::CPU)
        {
            if (pattern == AccessPattern::SequentialWrite)
            {
                double a0 = now_us();

                row.checksum = cpu_sequential_write(data, n);

                double a1 = now_us();
                row.access_time_us = a1 - a0;
            }

            else if (pattern == AccessPattern::SequentialRead)
            {
                if (touch_mode == TouchMode::Cold)
                {
                    cpu_sequential_write(data, n);
                }

                double a0 = now_us();

                row.checksum = cpu_sequential_read(data, n);

                double a1 = now_us();
                row.access_time_us = a1 - a0;
            }

            else if (pattern == AccessPattern::RandomRead)
            {
                if (touch_mode == TouchMode::Cold)
                {
                    cpu_sequential_write(data, n);
                }

                std::vector<uint32_t> indices = make_random_indices(n);

                double a0 = now_us();

                row.checksum = cpu_random_read(data, indices);

                double a1 = now_us();
                row.access_time_us = a1 - a0;
            }
        }

        // ------------------------------------------------------------
        // GPU access benchmark
        // ------------------------------------------------------------
        else if (device == AccessDevice::GPU)
        {
            std::vector<uint32_t> indices;

            if (pattern == AccessPattern::SequentialRead ||
                pattern == AccessPattern::RandomRead)
            {
                if (touch_mode == TouchMode::Cold)
                {
                    gpu_initialize(data, n, gpu_config);
                }
            }

            if (pattern == AccessPattern::RandomRead)
            {
                indices = make_random_indices(n);
            }

            const std::vector<uint32_t> *indices_ptr =
                pattern == AccessPattern::RandomRead ? &indices : nullptr;

            row.checksum = gpu_run_access(
                data,
                n,
                pattern,
                indices_ptr,
                gpu_config,
                &row.access_time_us);
        }

        // ------------------------------------------------------------
        // Bandwidth
        // ------------------------------------------------------------
        if (row.access_time_us > 0.0)
        {
            double seconds = row.access_time_us / 1e6;
            row.bandwidth_gb_s = static_cast<double>(bytes) / seconds / 1e9;
        }

        // ------------------------------------------------------------
        // Free
        // ------------------------------------------------------------
        double f0 = now_us();

        free_memory(allocator, raw_ptr);
        raw_ptr = nullptr;

        if (allocator != MemAllocator::Malloc)
        {
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        double f1 = now_us();
        row.free_time_us = f1 - f0;
    }
    catch (const std::exception &e)
    {
        row.status = e.what();

        if (raw_ptr)
        {
            try
            {
                free_memory(allocator, raw_ptr);
            }
            catch (...)
            {
            }
        }
    }

    return row;
}

void run_benchmark(const BenchmarkConfig &config)
{
    std::ofstream csv(config.output_csv);

    if (!csv)
    {
        throw std::runtime_error("Could not open output CSV: " + config.output_csv);
    }

    write_csv_header(csv);

    for (MemAllocator allocator : config.allocators)
    {
        for (AccessDevice device : config.devices)
        {
            if (!is_valid_combination(allocator, device))
            {
                continue;
            }

            for (AccessPattern pattern : config.patterns)
            {
                for (TouchMode touch_mode : config.touch_modes)
                {
                    if (!is_valid_touch_pattern(pattern, touch_mode))
                    {
                        continue;
                    }

                    for (ManagedPolicy managed_policy : config.managed_policies)
                    {
                        if (!is_valid_managed_policy(
                                allocator,
                                device,
                                managed_policy))
                        {
                            continue;
                        }

                        for (size_t size : config.sizes)
                        {
                            int total_runs = config.warmup + config.reps;

                            for (int r = 0; r < total_runs; ++r)
                            {
                                bool is_warmup = r < config.warmup;
                                int repetition = is_warmup
                                                     ? r
                                                     : r - config.warmup;

                                BenchmarkRow row = run_one(
                                    allocator,
                                    device,
                                    pattern,
                                    touch_mode,
                                    managed_policy,
                                    size,
                                    repetition,
                                    is_warmup);

                                write_csv_row(csv, row);

                                std::cout << row.allocator << " "
                                          << row.access_device << " "
                                          << row.access_pattern << " "
                                          << row.touch_mode << " "
                                          << row.managed_policy << " "
                                          << row.size_label << " "
                                          << "rep=" << repetition << " "
                                          << "warmup="
                                          << (is_warmup ? "true" : "false") << " "
                                          << "prefetch_us=" << row.prefetch_time_us << " "
                                          << "access_us=" << row.access_time_us << " "
                                          << "bandwidth_GB_s=" << row.bandwidth_gb_s << " "
                                          << "status=" << row.status << "\n";
                            }
                        }
                    }
                }
            }
        }
    }

    std::cout << "Results written to: " << config.output_csv << "\n";
}