#include "bench_config.hpp"

void print_help(const char *program_name)
{
    std::cout
        << "||===============================================================||\n"
        << "|| CUDA memory microbenchmark for NVIDIA DGX Spark / UMA systems ||\n"
        << "||===============================================================||\n"
        << "\n"
        << "Usage:\n"
        << "  " << program_name << " [options]\n"
        << "\n"
        << "Options:\n"
        << "  -h, --help\n"
        << "      Show this help message and exit.\n"
        << "\n"
        << "  --output <path>\n"
        << "      Output CSV file.\n"
        << "      Default: results.csv\n"
        << "\n"
        << "  --warmup <N>\n"
        << "      Number of warmup repetitions per configuration.\n"
        << "      Warmup rows are written to the CSV with warmup=true,\n"
        << "      but analysis scripts ignore them by default.\n"
        << "      Default: 5\n"
        << "\n"
        << "  --reps <N>\n"
        << "      Number of measured repetitions per configuration.\n"
        << "      Default: 30\n"
        << "\n"
        << "  --random-seed <N>\n"
        << "      Seed used to generate deterministic random-access permutations.\n"
        << "      Default: " << bench::DEFAULT_RANDOM_SEED << "\n"
        << "\n"
        << "-------------------------------------------\n"
        << "Benchmark dimensions currently compiled in:\n"
        << "\n"
        << "  Allocators:\n"
        << "      malloc\n"
        << "      cudaMalloc\n"
        << "      cudaMallocManaged\n"
        << "\n"
        << "  Access devices:\n"
        << "      CPU\n"
        << "      GPU\n"
        << "\n"
        << "  Access patterns:\n"
        << "      sequential_write\n"
        << "      sequential_read\n"
        << "      random_read\n"
        << "\n"
        << "  Touch modes:\n"
        << "      cold\n"
        << "      warm\n"
        << "\n"
        << "  Managed-memory policies:\n"
        << "      not_applicable\n"
        << "      no_prefetch\n"
        << "      prefetch_to_cpu\n"
        << "      prefetch_to_gpu\n"
        << "\n"
        << "  Buffer sizes:\n"
        << "      4KiB, 64KiB, 1MiB, 16MiB, 256MiB, 1GiB\n"
        << "\n"
        << "Invalid combinations are skipped automatically:\n"
        << "  - malloc + GPU access\n"
        << "  - cudaMalloc + CPU access\n"
        << "  - non-managed allocators + prefetch policies\n"
        << "  - cold sequential_read and cold random_read\n"
        << "\n"
        << "CSV output columns include:\n"
        << "  allocator, access_device, access_pattern, touch_mode,\n"
        << "  managed_policy, size_bytes, size_label, repetition, warmup,\n"
        << "  alloc_time_us, prefetch_time_us, free_time_us,\n"
        << "  access_time_us, bandwidth_gb_s, checksum, status,\n"
        << "  spark_mem_available_kb, spark_swap_free_kb,\n"
        << "  spark_estimated_allocatable_kb,\n"
        << "  cuda_mem_free_bytes, cuda_mem_total_bytes\n"
        << "\n"
        << "-------------------------------------------\n"
        << "Examples:\n"
        << "  " << program_name << " \\\n"
        << "      --warmup 5 \\\n"
        << "      --reps 30 \\\n"
        << "      --output results/spark_cuda_memory_bench.csv\n"
        << "====================================================\n"
        << "\n";
}

void validate_config(const BenchmarkConfig &config)
{
    if (config.warmup < 0)
    {
        throw std::runtime_error("warmup must be >= 0");
    }

    if (config.reps <= 0)
    {
        throw std::runtime_error("repetitions must be > 0");
    }

    if (config.sizes.empty())
    {
        throw std::runtime_error("at least one buffer size is required");
    }

    for (size_t size : config.sizes)
    {
        if (size < sizeof(uint64_t))
        {
            throw std::runtime_error("all buffer sizes must be >= sizeof(uint64_t)");
        }
    }

    if (config.allocators.empty())
    {
        throw std::runtime_error("at least one allocator is required");
    }

    if (config.devices.empty())
    {
        throw std::runtime_error("at least one access device is required");
    }

    if (config.patterns.empty())
    {
        throw std::runtime_error("at least one access pattern is required");
    }
}

BenchmarkConfig parse_args(int argc, char **argv)
{
    BenchmarkConfig config;

    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];

        auto require_value = [&](const std::string &name) -> std::string
        {
            if (i + 1 >= argc)
            {
                throw std::runtime_error("Missing value for " + name);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help")
        {
            print_help(argv[0]);
            std::exit(0);
        }
        else if (arg == "--output")
        {
            config.output_csv = require_value(arg);
        }
        else if (arg == "--warmup")
        {
            config.warmup = std::stoi(require_value(arg));
        }
        else if (arg == "--reps")
        {
            config.reps = std::stoi(require_value(arg));
        }
        else if (arg == "--random-seed")
        {
            config.random_seed = std::stoull(require_value(arg));
        }
        else
        {
            throw std::runtime_error(
                "Unknown argument: " + arg + "\nUse --help to see valid options.");
        }
    }

    return config;
}

std::vector<ExperimentCase> generate_experiment_cases(const BenchmarkConfig &config)
{
    std::vector<ExperimentCase> cases;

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
                        if (!is_valid_managed_policy(allocator, device, managed_policy))
                        {
                            continue;
                        }

                        for (size_t size : config.sizes)
                        {
                            cases.push_back({
                                allocator,
                                device,
                                pattern,
                                touch_mode,
                                managed_policy,
                                size,
                                config.random_seed
                            });
                        }
                    }
                }
            }
        }
    }

    return cases;
}