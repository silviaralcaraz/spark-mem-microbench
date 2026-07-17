#include "bench_config.hpp"

static std::string to_lower(std::string value)
{
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char c)
        {
            return static_cast<char>(std::tolower(c));
        });

    return value;
}

static std::string trim(const std::string &value)
{
    size_t begin = 0;

    while (begin < value.size() &&
           std::isspace(static_cast<unsigned char>(value[begin])))
    {
        ++begin;
    }

    size_t end = value.size();

    while (end > begin &&
           std::isspace(static_cast<unsigned char>(value[end - 1])))
    {
        --end;
    }

    return value.substr(begin, end - begin);
}

static bool is_all_token(const std::string &value)
{
    std::string v = to_lower(trim(value));
    return v == "all" || v == "*";
}

static bool ends_with(const std::string &value, const std::string &suffix)
{
    if (suffix.size() > value.size())
    {
        return false;
    }

    return std::equal(
        suffix.rbegin(),
        suffix.rend(),
        value.rbegin());
}

// ===== Parsers ========

// Single value parsers

std::vector<size_t> default_sizes()
{
    return {
        4ull * bench::KiB,
        64ull * bench::KiB,
        1ull * bench::MiB,
        16ull * bench::MiB,
        256ull * bench::MiB,
        1ull * bench::GiB};
}

std::vector<MemAllocator> default_allocators()
{
    return {
        MemAllocator::Malloc,
        MemAllocator::CudaMalloc,
        MemAllocator::CudaMallocManaged,
        MemAllocator::CudaHostAlloc,
        MemAllocator::MallocPlusCudaHostRegistered};
}

std::vector<AccessDevice> default_devices()
{
    return {
        AccessDevice::CPU,
        AccessDevice::GPU};
}

std::vector<ExperimentMode> default_modes()
{
    return {
        ExperimentMode::SingleDevice,
        ExperimentMode::ProducerConsumer,
        ExperimentMode::ExplicitCopy};
}

std::vector<AccessPattern> default_access_patterns()
{
    return {
        AccessPattern::Sequential,
        AccessPattern::Random};
}

std::vector<AccessOp> default_access_ops()
{
    return {
        AccessOp::Read,
        AccessOp::Write};
}

std::vector<CopyDirection> default_copy_directions()
{
    return {
        CopyDirection::H2D,
        CopyDirection::D2H,
        CopyDirection::RoundTrip};
}

std::vector<LegacyAccessPattern> default_patterns()
{
    return {
        LegacyAccessPattern::SequentialWrite,
        LegacyAccessPattern::SequentialRead,
        LegacyAccessPattern::RandomRead,
        LegacyAccessPattern::RandomWrite,
        LegacyAccessPattern::TransferH2D,
        LegacyAccessPattern::TransferD2H,
        LegacyAccessPattern::TransferRoundTrip,
        LegacyAccessPattern::CrossDevice_CPUWrite_GPURead,
        LegacyAccessPattern::CrossDevice_GPUWrite_CPURead};
}

std::vector<TouchMode> default_touch_modes()
{
    return {
        TouchMode::Cold,
        TouchMode::Warm};
}

std::vector<ManagedPolicy> default_managed_policies()
{
    return {
        ManagedPolicy::NotApplicable,
        ManagedPolicy::NoPrefetch,
        ManagedPolicy::PrefetchToCPU,
        ManagedPolicy::PrefetchToGPU};
}

std::vector<std::string> split_csv_list(const std::string &value)
{
    std::vector<std::string> result;
    std::stringstream ss(value);
    std::string item;

    while (std::getline(ss, item, ','))
    {
        item = trim(item);

        if (!item.empty())
        {
            result.push_back(item);
        }
    }

    if (result.empty())
    {
        throw std::runtime_error("Empty comma-separated list: " + value);
    }

    return result;
}

ExperimentMode parse_experiment_mode(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "single_device" ||
        v == "single" ||
        v == "singledevice")
    {
        return ExperimentMode::SingleDevice;
    }

    if (v == "producer_consumer" ||
        v == "producer-consumer" ||
        v == "producerconsumer" ||
        v == "pc" ||
        v == "cross_device" ||
        v == "cross-device" ||
        v == "crossdevice")
    {
        return ExperimentMode::ProducerConsumer;
    }

    if (v == "explicit_copy" ||
        v == "explicit-copy" ||
        v == "explicitcopy" ||
        v == "copy" ||
        v == "transfer")
    {
        return ExperimentMode::ExplicitCopy;
    }

    throw std::runtime_error(
        "Invalid experiment mode: " + value +
        ". Valid values: single_device, producer_consumer, explicit_copy, all");
}

AccessPattern parse_clean_access_pattern(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "sequential" || v == "seq")
    {
        return AccessPattern::Sequential;
    }

    if (v == "random" || v == "rand")
    {
        return AccessPattern::Random;
    }

    throw std::runtime_error(
        "Invalid access pattern: " + value +
        ". Valid values: sequential, random");
}

AccessOp parse_access_op(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "read")
    {
        return AccessOp::Read;
    }

    if (v == "write")
    {
        return AccessOp::Write;
    }

    throw std::runtime_error(
        "Invalid access operation: " + value +
        ". Valid values: read, write");
}

CopyDirection parse_copy_direction(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "h2d" || v == "host_to_device")
    {
        return CopyDirection::H2D;
    }

    if (v == "d2h" || v == "device_to_host")
    {
        return CopyDirection::D2H;
    }

    if (v == "roundtrip" || v == "round_trip" || v == "h2d_d2h")
    {
        return CopyDirection::RoundTrip;
    }

    throw std::runtime_error(
        "Invalid copy direction: " + value +
        ". Valid values: h2d, d2h, roundtrip");
}

MemAllocator parse_allocator(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "malloc")
    {
        return MemAllocator::Malloc;
    }

    if (v == "cudamalloc" || v == "cuda_malloc")
    {
        return MemAllocator::CudaMalloc;
    }

    if (v == "cudamallocmanaged" ||
        v == "cuda_malloc_managed" ||
        v == "managed" ||
        v == "cudamanaged")
    {
        return MemAllocator::CudaMallocManaged;
    }

    if (v == "cudahostalloc" || v == "cuda_host_alloc")
    {
        return MemAllocator::CudaHostAlloc;
    }

    if (v == "mallocpluscudahostregistered" || v == "malloc_plus_cuda_host_registered")
    {
        return MemAllocator::MallocPlusCudaHostRegistered;
    }
    throw std::runtime_error(
        "Invalid allocator: " + value +
        ". Valid values: malloc, cudaMalloc, cudaMallocManaged, cudaHostAlloc, mallocPlusCudaHostRegistered");
}

AccessDevice parse_access_device(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "cpu")
    {
        return AccessDevice::CPU;
    }

    if (v == "gpu")
    {
        return AccessDevice::GPU;
    }

    throw std::runtime_error(
        "Invalid access device: " + value +
        ". Valid values: cpu, gpu");
}

LegacyAccessPattern parse_access_pattern(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "sequential_write" ||
        v == "seq_write" ||
        v == "write")
    {
        return LegacyAccessPattern::SequentialWrite;
    }

    if (v == "sequential_read" ||
        v == "seq_read" ||
        v == "read")
    {
        return LegacyAccessPattern::SequentialRead;
    }

    if (v == "random_read" ||
        v == "rand_read" ||
        v == "random")
    {
        return LegacyAccessPattern::RandomRead;
    }

    if (v == "random_write" ||
        v == "rand_write")
    {
        return LegacyAccessPattern::RandomWrite;
    }

    if (v == "transfer_h2d" ||
        v == "h2d" ||
        v == "host_to_device")
    {
        return LegacyAccessPattern::TransferH2D;
    }

    if (v == "transfer_d2h" ||
        v == "d2h" ||
        v == "device_to_host")
    {
        return LegacyAccessPattern::TransferD2H;
    }

    if (v == "transfer_roundtrip" ||
        v == "roundtrip" ||
        v == "h2d_d2h")
    {
        return LegacyAccessPattern::TransferRoundTrip;
    }
    if (v == "cross_device_cpu_write_gpu_read" ||
        v == "cpu_write_gpu_read" ||
        v == "cw_gr")
    {
        return LegacyAccessPattern::CrossDevice_CPUWrite_GPURead;
    }

    if (v == "cross_device_gpu_write_cpu_read" ||
        v == "gpu_write_cpu_read" ||
        v == "gw_cr")
    {
        return LegacyAccessPattern::CrossDevice_GPUWrite_CPURead;
    }

    throw std::runtime_error(
        "Invalid access pattern: " + value +
        ". Valid values: sequential_write, sequential_read, random_read, random_write, "
        "transfer_h2d, transfer_d2h, transfer_roundtrip");
}

TouchMode parse_touch_mode(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "cold")
    {
        return TouchMode::Cold;
    }

    if (v == "warm")
    {
        return TouchMode::Warm;
    }

    throw std::runtime_error(
        "Invalid touch mode: " + value +
        ". Valid values: cold, warm");
}

ManagedPolicy parse_managed_policy(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "not_applicable" ||
        v == "notapplicable" ||
        v == "na" ||
        v == "none")
    {
        return ManagedPolicy::NotApplicable;
    }

    if (v == "no_prefetch" ||
        v == "noprefetch")
    {
        return ManagedPolicy::NoPrefetch;
    }

    if (v == "prefetch_to_cpu" ||
        v == "prefetchcpu" ||
        v == "prefetch_cpu")
    {
        return ManagedPolicy::PrefetchToCPU;
    }

    if (v == "prefetch_to_gpu" ||
        v == "prefetchgpu" ||
        v == "prefetch_gpu")
    {
        return ManagedPolicy::PrefetchToGPU;
    }

    throw std::runtime_error(
        "Invalid managed policy: " + value +
        ". Valid values: not_applicable, no_prefetch, prefetch_to_cpu, prefetch_to_gpu");
}

size_t parse_size_bytes(const std::string &value)
{
    std::string original = trim(value);
    std::string v = to_lower(original);

    size_t multiplier = 1;

    if (ends_with(v, "kib"))
    {
        multiplier = bench::KiB;
        v = v.substr(0, v.size() - 3);
    }
    else if (ends_with(v, "kb"))
    {
        multiplier = bench::KiB;
        v = v.substr(0, v.size() - 2);
    }
    else if (ends_with(v, "k"))
    {
        multiplier = bench::KiB;
        v = v.substr(0, v.size() - 1);
    }
    else if (ends_with(v, "mib"))
    {
        multiplier = bench::MiB;
        v = v.substr(0, v.size() - 3);
    }
    else if (ends_with(v, "mb"))
    {
        multiplier = bench::MiB;
        v = v.substr(0, v.size() - 2);
    }
    else if (ends_with(v, "m"))
    {
        multiplier = bench::MiB;
        v = v.substr(0, v.size() - 1);
    }
    else if (ends_with(v, "gib"))
    {
        multiplier = bench::GiB;
        v = v.substr(0, v.size() - 3);
    }
    else if (ends_with(v, "gb"))
    {
        multiplier = bench::GiB;
        v = v.substr(0, v.size() - 2);
    }
    else if (ends_with(v, "g"))
    {
        multiplier = bench::GiB;
        v = v.substr(0, v.size() - 1);
    }

    v = trim(v);

    if (v.empty())
    {
        throw std::runtime_error("Invalid size: " + original);
    }

    size_t parsed = 0;

    try
    {
        parsed = static_cast<size_t>(std::stoull(v));
    }
    catch (const std::exception &)
    {
        throw std::runtime_error("Invalid size: " + original);
    }

    if (parsed == 0)
    {
        throw std::runtime_error("Size must be > 0: " + original);
    }

    return parsed * multiplier;
}

// List parsers

std::vector<ExperimentMode> parse_mode_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_modes();
    }

    std::vector<ExperimentMode> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_experiment_mode(item));
    }

    return result;
}

std::vector<AccessPattern> parse_clean_access_pattern_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_access_patterns();
    }

    std::vector<AccessPattern> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_clean_access_pattern(item));
    }

    return result;
}

std::vector<AccessOp> parse_access_op_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_access_ops();
    }

    std::vector<AccessOp> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_access_op(item));
    }

    return result;
}

std::vector<CopyDirection> parse_copy_direction_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_copy_directions();
    }

    std::vector<CopyDirection> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_copy_direction(item));
    }

    return result;
}

std::vector<MemAllocator> parse_allocator_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_allocators();
    }

    std::vector<MemAllocator> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_allocator(item));
    }

    return result;
}

std::vector<AccessDevice> parse_device_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_devices();
    }

    std::vector<AccessDevice> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_access_device(item));
    }

    return result;
}

std::vector<uint32_t> parse_cpu_threads_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return {1, 10, 20};
    }

    std::vector<uint32_t> result;
    for (const std::string &item : split_csv_list(value))
    {
        unsigned long parsed = std::stoul(item);
        if (parsed == 0 || parsed > 1024)
        {
            throw std::invalid_argument("--cpu-threads values must be in [1, 1024]");
        }
        result.push_back(static_cast<uint32_t>(parsed));
    }

    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<LegacyAccessPattern> parse_pattern_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_patterns();
    }

    std::vector<LegacyAccessPattern> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_access_pattern(item));
    }

    return result;
}

std::vector<TouchMode> parse_touch_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_touch_modes();
    }

    std::vector<TouchMode> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_touch_mode(item));
    }

    return result;
}

std::vector<ManagedPolicy> parse_managed_policy_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_managed_policies();
    }

    std::vector<ManagedPolicy> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_managed_policy(item));
    }

    return result;
}

std::vector<size_t> parse_size_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return default_sizes();
    }

    std::vector<size_t> result;

    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_size_bytes(item));
    }

    return result;
}

// ==========================

void print_help(const char *program_name)
{
    std::cout
        << "CUDA memory microbenchmark for NVIDIA DGX Spark / UMA systems\n"
        << "\n"
        << "Usage:\n"
        << "  " << program_name << " [options]\n"
        << "\n"
        << "Basic options:\n"
        << "  -h, --help\n"
        << "      Show this help message and exit.\n"
        << "\n"
        << "  --dry-run\n"
        << "      Print the expanded experiment plan and exit without running kernels.\n"
        << "      Useful to check how many cases will be generated by the selected filters.\n"
        << "\n"
        << "  --verbose, -v\n"
        << "      Print detailed progress for each benchmark case.\n"
        << "      Default: compact progress summary only.\n"
        << "\n"
        << "  --output <path>\n"
        << "      Output CSV file.\n"
        << "      Default: results.csv\n"
        << "\n"
        << "  --warmup <N>\n"
        << "      Number of warmup repetitions per generated experiment case.\n"
        << "      Default: 5\n"
        << "\n"
        << "  --repetitions <N>, --reps <N>\n"
        << "      Number of measured repetitions per generated experiment case.\n"
        << "      Default: 30\n"
        << "\n"
        << "  --random-seed <N>\n"
        << "      Seed used to generate deterministic random-access permutations.\n"
        << "      Default: " << bench::DEFAULT_RANDOM_SEED << "\n"
        << "\n"
        << "Experiment dimensions:\n"
        << "  Each option accepts one value, a comma-separated list, or 'all'.\n"
        << "  Do not use spaces inside comma-separated lists.\n"
        << "\n"
        << "  --mode <all|list>\n"
        << "      Select experiment families. Valid values:\n"
        << "        single_device\n"
        << "        producer_consumer\n"
        << "        explicit_copy\n"
        << "      Examples:\n"
        << "        --mode single_device\n"
        << "        --mode producer_consumer\n"
        << "        --mode explicit_copy\n"
        << "        --mode all\n"
        << "\n"
        << "  --cpu-threads <all|list>\n"
        << "      CPU worker thread counts for CPU-consuming cases. Default: 1.\n"
        << "      all expands to 1,10,20.\n"
        << "\n"
        << "  --allocator <all|list>\n"
        << "      Valid values:\n"
        << "        malloc\n"
        << "        cudaMalloc\n"
        << "        cudaMallocManaged\n"
        << "        cudaHostAlloc\n"
        << "        mallocPlusCudaHostRegistered\n"
        << "      Examples:\n"
        << "        --allocator all\n"
        << "        --allocator cudaMalloc\n"
        << "        --allocator malloc,cudaMallocManaged\n"
        << "\n"
        << "  --device <all|list>\n"
        << "      Valid values:\n"
        << "        cpu\n"
        << "        gpu\n"
        << "      Examples:\n"
        << "        --device all\n"
        << "        --device cpu\n"
        << "        --device cpu,gpu\n"
        << "\n"
        << "  --access-pattern <all|list>\n"
        << "      Single-device access order. Also filters producer-consumer consumer access. Valid values:\n"
        << "        sequential\n"
        << "        random\n"
        << "      Examples:\n"
        << "        --access-pattern sequential\n"
        << "        --access-pattern sequential,random\n"
        << "\n"
        << "  --access-op <all|list>\n"
        << "      Single-device operation. Valid values:\n"
        << "        read\n"
        << "        write\n"
        << "      Examples:\n"
        << "        --access-op write\n"
        << "        --access-op read,write\n"
        << "\n"
        << "  --producer <all|list>\n"
        << "      Producer device filter for producer-consumer mode. Valid values: cpu, gpu.\n"
        << "\n"
        << "  --consumer <all|list>\n"
        << "      Consumer device filter for producer-consumer mode. Valid values: cpu, gpu.\n"
        << "\n"
        << "  --copy-direction <all|list>\n"
        << "      Copy direction filter for explicit-copy mode. Valid values:\n"
        << "        h2d\n"
        << "        d2h\n"
        << "        roundtrip\n"
        << "\n"
        << "  --pattern <all|list>\n"
        << "      Legacy compatibility filter. Valid values:\n"
        << "        sequential_write\n"
        << "        sequential_read\n"
        << "        random_read\n"
        << "        random_write\n"
        << "        transfer_h2d\n"
        << "        transfer_d2h\n"
        << "        transfer_roundtrip\n"
        << "        cross_device_cpu_write_gpu_read\n"
        << "        cross_device_gpu_write_cpu_read\n"
        << "      Aliases:\n"
        << "        write, read, random, rand_write, h2d, d2h, roundtrip, cw_gr, gw_cr\n"
        << "      Examples:\n"
        << "        --pattern all\n"
        << "        --pattern sequential_write\n"
        << "        --pattern sequential_read,random_read,random_write\n"
        << "        --pattern transfer_h2d,transfer_d2h,transfer_roundtrip\n"
        << "\n"
        << "  --touch <all|list>\n"
        << "      Valid values:\n"
        << "        cold\n"
        << "        warm\n"
        << "      Examples:\n"
        << "        --touch all\n"
        << "        --touch warm\n"
        << "        --touch cold,warm\n"
        << "\n"
        << "  --managed-policy <all|list>\n"
        << "      Valid values:\n"
        << "        not_applicable\n"
        << "        no_prefetch\n"
        << "        prefetch_to_cpu\n"
        << "        prefetch_to_gpu\n"
        << "      Examples:\n"
        << "        --managed-policy all\n"
        << "        --managed-policy no_prefetch\n"
        << "        --managed-policy no_prefetch,prefetch_to_gpu\n"
        << "\n"
        << "  --size <all|list>\n"
        << "      Valid examples:\n"
        << "        4KiB, 64KiB, 1MiB, 16MiB, 256MiB, 1GiB\n"
        << "      Accepted suffixes:\n"
        << "        K, KiB, M, MiB, G, GiB\n"
        << "      Examples:\n"
        << "        --size all\n"
        << "        --size 1GiB\n"
        << "        --size 256MiB,1GiB\n"
        << "\n"
        << "Invalid combinations are skipped automatically:\n"
        << "  - cudaMalloc + CPU access\n"
        << "  - non-managed allocators + managed prefetch policies\n"
        << "  - cold sequential_read and cold random_read\n"
        << "  - producer-consumer patterns skip cudaMalloc but keep malloc valid on DGX Spark\n"
        << "  - producer-consumer patterns only work with warm touch mode\n"
        << "  - transfer patterns are generated only as explicit-copy baselines:\n"
        << "      cudaMalloc + GPU + warm + not_applicable\n"
        << "\n"
        << "Examples:\n"
        << "  Full campaign across all experiment modes:\n"
        << "    " << program_name << " --mode all --allocator all --device all --access-pattern all --access-op all --touch all --managed-policy all --size all --warmup 5 --repetitions 30 --output results/spark_cuda_memory_bench.csv\n"
        << "\n"
        << "  Default producer-consumer campaign:\n"
        << "    " << program_name << " --mode producer_consumer --size 256MiB,1GiB --repetitions 10 --output results/producer_consumer.csv\n"
        << "\n"
        << "  Focused managed-memory GPU write experiment:\n"
        << "    " << program_name << " --mode single_device --allocator cudaMallocManaged --device gpu --access-pattern sequential --access-op write --touch cold,warm --managed-policy no_prefetch,prefetch_to_gpu --size 256MiB,1GiB --repetitions 10 --output results/managed_gpu_write.csv\n"
        << "\n"
        << "  Explicit transfer baseline:\n"
        << "    " << program_name << " --mode explicit_copy --copy-direction h2d,d2h,roundtrip --size 256MiB,1GiB --repetitions 30 --output results/transfer_baseline.csv\n"
        << "\n"
        << "  Preview a campaign without executing it:\n"
        << "    " << program_name << " --mode single_device --allocator cudaMallocManaged --device gpu --access-pattern sequential --access-op write --touch cold,warm --managed-policy all --size 1GiB --dry-run\n"
        << "\n";
}

/**
 * @brief Validate the benchmark configuration.
 *
 * @param config
 */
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
        if (size < sizeof(bench::data_t))
        {
            throw std::runtime_error("all buffer sizes must be >= sizeof(bench::data_t)");
        }
    }

    if (config.modes.empty())
    {
        throw std::runtime_error("at least one experiment mode is required");
    }

    if (config.allocators.empty())
    {
        throw std::runtime_error("at least one allocator is required");
    }

    if (config.devices.empty())
    {
        throw std::runtime_error("at least one access device is required");
    }

    if (config.producers.empty())
    {
        throw std::runtime_error("at least one producer device is required");
    }

    if (config.consumers.empty())
    {
        throw std::runtime_error("at least one consumer device is required");
    }

    if (config.access_patterns.empty())
    {
        throw std::runtime_error("at least one access pattern is required");
    }

    if (config.access_ops.empty())
    {
        throw std::runtime_error("at least one access operation is required");
    }

    if (config.copy_directions.empty())
    {
        throw std::runtime_error("at least one copy direction is required");
    }

    if (config.patterns.empty())
    {
        throw std::runtime_error("at least one access pattern is required");
    }
    if (config.touch_modes.empty())
    {
        throw std::runtime_error("at least one touch mode is required");
    }

    if (config.managed_policies.empty())
    {
        throw std::runtime_error("at least one managed-memory policy is required");
    }
}

/**
 * @brief Parse command-line arguments into a BenchmarkConfig struct.
 *
 */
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
        else if (arg == "--dry-run")
        {
            config.dry_run = true;
        }
        else if (arg == "--output")
        {
            config.output_csv = require_value(arg);
        }
        else if (arg == "--warmup")
        {
            config.warmup = std::stoi(require_value(arg));
        }
        else if (arg == "--repetitions" || arg == "--reps")
        {
            config.reps = std::stoi(require_value(arg));
        }
        else if (arg == "--random-seed")
        {
            config.random_seed = std::stoull(require_value(arg));
        }
        else if (arg == "--mode")
        {
            config.modes = parse_mode_list(require_value(arg));
        }
        else if (arg == "--allocator")
        {
            config.allocators = parse_allocator_list(require_value(arg));
        }
        else if (arg == "--device")
        {
            config.devices = parse_device_list(require_value(arg));
        }
        else if (arg == "--cpu-threads")
        {
            if (i + 1 >= argc)
            {
                throw std::invalid_argument("--cpu-threads requires a value");
            }
            config.cpu_threads = parse_cpu_threads_list(argv[++i]);
        }
        else if (arg == "--access-pattern")
        {
            config.access_patterns = parse_clean_access_pattern_list(require_value(arg));
            config.access_pattern_filter_set = true;
        }
        else if (arg == "--access-op")
        {
            config.access_ops = parse_access_op_list(require_value(arg));
            config.access_op_filter_set = true;
        }
        else if (arg == "--producer")
        {
            config.producers = parse_device_list(require_value(arg));
        }
        else if (arg == "--consumer")
        {
            config.consumers = parse_device_list(require_value(arg));
        }
        else if (arg == "--copy-direction")
        {
            config.copy_directions = parse_copy_direction_list(require_value(arg));
            config.copy_direction_filter_set = true;
        }
        else if (arg == "--pattern")
        {
            config.patterns = parse_pattern_list(require_value(arg));
            config.pattern_filter_set = true;
        }
        else if (arg == "--touch")
        {
            config.touch_modes = parse_touch_list(require_value(arg));
        }
        else if (arg == "--managed-policy")
        {
            config.managed_policies = parse_managed_policy_list(require_value(arg));
        }
        else if (arg == "--size")
        {
            config.sizes = parse_size_list(require_value(arg));
        }
        else if (arg == "--verbose")
        {
            config.verbose = true;
        }
        else if (arg == "-v")
        {
            config.verbose = true;
        }
        else
        {
            throw std::runtime_error(
                "Unknown argument: " + arg + "\nUse --help to see valid options.");
        }
    }

    validate_config(config);

    return config;
}

/**
 * @brief Helper for checking if cross-device pattern matches device.
 *
 */
static bool is_valid_cross_device_combination(LegacyAccessPattern pattern, AccessDevice device)
{
    if (pattern == LegacyAccessPattern::CrossDevice_CPUWrite_GPURead)
        return device == AccessDevice::GPU; // GPU reads

    if (pattern == LegacyAccessPattern::CrossDevice_GPUWrite_CPURead)
        return device == AccessDevice::CPU; // CPU reads

    return false;
}

static LegacyAccessPattern legacy_pattern_from_access(AccessPattern pattern, AccessOp op);
static bool contains_device(const std::vector<AccessDevice> &values, AccessDevice value);
static bool contains_access_pattern(const std::vector<AccessPattern> &values, AccessPattern value);
static bool contains_access_op(const std::vector<AccessOp> &values, AccessOp value);
static bool contains_copy_direction(const std::vector<CopyDirection> &values, CopyDirection value);

static bool mode_enabled(const BenchmarkConfig &config, ExperimentMode mode)
{
    return std::find(config.modes.begin(), config.modes.end(), mode) != config.modes.end();
}

static std::vector<LegacyAccessPattern> single_device_patterns_for_config(const BenchmarkConfig &config)
{
    if (config.pattern_filter_set)
    {
        return config.patterns;
    }

    std::vector<LegacyAccessPattern> patterns;

    for (AccessPattern pattern : config.access_patterns)
    {
        for (AccessOp op : config.access_ops)
        {
            patterns.push_back(legacy_pattern_from_access(pattern, op));
        }
    }

    return patterns;
}

static std::vector<LegacyAccessPattern> producer_consumer_patterns_for_config(const BenchmarkConfig &config)
{
    if (config.pattern_filter_set)
    {
        return config.patterns;
    }

    std::vector<LegacyAccessPattern> patterns;

    if (!contains_access_pattern(config.access_patterns, AccessPattern::Sequential))
    {
        return patterns;
    }

    if (contains_device(config.producers, AccessDevice::CPU) &&
        contains_device(config.consumers, AccessDevice::GPU))
    {
        patterns.push_back(LegacyAccessPattern::CrossDevice_CPUWrite_GPURead);
    }

    if (contains_device(config.producers, AccessDevice::GPU) &&
        contains_device(config.consumers, AccessDevice::CPU))
    {
        patterns.push_back(LegacyAccessPattern::CrossDevice_GPUWrite_CPURead);
    }

    return patterns;
}

static std::vector<LegacyAccessPattern> explicit_copy_patterns_for_config(const BenchmarkConfig &config)
{
    if (config.pattern_filter_set)
    {
        return config.patterns;
    }

    std::vector<LegacyAccessPattern> patterns;

    for (CopyDirection direction : config.copy_directions)
    {
        if (direction == CopyDirection::H2D)
        {
            patterns.push_back(LegacyAccessPattern::TransferH2D);
        }
        else if (direction == CopyDirection::D2H)
        {
            patterns.push_back(LegacyAccessPattern::TransferD2H);
        }
        else if (direction == CopyDirection::RoundTrip)
        {
            patterns.push_back(LegacyAccessPattern::TransferRoundTrip);
        }
    }

    return patterns;
}

static bool is_legacy_single_device_pattern(LegacyAccessPattern pattern)
{
    return pattern == LegacyAccessPattern::SequentialWrite ||
           pattern == LegacyAccessPattern::SequentialRead ||
           pattern == LegacyAccessPattern::RandomRead ||
           pattern == LegacyAccessPattern::RandomWrite;
}

static AccessPattern access_pattern_from_legacy(LegacyAccessPattern pattern)
{
    if (pattern == LegacyAccessPattern::SequentialWrite ||
        pattern == LegacyAccessPattern::SequentialRead)
    {
        return AccessPattern::Sequential;
    }

    if (pattern == LegacyAccessPattern::RandomWrite ||
        pattern == LegacyAccessPattern::RandomRead)
    {
        return AccessPattern::Random;
    }

    throw std::runtime_error("Legacy pattern is not a single-device access pattern");
}

static AccessOp access_op_from_legacy(LegacyAccessPattern pattern)
{
    if (pattern == LegacyAccessPattern::SequentialWrite ||
        pattern == LegacyAccessPattern::RandomWrite)
    {
        return AccessOp::Write;
    }

    if (pattern == LegacyAccessPattern::SequentialRead ||
        pattern == LegacyAccessPattern::RandomRead)
    {
        return AccessOp::Read;
    }

    throw std::runtime_error("Legacy pattern is not a read/write access pattern");
}

static CopyDirection copy_direction_from_legacy(LegacyAccessPattern pattern)
{
    if (pattern == LegacyAccessPattern::TransferH2D)
    {
        return CopyDirection::H2D;
    }

    if (pattern == LegacyAccessPattern::TransferD2H)
    {
        return CopyDirection::D2H;
    }

    if (pattern == LegacyAccessPattern::TransferRoundTrip)
    {
        return CopyDirection::RoundTrip;
    }

    throw std::runtime_error("Legacy pattern is not an explicit-copy pattern");
}

static ProducerConsumerSpec producer_consumer_spec_from_legacy(LegacyAccessPattern pattern)
{
    if (pattern == LegacyAccessPattern::CrossDevice_CPUWrite_GPURead)
    {
        return {AccessDevice::CPU, AccessDevice::GPU, AccessPattern::Sequential};
    }

    if (pattern == LegacyAccessPattern::CrossDevice_GPUWrite_CPURead)
    {
        return {AccessDevice::GPU, AccessDevice::CPU, AccessPattern::Sequential};
    }

    throw std::runtime_error("Legacy pattern is not a producer-consumer pattern");
}

static LegacyAccessPattern legacy_pattern_from_access(AccessPattern pattern, AccessOp op)
{
    if (pattern == AccessPattern::Sequential && op == AccessOp::Write)
    {
        return LegacyAccessPattern::SequentialWrite;
    }

    if (pattern == AccessPattern::Sequential && op == AccessOp::Read)
    {
        return LegacyAccessPattern::SequentialRead;
    }

    if (pattern == AccessPattern::Random && op == AccessOp::Write)
    {
        return LegacyAccessPattern::RandomWrite;
    }

    if (pattern == AccessPattern::Random && op == AccessOp::Read)
    {
        return LegacyAccessPattern::RandomRead;
    }

    throw std::runtime_error("Cannot convert access pattern/op to legacy pattern");
}

static bool contains_device(const std::vector<AccessDevice> &values, AccessDevice value)
{
    return std::find(values.begin(), values.end(), value) != values.end();
}

static bool contains_access_pattern(const std::vector<AccessPattern> &values, AccessPattern value)
{
    return std::find(values.begin(), values.end(), value) != values.end();
}

static bool contains_access_op(const std::vector<AccessOp> &values, AccessOp value)
{
    return std::find(values.begin(), values.end(), value) != values.end();
}

static bool contains_copy_direction(const std::vector<CopyDirection> &values, CopyDirection value)
{
    return std::find(values.begin(), values.end(), value) != values.end();
}

static bool legacy_single_device_pattern_allowed_by_clean_filters(
    const BenchmarkConfig &config,
    LegacyAccessPattern pattern)
{
    return contains_access_pattern(config.access_patterns, access_pattern_from_legacy(pattern)) &&
           contains_access_op(config.access_ops, access_op_from_legacy(pattern));
}

static bool producer_consumer_pattern_allowed_by_filters(
    const BenchmarkConfig &config,
    LegacyAccessPattern pattern)
{
    ProducerConsumerSpec spec = producer_consumer_spec_from_legacy(pattern);

    return contains_device(config.producers, spec.producer) &&
           contains_device(config.consumers, spec.consumer) &&
           contains_access_pattern(config.access_patterns, spec.consumer_pattern);
}

static bool copy_direction_allowed_by_filters(
    const BenchmarkConfig &config,
    CopyDirection direction)
{
    return contains_copy_direction(config.copy_directions, direction);
}

/**
 * @brief Helper to get CPU thread counts for a given consumer device.
 * If the device is CPU, return the configured thread counts. If the device is GPU, return {0} to indicate no CPU threads are used.
 * In the hybrid configurations, this function ensures that CPU thread counts are only applied when the consumer is CPU.
 *
 * @param config
 * @param consumer
 * @return std::vector<uint32_t>
 */
static std::vector<uint32_t> cpu_thread_options_for_consumer(const BenchmarkConfig &config, AccessDevice consumer)
{
    if (consumer == AccessDevice::CPU)
    {
        return config.cpu_threads;
    }

    return {0};
}

/**
 * @brief Generate single-device (CPU or GPU) experiment cases.
 *
 * @param config
 * @param cases
 */
static void generate_single_device_cases(const BenchmarkConfig &config, std::vector<ExperimentCase> &cases)
{
    for (MemAllocator allocator : config.allocators)
    {
        for (AccessDevice device : config.devices)
        {
            if (!is_valid_combination(allocator, device))
                continue;

            for (AccessPattern pattern : config.access_patterns)
            {
                for (AccessOp op : config.access_ops)
                {
                    ExperimentCase candidate{};
                    candidate.mode = ExperimentMode::SingleDevice;
                    candidate.single_device = {
                        device,
                        pattern,
                        op,
                        TouchMode::Warm,
                        ManagedPolicy::NoPrefetch};

                    const LegacyAccessPattern legacy_pattern = legacy_pattern_for_case(candidate);

                    if (config.pattern_filter_set &&
                        std::find(config.patterns.begin(), config.patterns.end(), legacy_pattern) == config.patterns.end())
                    {
                        continue;
                    }

                    for (TouchMode touch_mode : config.touch_modes)
                    {
                        if (!is_valid_touch_pattern(legacy_pattern, touch_mode))
                            continue;

                        for (ManagedPolicy managed_policy : config.managed_policies)
                        {
                            if (!is_valid_managed_policy(allocator, device, managed_policy, legacy_pattern))
                                continue;

                            // Handle prefetch + warm touch rule:
                            // If warm touch AND has prefetch policy, only use NoPrefetch.
                            if (touch_mode == TouchMode::Warm &&
                                (managed_policy == ManagedPolicy::PrefetchToCPU ||
                                 managed_policy == ManagedPolicy::PrefetchToGPU))
                            {
                                continue;
                            }

                            for (size_t size : config.sizes)
                            {
                                for (uint32_t cpu_threads : cpu_thread_options_for_consumer(config, device))
                                {
                                    ExperimentCase exp{};
                                    exp.mode = ExperimentMode::SingleDevice;
                                    exp.allocator = allocator;
                                    exp.size_bytes = size;
                                    exp.random_seed = config.random_seed;
                                    exp.cpu_threads = cpu_threads;

                                    exp.single_device = {
                                        device,
                                        pattern,
                                        op,
                                        touch_mode,
                                        managed_policy};

                                    cases.push_back(exp);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/**
 * @brief Generate producer-consumer (CPU<->GPU) experiment cases
 *
 * @param config
 * @param cases
 */
static void generate_producer_consumer_cases(
    const BenchmarkConfig &config,
    std::vector<ExperimentCase> &cases)
{
    if (!contains_access_pattern(config.access_patterns, AccessPattern::Sequential))
    {
        return;
    }

    const std::vector<ProducerConsumerSpec> specs = {
        {AccessDevice::CPU, AccessDevice::GPU, AccessPattern::Sequential},
        {AccessDevice::GPU, AccessDevice::CPU, AccessPattern::Sequential},
    };

    for (MemAllocator allocator : config.allocators)
    {
        // cudaMalloc cannot be consumed by CPU; malloc remains valid on DGX Spark.
        if (allocator == MemAllocator::CudaMalloc)
        {
            continue;
        }

        for (const ProducerConsumerSpec &spec : specs)
        {
            if (!contains_device(config.producers, spec.producer) ||
                !contains_device(config.consumers, spec.consumer))
            {
                continue;
            }

            ExperimentCase candidate{};
            candidate.mode = ExperimentMode::ProducerConsumer;
            candidate.producer_consumer = spec;

            const LegacyAccessPattern legacy_pattern = legacy_pattern_for_case(candidate);

            if (config.pattern_filter_set &&
                std::find(config.patterns.begin(), config.patterns.end(), legacy_pattern) == config.patterns.end())
            {
                continue;
            }

            for (size_t size : config.sizes)
            {
                for (uint32_t cpu_threads : cpu_thread_options_for_consumer(config, spec.consumer))
                {
                    ExperimentCase exp{};
                    exp.mode = ExperimentMode::ProducerConsumer;
                    exp.allocator = allocator;
                    exp.size_bytes = size;
                    exp.random_seed = config.random_seed;
                    exp.cpu_threads = cpu_threads;
                    exp.producer_consumer = spec;

                    cases.push_back(exp);
                }
            }
        }
    }
}

/**
 * @brief Generate explicit-copy baseline cases.
 *
 * @param config
 * @param cases
 */
static void generate_explicit_copy_baseline_cases(const BenchmarkConfig &config, std::vector<ExperimentCase> &cases)
{
    for (CopyDirection direction : config.copy_directions)
    {
        ExperimentCase candidate{};
        candidate.mode = ExperimentMode::ExplicitCopy;
        candidate.explicit_copy = {direction};

        const LegacyAccessPattern legacy_pattern = legacy_pattern_for_case(candidate);

        if (config.pattern_filter_set &&
            std::find(config.patterns.begin(), config.patterns.end(), legacy_pattern) == config.patterns.end())
        {
            continue;
        }

        for (size_t size : config.sizes)
        {
            ExperimentCase exp{};
            exp.mode = ExperimentMode::ExplicitCopy;
            exp.allocator = MemAllocator::CudaMalloc;
            exp.size_bytes = size;
            exp.random_seed = config.random_seed;
            exp.cpu_threads = 0;
            exp.explicit_copy = {direction};

            cases.push_back(exp);
        }
    }
}

/**
 * @brief Main experiment generator: orchestrates both single and producer/consumer cases.
 *
 * @param config
 * @return std::vector<ExperimentCase>
 */
std::vector<ExperimentCase> generate_experiment_cases(const BenchmarkConfig &config)
{
    std::vector<ExperimentCase> cases;

    if (mode_enabled(config, ExperimentMode::SingleDevice))
    {
        // Generate single-device cases (CPU or GPU read/write)
        generate_single_device_cases(config, cases);
    }

    if (mode_enabled(config, ExperimentMode::ProducerConsumer))
    {
        // Generate producer-consumer cases (CPU↔GPU/GPU↔CPU)
        generate_producer_consumer_cases(config, cases);
    }

    if (mode_enabled(config, ExperimentMode::ExplicitCopy))
    {
        // Generate explicit-copy baseline cases (H2D/D2H/roundtrip)
        generate_explicit_copy_baseline_cases(config, cases);
    }

    if (cases.empty())
    {
        throw std::runtime_error(
            "No valid experiment cases generated. Check your filters.");
    }

    return cases;
}

/* Temporal helpers & parsers for making the refactorization safer */

std::string access_label_for_case(const ExperimentCase &exp)
{
    switch (exp.mode)
    {
    case ExperimentMode::SingleDevice:
        if (exp.single_device.pattern == AccessPattern::Sequential &&
            exp.single_device.op == AccessOp::Read)
        {
            return "sequential_read";
        }

        if (exp.single_device.pattern == AccessPattern::Sequential &&
            exp.single_device.op == AccessOp::Write)
        {
            return "sequential_write";
        }

        if (exp.single_device.pattern == AccessPattern::Random &&
            exp.single_device.op == AccessOp::Read)
        {
            return "random_read";
        }

        if (exp.single_device.pattern == AccessPattern::Random &&
            exp.single_device.op == AccessOp::Write)
        {
            return "random_write";
        }

        break;

    case ExperimentMode::ProducerConsumer:
        if (exp.producer_consumer.producer == AccessDevice::CPU &&
            exp.producer_consumer.consumer == AccessDevice::GPU)
        {
            return "cross_device_cpu_write_gpu_read";
        }

        if (exp.producer_consumer.producer == AccessDevice::GPU &&
            exp.producer_consumer.consumer == AccessDevice::CPU)
        {
            return "cross_device_gpu_write_cpu_read";
        }

        break;

    case ExperimentMode::ExplicitCopy:
        if (exp.explicit_copy.direction == CopyDirection::H2D)
        {
            return "copy_h2d";
        }

        if (exp.explicit_copy.direction == CopyDirection::D2H)
        {
            return "copy_d2h";
        }

        if (exp.explicit_copy.direction == CopyDirection::RoundTrip)
        {
            return "copy_roundtrip";
        }

        break;
    }

    throw std::runtime_error("Cannot determine access label for experiment case");
}

bool is_read_case(const ExperimentCase &exp)
{
    if (exp.mode == ExperimentMode::SingleDevice)
    {
        return exp.single_device.op == AccessOp::Read;
    }

    if (exp.mode == ExperimentMode::ProducerConsumer)
    {
        return true;
    }

    return false;
}

bool is_write_case(const ExperimentCase &exp)
{
    return exp.mode == ExperimentMode::SingleDevice &&
           exp.single_device.op == AccessOp::Write;
}

bool is_transfer_case(const ExperimentCase &exp)
{
    return exp.mode == ExperimentMode::ExplicitCopy;
}

bool is_producer_consumer_case(const ExperimentCase &exp)
{
    return exp.mode == ExperimentMode::ProducerConsumer;
}

LegacyAccessPattern legacy_pattern_for_case(const ExperimentCase &exp)
{
    switch (exp.mode)
    {
    case ExperimentMode::SingleDevice:
        if (exp.single_device.pattern == AccessPattern::Sequential &&
            exp.single_device.op == AccessOp::Write)
        {
            return LegacyAccessPattern::SequentialWrite;
        }

        if (exp.single_device.pattern == AccessPattern::Sequential &&
            exp.single_device.op == AccessOp::Read)
        {
            return LegacyAccessPattern::SequentialRead;
        }

        if (exp.single_device.pattern == AccessPattern::Random &&
            exp.single_device.op == AccessOp::Write)
        {
            return LegacyAccessPattern::RandomWrite;
        }

        if (exp.single_device.pattern == AccessPattern::Random &&
            exp.single_device.op == AccessOp::Read)
        {
            return LegacyAccessPattern::RandomRead;
        }

        break;

    case ExperimentMode::ProducerConsumer:
        if (exp.producer_consumer.producer == AccessDevice::CPU &&
            exp.producer_consumer.consumer == AccessDevice::GPU)
        {
            return LegacyAccessPattern::CrossDevice_CPUWrite_GPURead;
        }

        if (exp.producer_consumer.producer == AccessDevice::GPU &&
            exp.producer_consumer.consumer == AccessDevice::CPU)
        {
            return LegacyAccessPattern::CrossDevice_GPUWrite_CPURead;
        }

        break;

    case ExperimentMode::ExplicitCopy:
        if (exp.explicit_copy.direction == CopyDirection::H2D)
        {
            return LegacyAccessPattern::TransferH2D;
        }

        if (exp.explicit_copy.direction == CopyDirection::D2H)
        {
            return LegacyAccessPattern::TransferD2H;
        }

        if (exp.explicit_copy.direction == CopyDirection::RoundTrip)
        {
            return LegacyAccessPattern::TransferRoundTrip;
        }

        break;
    }

    throw std::runtime_error("Cannot convert experiment case to legacy access pattern");
}

AccessDevice access_device_for_case(const ExperimentCase &exp)
{
    switch (exp.mode)
    {
    case ExperimentMode::SingleDevice:
        return exp.single_device.device;

    case ExperimentMode::ProducerConsumer:
        return exp.producer_consumer.consumer;

    case ExperimentMode::ExplicitCopy:
        return AccessDevice::GPU;
    }

    throw std::runtime_error("Cannot determine access device for experiment case");
}

TouchMode touch_mode_for_case(const ExperimentCase &exp)
{
    switch (exp.mode)
    {
    case ExperimentMode::SingleDevice:
        return exp.single_device.touch_mode;

    case ExperimentMode::ProducerConsumer:
        return TouchMode::Warm;

    case ExperimentMode::ExplicitCopy:
        return TouchMode::Warm;
    }

    throw std::runtime_error("Cannot determine touch mode for experiment case");
}

ManagedPolicy managed_policy_for_case(const ExperimentCase &exp)
{
    switch (exp.mode)
    {
    case ExperimentMode::SingleDevice:
        return exp.single_device.managed_policy;

    case ExperimentMode::ProducerConsumer:
        return ManagedPolicy::NotApplicable;

    case ExperimentMode::ExplicitCopy:
        return ManagedPolicy::NotApplicable;
    }

    throw std::runtime_error("Cannot determine managed policy for experiment case");
}