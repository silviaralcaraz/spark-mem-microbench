#include "bench_config.hpp"
#include "mem_backends.hpp"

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
        CopyDirection::RoundTrip,
        CopyDirection::H2DThenGPURead};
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

std::vector<CopyBufferMode> parse_copy_buffer_mode_list(const std::string &value)
{
    const std::string normalized = to_lower(trim(value));
    if (normalized == "all")
        return {CopyBufferMode::Cold, CopyBufferMode::Pretouched, CopyBufferMode::Pinned};
    std::vector<CopyBufferMode> modes;
    for (const auto &token : split_csv_list(normalized))
    {
        CopyBufferMode mode;
        if (token == "cold") mode = CopyBufferMode::Cold;
        else if (token == "pretouched") mode = CopyBufferMode::Pretouched;
        else if (token == "pinned") mode = CopyBufferMode::Pinned;
        else throw std::runtime_error("Invalid copy buffer mode: " + token +
            ". Valid values: cold, pretouched, pinned");
        if (std::find(modes.begin(), modes.end(), mode) == modes.end())
            modes.push_back(mode);
    }
    return modes;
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

    if (v == "h2d_gpu_read" || v == "h2d_then_gpu_read" || v == "h2d_consume")
    {
        return CopyDirection::H2DThenGPURead;
    }

    throw std::runtime_error(
        "Invalid copy direction: " + value +
        ". Valid values: h2d, d2h, roundtrip, h2d_gpu_read");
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
    if (v == "mmap_small")
    {
        return MemAllocator::MmapSmall;
    }
    if (v == "mmap_thp")
    {
        return MemAllocator::MmapTHP;
    }
    throw std::runtime_error(
        "Invalid allocator: " + value +
        ". Valid values: malloc, cudaMalloc, cudaMallocManaged, cudaHostAlloc, mallocPlusCudaHostRegistered, mmap_small, mmap_thp");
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

CpuReadKernel parse_cpu_read_kernel(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "scalar")
    {
        return CpuReadKernel::Scalar;
    }

    if (v == "cache_aware" ||
        v == "cache-aware" ||
        v == "cacheaware")
    {
        return CpuReadKernel::CacheAware;
    }

    throw std::runtime_error(
        "Invalid CPU read kernel: " + value +
        ". Valid values: scalar, cache_aware");
}
PointerChaseLayout parse_pointer_chase_layout(const std::string &value)
{
    const std::string v = to_lower(trim(value));
    if (v == "global")
    {
        return PointerChaseLayout::Global;
    }
    if (v == "chunked_concurrent")
    {
        return PointerChaseLayout::ChunkedConcurrent;
    }
    if (v == "chunked_serial")
    {
        return PointerChaseLayout::ChunkedSerial;
    }
    throw std::invalid_argument(
        "--pointer-chase-layout must be global, chunked_concurrent, or chunked_serial");
}

RandomKernel parse_random_kernel(const std::string &value)
{
    std::string v = to_lower(trim(value));

    if (v == "shuffle" || v == "permutation")
    {
        return RandomKernel::Shuffle;
    }

    if (v == "pointer_chase" ||
        v == "pointer-chase" ||
        v == "pointerchase" ||
        v == "chase")
    {
        return RandomKernel::PointerChase;
    }

    throw std::runtime_error(
        "Invalid random kernel: " + value +
        ". Valid values: shuffle, pointer_chase");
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

std::vector<uint32_t> parse_access_repeats_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return {1, 2, 4, 8, 16, 32, 64};
    }

    std::vector<uint32_t> result;
    for (const std::string &item : split_csv_list(value))
    {
        unsigned long parsed = std::stoul(item);
        if (parsed == 0 || parsed > 1000000)
        {
            throw std::invalid_argument("--access-repeats values must be in [1, 1000000]");
        }
        result.push_back(static_cast<uint32_t>(parsed));
    }

    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}
std::vector<RandomKernel> parse_random_kernel_list(const std::string &value)
{
    if (is_all_token(value))
    {
        return {RandomKernel::Shuffle, RandomKernel::PointerChase};
    }

    std::vector<RandomKernel> result;
    for (const std::string &item : split_csv_list(value))
    {
        result.push_back(parse_random_kernel(item));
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
        << "      CPU worker thread counts for CPU operations. In producer-consumer cases, this applies to the CPU producer for CPU->GPU and the CPU consumer for GPU->CPU. Default: 1.\n"
        << "      all expands to 1,10,20.\n"
        << "\n"
        << "  --access-repeats <all|list>\n"
        << "      Repeated measured accesses for single-device read cases. Default: 1.\n"
        << "      Writes, producer-consumer, and explicit-copy cases always use 1.\n"
        << "      all expands to 1,2,4,8,16,32,64.\n"
        << "\n"
        << "  --cpu-read-kernel <scalar|cache_aware>\n"
        << "      CPU read implementation for CPU single-device read cases. Default: scalar.\n"
        << "      cache_aware uses NEON/ASIMD for sequential reads and skips random reads.\n"
        << "\n"
        << "  --random-kernel <all|list>\n"
        << "      Random implementation for random-access cases. Default: shuffle.\n"
        << "      Valid values: shuffle, pointer_chase, all.\n"
        << "      all expands to shuffle,pointer_chase.\n"
        << "\n"
        << "  --pointer-chase-chains <auto|N>\n"
        << "      Pointer-chase chain count. Default: auto.\n"
        << "      auto follows the CPU thread count or GPU launch geometry.\n"
        << "      For serial chunks, N is the worker-chain count in each chunk.\n"
        << "  --pointer-chase-layout <global|chunked_concurrent|chunked_serial>\n"
        << "      Default: global. Chunked layouts require single-device GPU pointer-chase access\n"
        << "      and an explicit chain count.\n"
        << "  --pointer-chase-chunk-size <SIZE>\n"
        << "      Default: 256MiB; ignored for global access. Must divide the payload.\n"
        << "  --pointer-chase-info-output <PATH>\n"
        << "      JSONL diagnostics without changing the raw CSV. Chunked or mmap runs create\n"
        << "      <output>.pointer_chase.jsonl automatically if no path is given.\n"
        << "  --allocator <all|list>\n"
        << "      Valid values:\n"
        << "        malloc\n"
        << "        cudaMalloc\n"
        << "        cudaMallocManaged\n"
        << "        cudaHostAlloc\n"
        << "        mallocPlusCudaHostRegistered\n"
        << "        mmap_small, mmap_thp (experimental; excluded from all)\n"
        << "      mmap variants require single_device + gpu + random + pointer_chase,\n"
        << "      warm touch, no_prefetch, and PMD-size-aligned buffer sizes.\n"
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
        << "  --copy-buffer-mode <all|list>\n"
        << "      Explicit-copy buffers: cold, pretouched, pinned (default: all).\n"
        << "      cold: initialized source, untouched destination; no cache flush.\n"
        << "      pretouched: pageable host buffers and initialized destinations.\n"
        << "      pinned: cudaMallocHost buffers and initialized destinations.\n"
        << "      Independent of --touch, which selects single-device cases.\n"
        << "\n"
        << "  --copy-direction <all|list>\n"
        << "      Copy direction filter for explicit-copy mode. Valid values:\n"
        << "        h2d\n"
        << "        d2h\n"
        << "        roundtrip\n"
        << "        h2d_gpu_read\n"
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
        << "  - cold CPU reads (GPU cold reads are prepared explicitly)\n"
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
    if (std::any_of(config.allocators.begin(), config.allocators.end(), is_host_mapping))
    {
        if (config.modes != std::vector<ExperimentMode>{ExperimentMode::SingleDevice} ||
            config.devices != std::vector<AccessDevice>{AccessDevice::GPU} ||
            config.access_patterns != std::vector<AccessPattern>{AccessPattern::Random} ||
            config.random_kernels != std::vector<RandomKernel>{RandomKernel::PointerChase} ||
            config.touch_modes != std::vector<TouchMode>{TouchMode::Warm} ||
            config.managed_policies != std::vector<ManagedPolicy>{ManagedPolicy::NoPrefetch})
        {
            throw std::runtime_error("mmap variants require single_device + gpu + random + pointer_chase + warm + no_prefetch");
        }
        const size_t alignment = host_huge_page_size();
        for (size_t bytes : config.sizes)
        {
            if (bytes == 0 || bytes % alignment != 0)
                throw std::runtime_error("mmap sizes must be positive multiples of the host PMD page size");
        }
    }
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

    if (config.random_kernels.empty())
    {
        throw std::runtime_error("at least one random kernel is required");
    }

    if (config.access_patterns.empty())
    {
        throw std::runtime_error("at least one access pattern is required");
    }

    if (config.access_ops.empty())
    {
        throw std::runtime_error("at least one access operation is required");
    }

    if (config.copy_buffer_modes.empty())
        throw std::runtime_error("at least one copy buffer mode is required");

    if (config.copy_directions.empty())
    {
        throw std::runtime_error("at least one copy direction is required");
    }

    if (config.access_repeats.empty())
    {
        throw std::runtime_error("at least one access repeat count is required");
    }

    if (config.touch_modes.empty())
    {
        throw std::runtime_error("at least one touch mode is required");
    }

    if (config.managed_policies.empty())
    {
        throw std::runtime_error("at least one managed-memory policy is required");
    }

    if (config.pointer_chase_layout != PointerChaseLayout::Global)
    {
        if (config.modes != std::vector<ExperimentMode>{ExperimentMode::SingleDevice} ||
            config.devices != std::vector<AccessDevice>{AccessDevice::GPU} ||
            config.access_patterns != std::vector<AccessPattern>{AccessPattern::Random} ||
            config.random_kernels != std::vector<RandomKernel>{RandomKernel::PointerChase})
        {
            throw std::runtime_error(
                "Chunked layouts require --mode single_device --device gpu "
                "--access-pattern random --random-kernel pointer_chase");
        }
        if (config.pointer_chase_chains == 0)
        {
            throw std::runtime_error("Chunked layouts require an explicit --pointer-chase-chains N");
        }
        const size_t chunk = config.pointer_chase_chunk_size;
        if (chunk < sizeof(bench::data_t) || chunk % sizeof(bench::data_t) != 0)
        {
            throw std::runtime_error("Pointer-chase chunk size must be a positive multiple of element size");
        }
        for (size_t size : config.sizes)
        {
            if (size % chunk != 0)
            {
                throw std::runtime_error("Pointer-chase chunk size must divide every payload size");
            }
            const size_t chunks = size / chunk;
            if ((config.pointer_chase_layout == PointerChaseLayout::ChunkedConcurrent &&
                 (config.pointer_chase_chains % chunks != 0 ||
                  config.pointer_chase_chains / chunks > chunk / sizeof(bench::data_t))) ||
                (config.pointer_chase_layout == PointerChaseLayout::ChunkedSerial &&
                 config.pointer_chase_chains > chunk / sizeof(bench::data_t)))
            {
                throw std::runtime_error("Invalid pointer-chase chain distribution across chunks");
            }
        }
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
        else if (arg == "--random-kernel")
        {
            config.random_kernels = parse_random_kernel_list(require_value(arg));
        }
        else if (arg == "--pointer-chase-chains")
        {
            const std::string value = to_lower(trim(require_value(arg)));
            if (value == "auto" || value == "0")
            {
                config.pointer_chase_chains = 0;
            }
            else
            {
                try
                {
                    config.pointer_chase_chains =
                        static_cast<size_t>(std::stoull(value));
                }
                catch (const std::exception &)
                {
                    throw std::invalid_argument(
                        "--pointer-chase-chains must be auto or a positive integer");
                }

                if (config.pointer_chase_chains == 0 || value.front() == '-' ||
                    value.find_first_not_of("0123456789") != std::string::npos)
                {
                    throw std::invalid_argument(
                        "--pointer-chase-chains must be auto or a positive integer");
                }
            }
        }
        else if (arg == "--pointer-chase-layout")
        {
            config.pointer_chase_layout = parse_pointer_chase_layout(require_value(arg));
        }
        else if (arg == "--pointer-chase-chunk-size")
        {
            config.pointer_chase_chunk_size = parse_size_bytes(require_value(arg));
        }
        else if (arg == "--pointer-chase-info-output")
        {
            config.pointer_chase_info_output = require_value(arg);
        }
        else if (arg == "--access-repeats")
        {
            if (i + 1 >= argc)
            {
                throw std::invalid_argument("--access-repeats requires a value");
            }
            config.access_repeats = parse_access_repeats_list(argv[++i]);
        }
        else if (arg == "--cpu-read-kernel")
        {
            config.cpu_read_kernel = parse_cpu_read_kernel(require_value(arg));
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
        else if (arg == "--copy-buffer-mode")
        {
            config.copy_buffer_modes = parse_copy_buffer_mode_list(require_value(arg));
        }
        else if (arg == "--copy-direction")
        {
            config.copy_directions = parse_copy_direction_list(require_value(arg));
            config.copy_direction_filter_set = true;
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

    return config;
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

static bool mode_enabled(const BenchmarkConfig &config, ExperimentMode mode)
{
    return std::find(config.modes.begin(), config.modes.end(), mode) != config.modes.end();
}


static bool is_valid_touch_for_access(AccessOp op,
                                      AccessDevice device,
                                      TouchMode touch_mode)
{
    // A cold CPU read would consume uninitialized data. GPU cold reads are
    // prepared explicitly in the launcher: cudaMalloc uses GPU init plus a
    // cache thrash, while host-backed allocations use CPU initialization.
    return !(op == AccessOp::Read &&
             touch_mode == TouchMode::Cold &&
             device != AccessDevice::GPU);
}

static bool is_valid_managed_policy_for_single_device(MemAllocator allocator,
                                                      AccessDevice device,
                                                      ManagedPolicy policy)
{
    if (allocator != MemAllocator::CudaMallocManaged)
    {
        return policy == ManagedPolicy::NoPrefetch;
    }

    if (policy == ManagedPolicy::NoPrefetch)
    {
        return true;
    }

    if (policy == ManagedPolicy::PrefetchToCPU)
    {
        return device == AccessDevice::CPU;
    }

    if (policy == ManagedPolicy::PrefetchToGPU)
    {
        return device == AccessDevice::GPU;
    }

    return false;
}

/**
 * @brief Helper to get CPU thread counts for the CPU side of a case.
 * If the device is CPU, return the configured thread counts. If the device is GPU, return {0} to indicate no CPU threads are used.
 *
 * @param config
 * @param cpu_side
 * @return std::vector<uint32_t>
 */
static std::vector<uint32_t> cpu_thread_options_for_cpu_side(const BenchmarkConfig &config, AccessDevice cpu_side)
{
    if (cpu_side == AccessDevice::CPU)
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
                    if (device == AccessDevice::CPU &&
                        op == AccessOp::Read &&
                        pattern == AccessPattern::Random &&
                        config.cpu_read_kernel == CpuReadKernel::CacheAware)
                    {
                        continue;
                    }
                    const std::vector<RandomKernel> random_kernel_options =
                        pattern == AccessPattern::Random
                            ? config.random_kernels
                            : std::vector<RandomKernel>{RandomKernel::NotApplicable};

                    for (RandomKernel random_kernel : random_kernel_options)
                    {

                    ExperimentCase candidate{};
                    candidate.mode = ExperimentMode::SingleDevice;
                    candidate.single_device = {
                        device,
                        pattern,
                        op,
                        TouchMode::Warm,
                        ManagedPolicy::NoPrefetch};


                    for (TouchMode touch_mode : config.touch_modes)
                    {
                        if (!is_valid_touch_for_access(op, device, touch_mode))
                            continue;

                        for (ManagedPolicy managed_policy : config.managed_policies)
                        {
                            if (!is_valid_managed_policy_for_single_device(allocator, device, managed_policy))
                                continue;

                            // Handle prefetch + warm touch rule:
                            // If warm touch AND has prefetch policy, only use NoPrefetch.
                            if (touch_mode == TouchMode::Warm &&
                                (managed_policy == ManagedPolicy::PrefetchToCPU ||
                                 managed_policy == ManagedPolicy::PrefetchToGPU))
                            {
                                continue;
                            }

                            const std::vector<uint32_t> access_repeats =
                                op == AccessOp::Read ? config.access_repeats : std::vector<uint32_t>{1};

                            for (size_t size : config.sizes)
                            {
                                for (uint32_t cpu_threads : cpu_thread_options_for_cpu_side(config, device))
                                {
                                    for (uint32_t repeats : access_repeats)
                                    {
                                        ExperimentCase exp{};
                                        exp.mode = ExperimentMode::SingleDevice;
                                        exp.allocator = allocator;
                                        exp.size_bytes = size;
                                        exp.random_seed = config.random_seed;
                                        exp.cpu_threads = cpu_threads;
                                        exp.access_repeats = repeats;
                                        exp.cpu_read_kernel =
                                            device == AccessDevice::CPU && op == AccessOp::Read
                                                ? config.cpu_read_kernel
                                                : CpuReadKernel::NotApplicable;
                                        exp.random_kernel = random_kernel;
                                        exp.pointer_chase_chains = config.pointer_chase_chains;
                                        exp.pointer_chase_layout = config.pointer_chase_layout;
                                        exp.pointer_chase_chunk_size = config.pointer_chase_chunk_size;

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
    for (MemAllocator allocator : config.allocators)
    {
        // cudaMalloc cannot be consumed by CPU; malloc remains valid on DGX Spark.
        if (allocator == MemAllocator::CudaMalloc)
        {
            continue;
        }

        for (AccessPattern consumer_pattern : config.access_patterns)
        {
            const std::vector<ProducerConsumerSpec> specs = {
                {AccessDevice::CPU, AccessDevice::GPU, consumer_pattern},
                {AccessDevice::GPU, AccessDevice::CPU, consumer_pattern},
            };

            for (const ProducerConsumerSpec &spec : specs)
            {
                if (!contains_device(config.producers, spec.producer) ||
                    !contains_device(config.consumers, spec.consumer))
                {
                    continue;
                }
                const std::vector<RandomKernel> random_kernel_options =
                    consumer_pattern == AccessPattern::Random
                        ? config.random_kernels
                        : std::vector<RandomKernel>{RandomKernel::NotApplicable};

                for (RandomKernel random_kernel : random_kernel_options)
                {

                for (size_t size : config.sizes)
                {
                    for (uint32_t cpu_threads : cpu_thread_options_for_cpu_side(
                            config,
                            spec.producer == AccessDevice::CPU ? spec.producer : spec.consumer))
                    {
                        ExperimentCase exp{};
                        exp.mode = ExperimentMode::ProducerConsumer;
                        exp.allocator = allocator;
                        exp.size_bytes = size;
                        exp.random_seed = config.random_seed;
                        exp.cpu_threads = cpu_threads;
                        exp.producer_consumer = spec;
                        exp.random_kernel = random_kernel;
                        exp.pointer_chase_chains = config.pointer_chase_chains;

                        cases.push_back(exp);
                    }
                }
            }
                }
        }
    }
}

/**
 * @brief Generate explicit-copy baseline and CPU-to-GPU pipeline cases.
 *
 * @param config
 * @param cases
 */
static void generate_explicit_copy_baseline_cases(const BenchmarkConfig &config, std::vector<ExperimentCase> &cases)
{
    for (CopyDirection direction : config.copy_directions)
    {
        const std::vector<AccessPattern> pattern_options =
            direction == CopyDirection::H2DThenGPURead
                ? config.access_patterns
                : std::vector<AccessPattern>{AccessPattern::Sequential};

        for (AccessPattern consumer_pattern : pattern_options)
        {
            const std::vector<RandomKernel> random_kernel_options =
                consumer_pattern == AccessPattern::Random
                    ? config.random_kernels
                    : std::vector<RandomKernel>{RandomKernel::NotApplicable};

            for (RandomKernel random_kernel : random_kernel_options)
            {
                for (size_t size : config.sizes)
                {
                    const std::vector<uint32_t> cpu_thread_options =
                        direction == CopyDirection::H2DThenGPURead
                            ? config.cpu_threads
                            : std::vector<uint32_t>{0};

                    for (uint32_t cpu_threads : cpu_thread_options)
                    {
                        ExperimentCase exp{};
                        exp.mode = ExperimentMode::ExplicitCopy;
                        exp.allocator = MemAllocator::CudaMalloc;
                        exp.size_bytes = size;
                        exp.random_seed = config.random_seed;
                        exp.cpu_threads = cpu_threads;
                        exp.access_repeats = 1;
                        exp.random_kernel = random_kernel;
                        exp.pointer_chase_chains = config.pointer_chase_chains;
                        for (CopyBufferMode buffer_mode : config.copy_buffer_modes)
                        {
                            exp.explicit_copy = {direction, buffer_mode, consumer_pattern};
                            cases.push_back(exp);
                        }
                    }
                }
            }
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

/* Case classification helpers */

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
            if (exp.producer_consumer.consumer_pattern == AccessPattern::Random)
            {
                return "cross_device_cpu_write_gpu_random_read";
            }

            return "cross_device_cpu_write_gpu_read";
        }

        if (exp.producer_consumer.producer == AccessDevice::GPU &&
            exp.producer_consumer.consumer == AccessDevice::CPU)
        {
            if (exp.producer_consumer.consumer_pattern == AccessPattern::Random)
            {
                return "cross_device_gpu_write_cpu_random_read";
            }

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

        if (exp.explicit_copy.direction == CopyDirection::H2DThenGPURead)
        {
            return "copy_h2d_gpu_read";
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
        return exp.explicit_copy.buffer_mode == CopyBufferMode::Cold
            ? TouchMode::Cold : TouchMode::Warm;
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
