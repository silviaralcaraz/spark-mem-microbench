#include "pointer_chase_info.hpp"
#include "mem_backends.hpp"

#include <iomanip>

namespace
{
void write_string(std::ostream &out, const std::string &value)
{
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (unsigned char c : value)
    {
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c < 32) out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else out << static_cast<char>(c);
    }
    out << '"';
}

void write_mapping(std::ostream &out, const HostMappingObservation &mapping)
{
    out << "{\"available\":" << (mapping.available ? "true" : "false")
        << ",\"classification\":";
    write_string(out, mapping.classification);
    out << ",\"reason\":";
    write_string(out, mapping.reason);
    out << ",\"start\":" << mapping.start << ",\"end\":" << mapping.end
        << ",\"resident_bytes\":" << mapping.resident_bytes
        << ",\"anon_huge_bytes\":" << mapping.huge_bytes
        << ",\"kernel_page_bytes\":" << mapping.kernel_page_bytes
        << ",\"mmu_page_bytes\":" << mapping.mmu_page_bytes
        << ",\"vm_flags\":";
    write_string(out, mapping.flags);
    out << '}';
}
}

void write_pointer_chase_info(std::ostream &out, const std::string &execution_id,
                              size_t csv_row, const ExperimentCase &exp,
                              const BenchmarkRow &row, const PointerChasePlan &plan)
{
    const bool prepared = !plan.next.empty();
    const size_t index_bytes = plan.next.size() * sizeof(bench::index_t);
    const size_t chain_bytes = plan.chain_count() * (sizeof(bench::index_t) + sizeof(size_t));
    out << "{\"execution_id\":";
    write_string(out, execution_id);
    out << ",\"csv_row\":" << csv_row << ",\"allocator\":";
    write_string(out, row.allocator);
    out << ",\"access_pattern\":";
    write_string(out, row.access_pattern);
    out << ",\"touch_mode\":";
    write_string(out, row.touch_mode);
    out << ",\"managed_policy\":";
    write_string(out, row.managed_policy);
    out << ",\"layout\":";
    write_string(out, pointer_chase_layout_to_string(exp.pointer_chase_layout));
    out << ",\"size_bytes\":" << row.size_bytes
        << ",\"random_seed\":" << row.random_seed
        << ",\"access_repeats\":" << row.access_repeats
        << ",\"repetition\":" << row.repetition
        << ",\"warmup\":" << (row.warmup ? "true" : "false")
        << ",\"chunk_size_bytes\":"
        << (exp.pointer_chase_layout == PointerChaseLayout::Global ? 0 : exp.pointer_chase_chunk_size)
        << ",\"chunk_count\":" << (prepared ? plan.chunk_count : 0)
        << ",\"worker_chains_per_launch\":" << (prepared ? plan.chains_per_launch() : 0)
        << ",\"total_graph_chains\":" << plan.chain_count()
        << ",\"launch_count\":" << (prepared ? plan.launch_count() : 0)
        << ",\"index_bytes\":" << index_bytes
        << ",\"chain_metadata_bytes\":" << chain_bytes
        << ",\"planned_gpu_bytes\":" << row.size_bytes + index_bytes + chain_bytes
        << ",\"host_plan_bytes\":" << index_bytes + chain_bytes
        << std::fixed << std::setprecision(6)
        << ",\"access_time_us\":" << row.access_time_us
        << ",\"kernel_intervals_sum_us\":" << row.pointer_chase_kernel_time_us
        << ",\"status\":";
    write_string(out, row.status);
    if (is_host_mapping(exp.allocator))
    {
        out << ",\"host_mapping\":{\"requested_policy\":";
        write_string(out, exp.allocator == MemAllocator::MmapSmall ? "no_hugepage" : "hugepage");
        out << ",\"before\":";
        write_mapping(out, row.mapping_before);
        out << ",\"after\":";
        write_mapping(out, row.mapping_after);
        out << ",\"backing_changed\":";
        if (!row.mapping_before.available || !row.mapping_after.available) out << "null";
        else out << ((row.mapping_before.classification != row.mapping_after.classification ||
                      row.mapping_before.huge_bytes != row.mapping_after.huge_bytes) ? "true" : "false");
        out << '}';
    }
    out << "}\n";
}
