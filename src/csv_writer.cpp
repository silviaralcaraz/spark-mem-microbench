#include "csv_writer.hpp"

#include <iomanip>
#include <string>

namespace
{

std::string escape_csv_field(const std::string &value)
{
    if (value.find_first_of(",\"\n\r") == std::string::npos)
    {
        return value;
    }

    std::string escaped = "\"";
    for (char character : value)
    {
        if (character == '\"')
        {
            escaped += "\"\"";
        }
        else
        {
            escaped += character;
        }
    }
    escaped += "\"";
    return escaped;
}

} // namespace


void write_csv_header(std::ofstream &out)
{
    out << "experiment_mode,"
        << "allocator,"
        << "access_device,"
        << "random_kernel,"
        << "access_pattern,"
        << "touch_mode,"
        << "managed_policy,"
        << "cpu_threads,"
        << "access_repeats,"
        << "cpu_read_kernel,"
        << "size_bytes,"
        << "size_label,"
        << "repetition,"
        << "warmup,"
        << "random_seed,"
        << "index_generation_time_us,"
        << "pointer_chase_chains,"
        << "alloc_time_us,"
        << "initialization_time_us,"
        << "cache_flush_time_us,"
        << "prefetch_time_us,"
        << "h2d_time_us,"
        << "d2h_time_us,"
        << "free_time_us,"
        << "access_time_us,"
        << "bandwidth_gb_s,"
        << "producer_time_us,"
        << "consumer_time_us,"
        << "end_to_end_time_us,"
        << "producer_bandwidth_gb_s,"
        << "consumer_bandwidth_gb_s,"
        << "end_to_end_throughput_gb_s,"
        << "checksum,"
        << "status,"
        << "spark_mem_available_kb,"
        << "spark_swap_free_kb,"
        << "spark_estimated_allocatable_kb,"
        << "cuda_mem_free_bytes,"
        << "cuda_mem_total_bytes,"
        << "copy_buffer_mode\n";
}

void write_csv_row(std::ofstream &out, const BenchmarkRow &row)
{
    out << row.experiment_mode << ","
        << row.allocator << ","
        << row.access_device << ","
        << row.random_kernel << ","
        << row.access_pattern << ","
        << row.touch_mode << ","
        << row.managed_policy << ","
        << row.cpu_threads << ","
        << row.access_repeats << ","
        << row.cpu_read_kernel << ","
        << row.size_bytes << ","
        << row.size_label << ","
        << row.repetition << ","
        << (row.warmup ? "true" : "false") << ","
        << row.random_seed << ","
        << row.index_generation_time_us << ","
        << row.pointer_chase_chains << ","
        << std::fixed << std::setprecision(6)
        << row.alloc_time_us << ","
        << row.initialization_time_us << ","
        << row.cache_flush_time_us << ","
        << row.prefetch_time_us << ","
        << row.h2d_time_us << ","
        << row.d2h_time_us << ","
        << row.free_time_us << ","
        << row.access_time_us << ","
        << row.bandwidth_gb_s << ","
        << row.producer_time_us << ","
        << row.consumer_time_us << ","
        << row.end_to_end_time_us << ","
        << row.producer_bandwidth_gb_s << ","
        << row.consumer_bandwidth_gb_s << ","
        << row.end_to_end_throughput_gb_s << ","
        << row.checksum << ","
        << escape_csv_field(row.status) << ","
        << row.spark_mem_available_kb << ","
        << row.spark_swap_free_kb << ","
        << row.spark_estimated_allocatable_kb << ","
        << row.cuda_mem_free_bytes << ","
        << row.cuda_mem_total_bytes << ","
        << row.copy_buffer_mode << "\n";
}
