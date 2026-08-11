#include "csv_writer.hpp"

#include <iomanip>

void write_csv_header(std::ofstream &out)
{
    out << "experiment_mode,"
        << "allocator,"
        << "access_device,"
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
        << "alloc_time_us,"
        << "prefetch_time_us,"
        << "h2d_time_us,"
        << "d2h_time_us,"
        << "free_time_us,"
        << "access_time_us,"
        << "bandwidth_gb_s,"
        << "checksum,"
        << "status,"
        << "spark_mem_available_kb,"
        << "spark_swap_free_kb,"
        << "spark_estimated_allocatable_kb,"
        << "cuda_mem_free_bytes,"
        << "cuda_mem_total_bytes\n";
}

void write_csv_row(std::ofstream &out, const BenchmarkRow &row)
{
    out << row.experiment_mode << ","
        << row.allocator << ","
        << row.access_device << ","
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
        << std::fixed << std::setprecision(3)
        << row.alloc_time_us << ","
        << row.prefetch_time_us << ","
        << row.h2d_time_us << ","
        << row.d2h_time_us << ","
        << row.free_time_us << ","
        << row.access_time_us << ","
        << row.bandwidth_gb_s << ","
        << row.checksum << ","
        << row.status << ","
        << row.spark_mem_available_kb << ","
        << row.spark_swap_free_kb << ","
        << row.spark_estimated_allocatable_kb << ","
        << row.cuda_mem_free_bytes << ","
        << row.cuda_mem_total_bytes << "\n";
}
