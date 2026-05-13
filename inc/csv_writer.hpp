/**
 * @file csv_writer.hpp
 * @author Silvia 
 * @brief 
 * @version 0.1
 * @date 13-05-2026
 * 
 * @copyright Copyright (c) 2026
 * 
 */
#pragma once

#include "bench_types.hpp"

#include <fstream>

void write_csv_header(std::ofstream& out);
void write_csv_row(std::ofstream& out, const BenchmarkRow& row);