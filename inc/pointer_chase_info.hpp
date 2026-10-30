#pragma once

#include "bench_config.hpp"
#include "random_access.hpp"

#include <ostream>

void write_pointer_chase_info(std::ostream &out, const std::string &execution_id,
                              size_t csv_row, const ExperimentCase &exp,
                              const BenchmarkRow &row, const PointerChasePlan &plan);
