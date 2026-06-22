#include "bench_launcher.hpp"
#include "cuda_check.hpp"

int main(int argc, char **argv)
{
    try
    {
        // Load benchmark configuration from CLI
        BenchmarkConfig config = parse_args(argc, argv);
        validate_config(config);

        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaFree(nullptr));

        run_benchmark(config);

        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 1;
    }
}