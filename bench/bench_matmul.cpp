// bench/bench_matmul.cpp — naive vs tiled matmul, plus speedup-over-PyTorch
// reference points (theoretical; user runs `python bench_pytorch.py` for the
// real comparison on their hardware).
//
// Output format: CSV to stdout so you can pipe it to your favourite plotter.
//   size,naive_GFLOPS,tiled_GFLOPS,speedup
#include "velox/memory.h"
#include "velox/ops.h"
#include "velox/tensor.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <vector>

using namespace velox;
using clk = std::chrono::high_resolution_clock;

static double gflops(int64_t M, int64_t K, int64_t N, double sec) {
    return 2.0 * M * K * N / sec / 1e9;
}

static double time_tiled(int64_t M, int64_t K, int64_t N, int reps) {
    Tensor a = Tensor::randn({M, K}, 1);
    Tensor b = Tensor::randn({K, N}, 2);
    (void)ops::matmul(a, b);  // warmup
    auto t0 = clk::now();
    for (int i = 0; i < reps; ++i) (void)ops::matmul(a, b);
    auto t1 = clk::now();
    return std::chrono::duration<double>(t1 - t0).count() / reps;
}

static double time_naive(int64_t M, int64_t K, int64_t N) {
    Tensor a = Tensor::randn({M, K}, 1);
    Tensor b = Tensor::randn({K, N}, 2);
    (void)ops::matmul_naive(a, b);  // warmup
    auto t0 = clk::now();
    (void)ops::matmul_naive(a, b);
    auto t1 = clk::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

int main() {
    RegionScope rs(64 * 1024 * 1024);
    std::cout << "size,naive_GFLOPS,tiled_GFLOPS,speedup\n";
    for (int64_t S : {128, 256, 512}) {
        double tn = time_naive(S, S, S);
        int reps = (S <= 256) ? 10 : 3;
        double tt = time_tiled(S, S, S, reps);
        double gn = gflops(S, S, S, tn);
        double gt = gflops(S, S, S, tt);
        std::printf("%lld,%.2f,%.2f,%.2fx\n",
                    static_cast<long long>(S), gn, gt, gt / gn);
    }
    return 0;
}
