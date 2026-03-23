"""
Custom Tiled GEMV Kernel — Shared Memory Optimization
=======================================================
A hand-written CUDA kernel that tiles the vector x into shared memory
to reduce redundant global memory reads, compared against cuBLAS.

Usage:  python tiled_gemv_kernel.py

Author: Kenneth Peter Fernandes
Course: CISC-719 | Spring 2026
Assignment: IMC08 — Vector-Matrix Multiplication
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'benchmarks'))

import numpy as np
import cupy as cp

from benchmark_utils import benchmark_gpu

# ---------------------------------------------------------------------------
# Custom CUDA Kernel: Tiled GEMV with shared memory for vector x
# ---------------------------------------------------------------------------
# In GEMV (y = A @ x), every thread computing a different row reads the
# same vector x from global memory. Global memory is slow (~300 GB/s on T4).
#
# Shared memory is ~100x faster but small (48-96 KB per SM). So we:
#   1. Divide x into tiles of 128 elements
#   2. Load each tile into shared memory once
#   3. All threads in the block read x from shared memory
#   4. Repeat for the next tile
#
# This reduces global memory reads of x from (m * n) to (n * num_blocks).

tiled_gemv_kernel = cp.RawKernel(r'''
extern "C" __global__
void tiled_gemv(const double* A, const double* x, double* y, int m, int n) {
    const int TILE = 128;
    __shared__ double xs[128];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    double sum = 0.0;
    for (int t = 0; t < n; t += TILE) {
        int tid = threadIdx.x;
        if (tid < TILE && (t + tid) < n)
            xs[tid] = x[t + tid];
        __syncthreads();
        int end = min(TILE, n - t);
        for (int j = 0; j < end; j++)
            sum += A[row * n + t + j] * xs[j];
        __syncthreads();
    }
    y[row] = sum;
}
''', 'tiled_gemv')


def main():
    m, n = 8192, 8192

    print("=" * 70)
    print("TILED GEMV (shared memory) vs cuBLAS — 8192x8192, FP64")
    print("=" * 70)

    A_g = cp.random.randn(m, n, dtype=cp.float64)
    x_g = cp.random.randn(n, dtype=cp.float64)
    y_g = cp.zeros(m, dtype=cp.float64)
    cp.cuda.Stream.null.synchronize()

    # Benchmark cuBLAS
    t_cublas = benchmark_gpu(lambda: A_g @ x_g)

    # Benchmark custom tiled kernel
    threads = 128
    blocks = (m + threads - 1) // threads

    def run_tiled():
        tiled_gemv_kernel((blocks,), (threads,), (A_g, x_g, y_g, m, n))

    t_tiled = benchmark_gpu(run_tiled)

    # Validate correctness
    run_tiled()
    cp.cuda.Stream.null.synchronize()
    res = float(cp.linalg.norm(y_g - A_g @ x_g) / cp.linalg.norm(A_g @ x_g))

    print(f"cuBLAS:   {t_cublas * 1e3:.3f} ms")
    print(f"Tiled:    {t_tiled * 1e3:.3f} ms")
    print(f"Ratio:    cuBLAS is {t_tiled / t_cublas:.1f}x faster")
    print(f"Residual: {res:.2e}")
    print()
    print("Takeaway: cuBLAS uses auto-tuned tiles, register blocking, and")
    print("memory coalescing that our simple kernel cannot match.")

    del A_g, x_g, y_g
    cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
