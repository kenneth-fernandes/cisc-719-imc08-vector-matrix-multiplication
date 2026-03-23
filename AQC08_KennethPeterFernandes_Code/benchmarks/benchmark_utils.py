"""
Benchmark Utilities for GEMV & SpMV
====================================
Shared timing and metric functions used by all benchmark scripts.

Author: Kenneth Peter Fernandes
Course: CISC-719 | Spring 2026
Assignment: IMC08 — Vector-Matrix Multiplication
"""

import time
import numpy as np

try:
    import cupy as cp
    HAS_GPU = True
except ImportError:
    HAS_GPU = False


# ---------------------------------------------------------------------------
# Timing functions
# ---------------------------------------------------------------------------

def benchmark_cpu(func, n_warmup=3, n_runs=10):
    """Benchmark a CPU function. Returns median time in seconds.

    Uses time.perf_counter() — Python's highest-resolution timer.
    Warmup runs fill caches and trigger any JIT compilation.
    Median (not mean) avoids outliers from OS scheduling.
    """
    for _ in range(n_warmup):
        func()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        func()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.median(times)


def benchmark_gpu(func, n_warmup=3, n_runs=10):
    """Benchmark a GPU function using CUDA Events. Returns median time in seconds.

    CUDA Events are hardware timestamps recorded on the GPU, so they
    measure only GPU execution time — not Python overhead or CPU-GPU
    synchronization delays.
    """
    if not HAS_GPU:
        raise RuntimeError("CuPy not available — cannot benchmark GPU.")
    for _ in range(n_warmup):
        func()
        cp.cuda.Stream.null.synchronize()
    times = []
    for _ in range(n_runs):
        start = cp.cuda.Event()
        end = cp.cuda.Event()
        start.record()
        func()
        end.record()
        end.synchronize()
        times.append(cp.cuda.get_elapsed_time(start, end) / 1000.0)
    return np.median(times)


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def gemv_metrics(m, n, time_s):
    """Compute metrics for dense GEMV y = A @ x (FP64).

    Returns: (time_ms, gflops, gbps)
      - FLOPs = 2 * m * n  (one multiply + one add per element)
      - Bytes = 8 * (m*n + n + m)  (read A + read x + write y, all FP64)
    """
    flops = 2.0 * m * n
    nbytes = 8.0 * (m * n + n + m)
    return time_s * 1e3, flops / time_s / 1e9, nbytes / time_s / 1e9


def spmv_metrics(nnz, m, n, time_s):
    """Compute metrics for CSR SpMV y = A @ x (FP64).

    Returns: (time_ms, gflops, gbps)
      - FLOPs = 2 * nnz
      - Bytes = values(nnz*8) + col_idx(nnz*4) + row_ptr((m+1)*4) + x(n*8) + y(m*8)
    """
    flops = 2.0 * nnz
    nbytes = nnz * 8.0 + nnz * 4.0 + (m + 1) * 4.0 + n * 8.0 + m * 8.0
    return time_s * 1e3, flops / time_s / 1e9, nbytes / time_s / 1e9
