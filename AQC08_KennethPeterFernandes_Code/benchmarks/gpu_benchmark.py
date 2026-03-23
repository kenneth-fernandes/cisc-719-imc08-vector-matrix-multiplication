"""
GPU Benchmark — Dense GEMV (cuBLAS) & Sparse SpMV (cuSPARSE CSR)
==================================================================
Standalone script for GPU benchmarks. Requires CUDA GPU + CuPy.

Usage:  python gpu_benchmark.py

Author: Kenneth Peter Fernandes
Course: CISC-719 | Spring 2026
Assignment: IMC08 — Vector-Matrix Multiplication
"""

import numpy as np
import scipy.sparse as sp
import cupy as cp
import cupyx.scipy.sparse as csp

from benchmark_utils import benchmark_gpu, gemv_metrics, spmv_metrics

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SIZES = [
    (1024, 1024),     # small square — fits in cache, good baseline
    (4096, 4096),     # medium square
    (8192, 8192),     # large square (required by assignment)
    (16384, 16384),   # extra-large square — stress test
    (16384, 512),     # tall-skinny (many rows, few columns)
    (512, 16384),     # short-wide (few rows, many columns)
]

SPARSE_DENSITY = 0.01
SEED = 42

# ---------------------------------------------------------------------------
# Device Info
# ---------------------------------------------------------------------------

props = cp.cuda.runtime.getDeviceProperties(0)
gpu_name = props['name'].decode()
mem_gb = props['totalGlobalMem'] / (1024**3)
print(f"GPU: {gpu_name}")
print(f"Global Memory: {mem_gb:.1f} GB")
print(f"SM Count: {props['multiProcessorCount']}")
print(f"Compute Capability: {props['major']}.{props['minor']}")
print(f"CUDA Runtime: {cp.cuda.runtime.runtimeGetVersion()}")
print()

# ---------------------------------------------------------------------------
# GPU Dense GEMV (CuPy / cuBLAS)
# ---------------------------------------------------------------------------

print("=" * 75)
print("GPU DENSE GEMV (CuPy/cuBLAS, FP64)")
print("=" * 75)
hdr = f"{'Size':>14s} {'ms':>9s} {'GFLOP/s':>9s} {'GB/s':>9s} {'Bound':>16s}"
print(hdr)
print("-" * len(hdr))

gpu_dense = []

for m, n in SIZES:
    A_g = cp.random.randn(m, n, dtype=cp.float64)
    x_g = cp.random.randn(n, dtype=cp.float64)
    cp.cuda.Stream.null.synchronize()

    t = benchmark_gpu(lambda: A_g @ x_g)
    ms, gf, gb = gemv_metrics(m, n, t)
    bound = "bandwidth-bound"
    gpu_dense.append((f"{m}x{n}", ms, gf, gb, bound))
    print(f"{m}x{n:>9d} {ms:9.3f} {gf:9.2f} {gb:9.2f} {bound:>16s}")

    # Validation vs NumPy
    y_g = cp.asnumpy(A_g @ x_g)
    y_c = cp.asnumpy(A_g) @ cp.asnumpy(x_g)
    res = np.linalg.norm(y_g - y_c) / np.linalg.norm(y_c)
    print(f"  residual vs NumPy: {res:.2e}")
    assert res < 1e-12

    del A_g, x_g
    cp.get_default_memory_pool().free_all_blocks()

print("All validated")

# ---------------------------------------------------------------------------
# GPU Sparse SpMV (CuPy / cuSPARSE CSR)
# ---------------------------------------------------------------------------

print()
print("=" * 80)
print("GPU SPARSE SpMV (CuPy/cuSPARSE CSR, FP64)")
print("=" * 80)
hdr = f"{'Size':>14s} {'NNZ':>10s} {'ms':>9s} {'GFLOP/s':>9s} {'GB/s':>9s} {'Bound':>16s}"
print(hdr)
print("-" * len(hdr))

gpu_sparse = []

for m, n in SIZES:
    A_cpu = sp.random(m, n, density=SPARSE_DENSITY, format='csr',
                      dtype=np.float64, random_state=SEED)
    A_g = csp.csr_matrix(A_cpu)
    x_g = cp.random.randn(n, dtype=cp.float64)
    cp.cuda.Stream.null.synchronize()
    nnz = A_cpu.nnz

    t = benchmark_gpu(lambda: A_g @ x_g)
    ms, gf, gb = spmv_metrics(nnz, m, n, t)
    bound = "bandwidth-bound"
    gpu_sparse.append((f"{m}x{n}", nnz, ms, gf, gb, bound))
    print(f"{m}x{n:>9d} {nnz:10d} {ms:9.3f} {gf:9.2f} {gb:9.2f} {bound:>16s}")

    # Validation vs SciPy
    y_g = cp.asnumpy(A_g @ x_g)
    y_c = A_cpu @ cp.asnumpy(x_g)
    res = np.linalg.norm(y_g - y_c) / (np.linalg.norm(y_c) + 1e-30)
    print(f"  residual vs SciPy: {res:.2e}")
    assert res < 1e-12

    del A_g, x_g
    cp.get_default_memory_pool().free_all_blocks()

print("All validated")
print("\nGPU benchmarks complete.")
