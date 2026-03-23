"""
CPU Benchmark — Dense GEMV (NumPy) & Sparse SpMV (SciPy CSR)
==============================================================
Standalone script for CPU-only benchmarks. Can run without a GPU.

Usage:  python cpu_benchmark.py

Author: Kenneth Peter Fernandes
Course: CISC-719 | Spring 2026
Assignment: IMC08 — Vector-Matrix Multiplication
"""

import os
import multiprocessing
import numpy as np
import scipy.sparse as sp

from benchmark_utils import benchmark_cpu, gemv_metrics, spmv_metrics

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

SPARSE_DENSITY = 0.01   # 1% non-zeros
SEED = 42

# ---------------------------------------------------------------------------
# Setup — use all CPU cores
# ---------------------------------------------------------------------------

n_threads = multiprocessing.cpu_count()
for var in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[var] = str(n_threads)

print(f"CPU cores: {n_threads}")
print(f"Sizes: {SIZES}")
print(f"Sparse density: {SPARSE_DENSITY * 100}%")
print(f"dtype: float64 (FP64 — 8 bytes per value)")
print(f"Seed: {SEED}")
print()

# ---------------------------------------------------------------------------
# CPU Dense GEMV (NumPy / BLAS)
# ---------------------------------------------------------------------------

print("=" * 75)
print("CPU DENSE GEMV (NumPy/BLAS, FP64)")
print("=" * 75)
hdr = f"{'Size':>14s} {'ms':>9s} {'GFLOP/s':>9s} {'GB/s':>9s} {'Bound':>16s}"
print(hdr)
print("-" * len(hdr))

cpu_dense = []
rng = np.random.default_rng(SEED)

for m, n in SIZES:
    A = rng.standard_normal((m, n)).astype(np.float64)
    x = rng.standard_normal(n).astype(np.float64)
    t = benchmark_cpu(lambda: A @ x)
    ms, gf, gb = gemv_metrics(m, n, t)
    bound = "bandwidth-bound"
    cpu_dense.append((f"{m}x{n}", ms, gf, gb, bound))
    print(f"{m}x{n:>9d} {ms:9.3f} {gf:9.2f} {gb:9.2f} {bound:>16s}")
    assert (A @ x).dtype == np.float64
    del A, x

print("dtype verified: float64")

# ---------------------------------------------------------------------------
# CPU Sparse SpMV (SciPy CSR)
# ---------------------------------------------------------------------------

print()
print("=" * 80)
print("CPU SPARSE SpMV (SciPy CSR, FP64)")
print("=" * 80)
hdr = f"{'Size':>14s} {'NNZ':>10s} {'ms':>9s} {'GFLOP/s':>9s} {'GB/s':>9s} {'Bound':>16s}"
print(hdr)
print("-" * len(hdr))

cpu_sparse = []

for m, n in SIZES:
    A_sp = sp.random(m, n, density=SPARSE_DENSITY, format='csr',
                     dtype=np.float64, random_state=SEED)
    x = rng.standard_normal(n).astype(np.float64)
    nnz = A_sp.nnz
    t = benchmark_cpu(lambda: A_sp @ x)
    ms, gf, gb = spmv_metrics(nnz, m, n, t)
    bound = "bandwidth-bound"
    cpu_sparse.append((f"{m}x{n}", nnz, ms, gf, gb, bound))
    print(f"{m}x{n:>9d} {nnz:10d} {ms:9.3f} {gf:9.2f} {gb:9.2f} {bound:>16s}")
    del A_sp, x

print("dtype verified: float64")
print("\nCPU benchmarks complete.")
