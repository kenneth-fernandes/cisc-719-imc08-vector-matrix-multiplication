"""
ELL-Friendly Experiment — Uniform Row Lengths
===============================================
Demonstrates the scenario where ELL (ELLPACK) format would excel:
a sparse matrix where every row has exactly the same number of non-zeros.

Usage:  python ell_uniform_experiment.py

Author: Kenneth Peter Fernandes
Course: CISC-719 | Spring 2026
Assignment: IMC08 — Vector-Matrix Multiplication
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'benchmarks'))

import numpy as np
import scipy.sparse as sp
import cupy as cp
import cupyx.scipy.sparse as csp

from benchmark_utils import benchmark_gpu, spmv_metrics


def main():
    m, n = 8192, 8192
    nnz_per_row = 80
    SEED = 42

    print("=" * 70)
    print("ELL-FRIENDLY EXPERIMENT: CSR on uniform-row matrix")
    print("=" * 70)
    print()
    print(f"Matrix: {m}x{n}, exactly {nnz_per_row} non-zeros per row")
    print(f"Total NNZ: {m * nnz_per_row:,}")
    print()

    # Build uniform sparse matrix
    rng = np.random.default_rng(SEED)
    rows, cols, vals = [], [], []
    for i in range(m):
        c = rng.choice(n, size=nnz_per_row, replace=False)
        rows.extend([i] * nnz_per_row)
        cols.extend(c)
        vals.extend(rng.standard_normal(nnz_per_row))

    A_uni = sp.csr_matrix((vals, (rows, cols)), shape=(m, n), dtype=np.float64)

    # Verify uniformity
    row_lens = np.diff(A_uni.indptr)
    assert row_lens.min() == row_lens.max() == nnz_per_row, "Rows are not uniform!"
    print(f"Row length: all rows have exactly {nnz_per_row} non-zeros")
    print(f"ELL padding waste: 0% (uniform = ideal for ELL)")

    # Compare with random sparsity
    density = nnz_per_row / n  # ~0.98%
    A_rand = sp.random(m, n, density=density, format='csr',
                       dtype=np.float64, random_state=SEED)
    rand_row_lens = np.diff(A_rand.indptr)
    ell_waste = (m * rand_row_lens.max() - A_rand.nnz) / A_rand.nnz * 100
    print(f"\nRandom matrix ({density*100:.2f}% density) row lengths:")
    print(f"  Min: {rand_row_lens.min()}, Max: {rand_row_lens.max()}, "
          f"Std: {rand_row_lens.std():.1f}")
    print(f"  ELL padding waste: {ell_waste:.0f}%")
    print()

    # GPU benchmark — uniform
    A_g = csp.csr_matrix(A_uni)
    x_g = cp.random.randn(n, dtype=cp.float64)
    cp.cuda.Stream.null.synchronize()

    t_uni = benchmark_gpu(lambda: A_g @ x_g)
    ms_uni, gf_uni, gb_uni = spmv_metrics(A_uni.nnz, m, n, t_uni)

    del A_g
    cp.get_default_memory_pool().free_all_blocks()

    # GPU benchmark — random
    A_g = csp.csr_matrix(A_rand)
    cp.cuda.Stream.null.synchronize()

    t_rand = benchmark_gpu(lambda: A_g @ x_g)
    ms_rand, gf_rand, gb_rand = spmv_metrics(A_rand.nnz, m, n, t_rand)

    del A_g, x_g
    cp.get_default_memory_pool().free_all_blocks()

    print("GPU CSR SpMV Results:")
    print(f"  Uniform rows: {ms_uni:.3f} ms, {gb_uni:.2f} GB/s")
    print(f"  Random rows:  {ms_rand:.3f} ms, {gb_rand:.2f} GB/s")
    print(f"  Speedup (uniform/random): {ms_rand / ms_uni:.2f}x")
    print()
    print("With uniform rows, ELL avoids index overhead and pads nothing.")
    print("CuPy doesn't expose ELL directly, but cuSPARSE's adaptive CSR")
    print("detects uniform patterns and optimizes accordingly.")


if __name__ == '__main__':
    main()
