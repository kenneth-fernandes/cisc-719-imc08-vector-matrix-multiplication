"""
Format Justification — CSR vs ELL Storage Analysis
=====================================================
Analyzes row-length distribution of random sparse matrices to justify
why CSR (Compressed Sparse Row) is preferred over ELL (ELLPACK).

Usage:  python format_justification.py

Author: Kenneth Peter Fernandes
Course: CISC-719 | Spring 2026
Assignment: IMC08 — Vector-Matrix Multiplication
"""

import numpy as np
import scipy.sparse as sp


def analyze_format(m, n, density, seed=42):
    """Compare CSR vs ELL storage for a random sparse matrix."""
    A_sp = sp.random(m, n, density=density, format='csr',
                     dtype=np.float64, random_state=seed)

    row_lens = np.diff(A_sp.indptr)

    print(f"Matrix: {m}x{n}, density={density*100}%")
    print(f"Row length stats (nnz per row):")
    print(f"  Min: {row_lens.min()}, Max: {row_lens.max()}, "
          f"Mean: {row_lens.mean():.1f}, Std: {row_lens.std():.1f}")
    print(f"  Total NNZ: {A_sp.nnz:,}")

    ell_storage = m * row_lens.max()  # ELL pads every row to max
    csr_storage = A_sp.nnz

    print(f"\nStorage comparison (value entries):")
    print(f"  CSR: {csr_storage:,} entries")
    print(f"  ELL: {ell_storage:,} entries ({ell_storage / csr_storage:.1f}x CSR)")

    # Memory in bytes
    csr_bytes = (csr_storage * 8  # values (FP64)
                 + csr_storage * 4  # col_indices (int32)
                 + (m + 1) * 4)     # row_ptr (int32)
    ell_bytes = (ell_storage * 8    # values (FP64)
                 + ell_storage * 4)  # col_indices (int32)

    print(f"\nMemory usage:")
    print(f"  CSR: {csr_bytes / 1e6:.1f} MB")
    print(f"  ELL: {ell_bytes / 1e6:.1f} MB")
    print(f"  ELL wastes {(ell_storage / csr_storage - 1) * 100:.0f}% storage "
          f"padding short rows to max length.")

    return row_lens


def main():
    print("=" * 70)
    print("FORMAT JUSTIFICATION: CSR vs ELL")
    print("=" * 70)
    print()

    # Primary analysis: 8192x8192 at 1% density
    row_lens = analyze_format(8192, 8192, 0.01)

    print()
    print("-" * 70)
    print()

    # Show how it scales with other sizes
    for m, n in [(1024, 1024), (16384, 16384), (16384, 512), (512, 16384)]:
        analyze_format(m, n, 0.01)
        print()

    print("=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    print("""
Random sparsity produces variable row lengths (Poisson distribution).
ELL pads every row to the length of the longest row — wasteful when
row lengths vary. CSR stores exactly what's needed with zero waste.

CSR is the right choice for random sparsity patterns.
ELL suits matrices with uniform row lengths (e.g., structured grids,
banded matrices, or stencil computations).
""")


if __name__ == '__main__':
    main()
