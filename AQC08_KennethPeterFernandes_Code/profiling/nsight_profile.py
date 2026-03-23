"""
Nsight Profiling Script
========================
Standalone benchmark script designed to be profiled with Nsight Systems (nsys)
or Nsight Compute (ncu). Runs dense GEMV and sparse SpMV with warmup and
measured iterations so that Nsight can clearly capture each phase.

Usage (direct):
    python nsight_profile.py

Usage (with Nsight Systems):
    nsys profile --stats=true --output=gemv_report python3 nsight_profile.py

Usage (with Nsight Compute):
    ncu --set full --output=gemv_kernel_profile python3 nsight_profile.py

Author: Kenneth Peter Fernandes
Course: CISC-719 | Spring 2026
Assignment: IMC08 — Vector-Matrix Multiplication
"""

import cupy as cp
import cupyx.scipy.sparse as csp
import scipy.sparse as sp
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
m, n = 8192, 8192
DENSITY = 0.01
SEED = 42
N_WARMUP = 3
N_MEASURED = 5

print(f"Matrix size: {m}x{n}")
print(f"Sparse density: {DENSITY * 100}%")
print(f"Warmup: {N_WARMUP}, Measured: {N_MEASURED}")
print()

# ---------------------------------------------------------------------------
# Dense GEMV (cuBLAS)
# ---------------------------------------------------------------------------
print("Phase 1: Dense GEMV (cuBLAS)...")
A = cp.random.randn(m, n, dtype=cp.float64)
x = cp.random.randn(n, dtype=cp.float64)
cp.cuda.Stream.null.synchronize()

# Warmup
for _ in range(N_WARMUP):
    y = A @ x
cp.cuda.Stream.null.synchronize()

# Measured iterations
for _ in range(N_MEASURED):
    y = A @ x
cp.cuda.Stream.null.synchronize()
print("  Done.")

del A
cp.get_default_memory_pool().free_all_blocks()

# ---------------------------------------------------------------------------
# Sparse SpMV (cuSPARSE CSR)
# ---------------------------------------------------------------------------
print("Phase 2: Sparse SpMV (cuSPARSE CSR)...")
A_sp = sp.random(m, n, density=DENSITY, format="csr",
                 dtype=np.float64, random_state=SEED)
A_g = csp.csr_matrix(A_sp)
cp.cuda.Stream.null.synchronize()

# Warmup
for _ in range(N_WARMUP):
    y = A_g @ x
cp.cuda.Stream.null.synchronize()

# Measured iterations
for _ in range(N_MEASURED):
    y = A_g @ x
cp.cuda.Stream.null.synchronize()
print("  Done.")

del A_g, x
cp.get_default_memory_pool().free_all_blocks()

print("\nAll phases complete.")
