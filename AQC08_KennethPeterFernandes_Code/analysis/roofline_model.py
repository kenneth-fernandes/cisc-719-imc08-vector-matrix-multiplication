"""
Roofline Model — GPU Performance Analysis
===========================================
Standalone script that detects GPU specs, benchmarks GEMV & SpMV,
and generates the Roofline plot as roofline_plot.png.

Usage:  python roofline_model.py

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
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for script usage
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from benchmark_utils import benchmark_gpu

# ---------------------------------------------------------------------------
# 1. Detect GPU specs
# ---------------------------------------------------------------------------

props = cp.cuda.runtime.getDeviceProperties(0)
gpu_name = props['name'].decode()
n_sm = props['multiProcessorCount']
clock_mhz = props['clockRate'] / 1000
mem_clock_mhz = props['memoryClockRate'] / 1000
mem_bus_bits = props['memoryBusWidth']

print(f"GPU: {gpu_name}")
print(f"SM Count: {n_sm}")
print(f"Core Clock: {clock_mhz:.0f} MHz")
print(f"Memory Clock: {mem_clock_mhz:.0f} MHz")
print(f"Memory Bus Width: {mem_bus_bits} bits")

# Peak bandwidth: mem_clock * bus_width_bytes * 2 (DDR)
BW_PEAK_GBS = mem_clock_mhz * 1e6 * (mem_bus_bits / 8) * 2 / 1e9
print(f"Peak memory bandwidth (theoretical): {BW_PEAK_GBS:.1f} GB/s")

# Peak FP64 FLOP/s — depends on architecture
cc = props['major'] * 10 + props['minor']
if cc >= 80:
    fp64_per_sm = 32
elif cc >= 70:
    fp64_per_sm = 32
elif cc >= 75:
    fp64_per_sm = 2
else:
    fp64_per_sm = 4

FLOP_PEAK_GFLOPS = n_sm * fp64_per_sm * 2 * clock_mhz * 1e6 / 1e9
print(f"Estimated peak FP64: {FLOP_PEAK_GFLOPS:.1f} GFLOP/s")

ridge = FLOP_PEAK_GFLOPS / BW_PEAK_GBS
print(f"Ridge point: {ridge:.2f} FLOP/byte")
print()

# ---------------------------------------------------------------------------
# 2. Benchmark
# ---------------------------------------------------------------------------

SIZES = [
    (1024, 1024),
    (4096, 4096),
    (8192, 8192),
    (16384, 16384),
    (16384, 512),
    (512, 16384),
]
SEED = 42
DENSITY = 0.01

points = []

# Dense GEMV
print("Dense GEMV measurements:")
print(f"{'Size':>14s} {'AI (FLOP/byte)':>14s} {'GFLOP/s':>10s} {'GB/s':>10s}")

for m, n in SIZES:
    A_g = cp.random.randn(m, n, dtype=cp.float64)
    x_g = cp.random.randn(n, dtype=cp.float64)
    cp.cuda.Stream.null.synchronize()
    t = benchmark_gpu(lambda: A_g @ x_g)
    flops = 2.0 * m * n
    nbytes = 8.0 * (m * n + n + m)
    ai = flops / nbytes
    gflops = flops / t / 1e9
    gbps = nbytes / t / 1e9
    points.append((f"Dense {m}x{n}", ai, gflops))
    print(f"{m}x{n:>9d} {ai:14.4f} {gflops:10.2f} {gbps:10.2f}")
    del A_g, x_g
    cp.get_default_memory_pool().free_all_blocks()

n_dense = len(points)
print()

# Sparse SpMV
print("Sparse SpMV CSR measurements:")
print(f"{'Size':>14s} {'NNZ':>10s} {'AI (FLOP/byte)':>14s} {'GFLOP/s':>10s} {'GB/s':>10s}")

for m, n in SIZES:
    A_cpu = sp.random(m, n, density=DENSITY, format='csr',
                      dtype=np.float64, random_state=SEED)
    A_g = csp.csr_matrix(A_cpu)
    x_g = cp.random.randn(n, dtype=cp.float64)
    cp.cuda.Stream.null.synchronize()
    nnz = A_cpu.nnz
    t = benchmark_gpu(lambda: A_g @ x_g)
    flops = 2.0 * nnz
    nbytes = nnz * 8.0 + nnz * 4.0 + (m + 1) * 4.0 + n * 8.0 + m * 8.0
    ai = flops / nbytes
    gflops = flops / t / 1e9
    gbps = nbytes / t / 1e9
    points.append((f"SpMV {m}x{n}", ai, gflops))
    print(f"{m}x{n:>9d} {nnz:10d} {ai:14.4f} {gflops:10.2f} {gbps:10.2f}")
    del A_g, x_g
    cp.get_default_memory_pool().free_all_blocks()

print()

# ---------------------------------------------------------------------------
# 3. Roofline Plot
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 7))

ai_range = np.logspace(-2, 3, 500)
roofline = np.minimum(BW_PEAK_GBS * ai_range, FLOP_PEAK_GFLOPS)
ax.loglog(ai_range, roofline, 'k-', linewidth=2.5, label='Roofline')

ax.loglog(ai_range, BW_PEAK_GBS * ai_range, 'b--', alpha=0.3,
          label=f'Bandwidth ceiling ({BW_PEAK_GBS:.0f} GB/s)')
ax.axhline(y=FLOP_PEAK_GFLOPS, color='r', linestyle='--', alpha=0.3,
           label=f'Compute ceiling ({FLOP_PEAK_GFLOPS:.0f} GFLOP/s)')

ax.axvline(x=ridge, color='gray', linestyle=':', alpha=0.5)
ax.annotate(f'Ridge Point\nAI={ridge:.2f}', xy=(ridge, FLOP_PEAK_GFLOPS * 0.5),
            fontsize=8, color='gray', ha='center')

dense_cmap = cm.Reds(np.linspace(0.4, 0.9, n_dense))
sparse_cmap = cm.Greens(np.linspace(0.4, 0.9, len(points) - n_dense))

for i, (label, ai, gf) in enumerate(points):
    if 'Dense' in label:
        c = dense_cmap[i]
        marker = 'o'
    else:
        c = sparse_cmap[i - n_dense]
        marker = 's'
    ax.plot(ai, gf, marker=marker, markersize=10, color=c, zorder=5,
            markeredgecolor='black', markeredgewidth=0.8)
    offset_y = 10 if (i % 2 == 0) else -15
    ax.annotate(label, (ai, gf), textcoords='offset points',
                xytext=(8, offset_y), fontsize=6.5, color=c, fontweight='bold')

ax.set_xlabel('Arithmetic Intensity (FLOP/byte)', fontsize=12)
ax.set_ylabel('Performance (GFLOP/s)', fontsize=12)
ax.set_title(f'Roofline Model — {gpu_name} (FP64)', fontsize=14)
ax.legend(loc='lower right', fontsize=9)
ax.set_xlim(0.01, 100)
ax.set_ylim(0.1, FLOP_PEAK_GFLOPS * 3)
ax.grid(True, which='both', alpha=0.2)

plt.tight_layout()
plt.savefig('roofline_plot.png', dpi=150, bbox_inches='tight')
print("Saved: roofline_plot.png")

# ---------------------------------------------------------------------------
# 4. Per-point interpretation
# ---------------------------------------------------------------------------

print()
print("=" * 70)
print("ROOFLINE INTERPRETATION")
print("=" * 70)

for label, ai, gf in points:
    bw_limit = BW_PEAK_GBS * ai
    pct_bw = (gf / bw_limit) * 100 if bw_limit > 0 else 0
    pct_compute = (gf / FLOP_PEAK_GFLOPS) * 100
    is_bw_bound = ai < ridge

    print(f"\n--- {label} ---")
    print(f"  AI = {ai:.4f} FLOP/byte")
    print(f"  Measured: {gf:.2f} GFLOP/s")
    print(f"  BW ceiling at this AI: {bw_limit:.2f} GFLOP/s ({pct_bw:.1f}% utilized)")
    print(f"  Compute ceiling: {FLOP_PEAK_GFLOPS:.1f} GFLOP/s ({pct_compute:.1f}% utilized)")
    print(f"  Bound: {'MEMORY BANDWIDTH' if is_bw_bound else 'COMPUTE'}")

print("\nDone.")
