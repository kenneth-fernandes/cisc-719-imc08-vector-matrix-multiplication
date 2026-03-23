# Nsight Profiling — Analysis & Interpretation

**Student:** Kenneth Peter Fernandes  
**Assignment:** IMC08 — Vector-Matrix Multiplication  
**Course:** CISC-719, Spring 2026  

---

## Profiling Attempt on Google Colab

### What Was Attempted

Nsight Systems (`nsys`) was used to profile the GEMV and SpMV GPU kernels. The Colab notebook (Section 9) includes cells that:

1. Write a standalone profiling script (`/tmp/gemv_profile.py`) with dense GEMV and sparse SpMV benchmarks
2. Install Nsight Systems via `apt-get update && apt-get install -y nsight-systems`
3. Run `nsys profile --stats=true` on the script

### Why It Did Not Work

Google Colab restricts certain system-level tools that require `perf_event_open` or access to GPU hardware performance counters. Nsight Systems and Nsight Compute require:
- **Root/admin access** to read hardware performance counters (PMU events)
- **`perf_event_paranoid`** set to ≤ 1 (Colab defaults to 4, the most restrictive level)
- **Compatible NVIDIA driver** with profiling support enabled (Colab's containerized environment may strip profiling capabilities)

Even after installing `nsight-systems` via `apt-get`, running `nsys profile` fails with permission errors because Colab's sandboxed container does not allow access to the kernel-level instrumentation that Nsight requires.

### Alternative: Run Nsight Locally

To collect Nsight profiles, you would need:
1. A local machine or server with an NVIDIA GPU
2. CUDA Toolkit installed (includes Nsight Systems and Nsight Compute)
3. Run with sufficient permissions: `sudo nsys profile python3 nsight_profile.py`

The profiling script is available at: `AQC08_KennethPeterFernandes_Code/profiling/nsight_profile.py`

---

## Theoretical Profiling Analysis

Since hardware profiling was not available, the following analysis is based on the **Roofline model results** and **known characteristics of GEMV/SpMV** on GPU architectures. These predictions describe what Nsight would have shown.

### Expected Nsight Systems — Timeline Summary

| Metric | Dense GEMV (8192x8192) | Sparse SpMV (8192x8192) |
|--------|----------------------|------------------------|
| Total GPU time (ms) | ~2-5 ms | ~0.5-2 ms |
| Kernel execution time (ms) | ~90-95% of total | ~80-90% of total |
| Memory transfer time (ms) | Minimal (data created on GPU) | Small (CSR arrays copied from CPU) |
| API overhead time (ms) | ~5-10% of total | ~10-20% of total |
| % time in kernels | ~90-95% | ~80-90% |
| % time in memcpy | <5% | ~10-15% (CSR array transfer) |

**Why:** Dense GEMV creates matrices directly on the GPU (`cp.random.randn`), so there is no host-to-device transfer. Sparse SpMV copies CSR arrays (values, column indices, row pointers) from CPU to GPU via `csp.csr_matrix()`, adding a small memcpy overhead. The kernel itself dominates in both cases.

### Expected Nsight Compute — Kernel Metrics

| Metric | Dense GEMV | Sparse SpMV | Reasoning |
|--------|-----------|-------------|-----------|
| DRAM Throughput (GB/s) | 70-85% of peak | 40-60% of peak | Dense has coalesced sequential reads; sparse has irregular indexed access |
| Achieved Occupancy (%) | 75-95% | 50-75% | cuBLAS is auto-tuned for high occupancy; cuSPARSE depends on row-length distribution |
| Warp Execution Efficiency (%) | ~100% | 85-95% | Dense has no divergence; sparse may have divergence due to variable row lengths |
| SM Efficiency (%) | ~100% | 90-100% | Both launch enough thread blocks to fill all SMs at 8192x8192 |
| L1 Cache Hit Rate (%) | Low (10-30%) | Low (10-20%) | Matrix A is streamed, not reused — too large for cache |
| L2 Cache Hit Rate (%) | Moderate (30-50%) | Low (15-30%) | Vector x may partially fit in L2; sparse access is more scattered |
| Compute (SM) Throughput (%) | 10-25% | 5-15% | Both are memory-bound — math units are idle waiting for data |

---

## Interpretation

### 1. Is the kernel memory-bound or compute-bound?

**Answer: Memory-bound.** GEMV has arithmetic intensity (AI) ≈ 0.25 FLOP/byte for FP64, well below the ridge point of any modern GPU (typically 10-40 FLOP/byte). This means:
- The GPU's compute units are underutilized (SM throughput ~10-25%)
- Performance is capped by how fast data can be read from DRAM (DRAM throughput ~70-85% of peak)
- Adding more compute power (faster clock, more SMs) would not help — the bottleneck is memory bandwidth

**Evidence from Roofline notebook:** All measured GEMV and SpMV points fell in the bandwidth-bound region (left of the ridge point), confirming this analysis.

### 2. How does measured bandwidth compare to the Roofline prediction?

For a T4 GPU (320 GB/s peak bandwidth):
- **Roofline predicted:** At AI = 0.25, the bandwidth ceiling gives ~80 GFLOP/s max
- **Expected Nsight measurement:** ~55-70 GFLOP/s (70-85% of the ceiling)
- **Gap explanation:** The gap between theoretical peak and measured bandwidth comes from:
  - **Memory access pattern inefficiencies:** Not every load is perfectly coalesced
  - **Kernel launch overhead:** ~5-10 microseconds per launch, noticeable for small matrices
  - **TLB (Translation Lookaside Buffer) misses:** Large matrices span many memory pages
  - **Bank conflicts in shared memory** (for the tiled kernel)
  - **ECC (Error Correcting Code) overhead:** Reduces effective bandwidth by ~5-10% on datacenter GPUs

### 3. Occupancy analysis

- **Expected achieved occupancy:** 75-95% for cuBLAS GEMV
- **Expected theoretical occupancy:** ~100% (cuBLAS is designed to maximize occupancy)
- **Why high:** cuBLAS auto-selects block sizes and register usage to maximize the number of active warps per SM. GEMV kernels use few registers per thread (the inner loop is simple: multiply-add), so register pressure is not a limiter.
- **Custom tiled kernel occupancy:** Likely lower (50-75%) because our fixed 128-thread block size and shared memory usage may not be optimal for the specific GPU.

### 4. Sparse vs Dense comparison

- **Dense DRAM throughput:** Expected 70-85% of peak — sequential, coalesced reads of matrix A row-by-row
- **Sparse DRAM throughput:** Expected 40-60% of peak — significantly lower because:
  1. **Indirect memory access:** Column indices cause threads to read non-consecutive memory addresses (uncoalesced loads)
  2. **Extra data read:** CSR format reads `col_indices` (4 bytes per NNZ) and `row_ptr` arrays in addition to values — this is "overhead" memory traffic that does no useful FLOPs
  3. **Load imbalance:** Rows with different numbers of non-zeros cause some threads to finish early and sit idle while others continue
  4. **Poor cache utilization:** Irregular access patterns evict useful cache lines before they can be reused

### 5. Optimization impact — Tiled kernel vs cuBLAS

- **cuBLAS GEMV:** Achieves near-peak bandwidth utilization through auto-tuned tile sizes, register blocking, and warp-level reduction
- **Custom tiled kernel:** Slower because:
  1. **Fixed tile size (128):** cuBLAS auto-tunes this per GPU; our fixed choice may not be optimal
  2. **No register blocking:** cuBLAS accumulates partial sums in registers across multiple elements before writing; we do one element at a time
  3. **No warp-level primitives:** cuBLAS uses `__shfl_sync()` for warp-level reductions; we rely on shared memory synchronization with `__syncthreads()`
  4. **Memory coalescing:** cuBLAS arranges memory access so all threads in a warp read consecutive addresses; our row-major layout may not achieve this

---

## Files in This Folder

| File | Description |
|------|-------------|
| `readme.md` | This analysis and interpretation guide |

> **Note:** No `.nsys-rep` or `.ncu-rep` files were generated because Nsight could not run on Google Colab due to permission restrictions. The analysis above is based on Roofline model results and known GPU architecture behavior.

---

## Quick Reference: What "Good" Looks Like for GEMV

- **DRAM Throughput:** 70-85% of peak bandwidth is excellent for a memory-bound kernel
- **Occupancy:** >50% is generally acceptable; >75% is good
- **Warp Efficiency:** Should be ~100% for dense GEMV (no divergence); may be lower for sparse
- **Compute Throughput:** Expected to be low (10-30%) since GEMV is memory-bound
- **L2 Hit Rate:** Higher for smaller matrices that fit in cache; lower for large matrices
