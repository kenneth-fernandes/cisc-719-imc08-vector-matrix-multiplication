# AQC08 / IMC08 — Vector-Matrix Multiplication

**Student:** Kenneth Peter Fernandes  
**Course:** CISC-719 — Advanced Topics in High-Performance Computing | Spring 2026  
**Track:** A — PCAM Modernization (CPU + GPU variants)  

---

## Overview

This project benchmarks **GEMV (General Matrix-Vector Multiplication)** and **SpMV (Sparse Matrix-Vector Multiplication)** on both CPU and GPU, applying the **PCAM (Partitioning, Communication, Agglomeration, Mapping)** methodology to analyze parallel design decisions. It includes:

- CPU benchmarks using NumPy (BLAS) and SciPy (CSR sparse)
- GPU benchmarks using CuPy/cuBLAS (dense) and CuPy/cuSPARSE (sparse)
- A custom shared-memory tiled CUDA kernel compared against cuBLAS
- CSR vs ELL sparse format analysis
- Roofline model performance visualization
- Nsight profiling analysis (theoretical — Colab blocked hardware profiling)

All benchmarks use **FP64 (64-bit floating point)**, 3 warmup runs, median of 10 timed runs, and 6 matrix sizes.

---

## Repository Structure

```
cisc-719-imc08-vector-matrix-multiplication/
|
|-- AQC08_KennethPeterFernandes_Notes/       # Chapter 8 study notes
|   |-- AQC08_KennethPeterFernandes_Notes.tex    # LaTeX source
|   |-- AQC08_KennethPeterFernandes_Notes.pdf    # Compiled PDF
|   |-- Quinn_Ch_8_Matrix-Vector Multiplication.pdf  # Textbook chapter (reference)
|   +-- IMC08 - Matrix-vector Multiplication...pdf   # Module slides (reference)
|
|-- AQC08_KennethPeterFernandes_Colab/       # Main benchmark notebook
|   |-- AQC08_KennethPeterFernandes_Colab.ipynb  # CPU + GPU benchmarks, PCAM, optimizations
|   +-- AQC08_KennethPeterFernandes_AI_Usage_Log.csv
|
|-- AQC08_KennethPeterFernandes_Roofline/    # Roofline analysis notebook
|   +-- AQC08_KennethPeterFernandes_Roofline.ipynb   # GPU detection, benchmarks, Roofline plot
|
|-- AQC08_KennethPeterFernandes_Profile/     # Nsight profiling analysis
|   +-- readme.md    # Profiling attempt documentation + theoretical analysis
|
|-- AQC08_KennethPeterFernandes_Code/        # Standalone Python scripts
|   |-- benchmarks/
|   |   |-- benchmark_utils.py       # Shared timing & metric functions
|   |   |-- cpu_benchmark.py         # CPU dense GEMV + sparse SpMV
|   |   +-- gpu_benchmark.py         # GPU dense GEMV + sparse SpMV
|   |-- kernels/
|   |   +-- tiled_gemv_kernel.py     # Custom CUDA shared-memory tiled GEMV
|   |-- analysis/
|   |   |-- format_justification.py  # CSR vs ELL storage comparison
|   |   |-- roofline_model.py        # Roofline: detect GPU, benchmark, plot
|   |   +-- ell_uniform_experiment.py # Uniform row-length experiment
|   +-- profiling/
|       +-- nsight_profile.py        # Script for nsys/ncu profiling
|
|-- AQC08_KennethPeterFernandes_AI_Usage_Log.csv  # AI usage documentation
+-- README.md                                     # This file
```

---

## How to Run

### Notebooks (Google Colab — recommended)

1. Upload `AQC08_KennethPeterFernandes_Colab.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Set runtime to **GPU**: Runtime > Change runtime type > T4 GPU
3. Run all cells sequentially (Runtime > Run all) — takes ~5-10 minutes
4. Then upload and run `AQC08_KennethPeterFernandes_Roofline.ipynb` the same way
5. The Roofline notebook generates `roofline_plot.png` automatically

### Standalone Scripts (local machine with NVIDIA GPU)

```bash
cd AQC08_KennethPeterFernandes_Code/

# CPU benchmarks (no GPU required)
cd benchmarks && python cpu_benchmark.py

# GPU benchmarks (requires CUDA + CuPy)
python gpu_benchmark.py

# Custom tiled kernel comparison
cd ../kernels && python tiled_gemv_kernel.py

# CSR vs ELL analysis (no GPU required)
cd ../analysis && python format_justification.py

# Full Roofline analysis (requires CUDA + CuPy + matplotlib)
python roofline_model.py

# Nsight profiling (requires nsys installed)
cd ../profiling
nsys profile --stats=true python3 nsight_profile.py
```

### Prerequisites

- **Python 3.8+**
- **NumPy**, **SciPy**, **matplotlib**
- **CuPy** (for GPU scripts): `pip install cupy-cuda12x`
- **NVIDIA GPU** with CUDA support (for GPU scripts)

---

## Matrix Sizes Tested

| Size | Shape | Purpose |
|------|-------|---------|
| 1024 x 1024 | Small square | Cache-friendly baseline |
| 4096 x 4096 | Medium square | Moderate workload |
| 8192 x 8192 | Large square | Required by assignment |
| 16384 x 16384 | Extra-large square | Stress test |
| 16384 x 512 | Tall-skinny | Many short dot products |
| 512 x 16384 | Short-wide | Few long dot products |

Sparse matrices use **1% density** (99% zeros) in CSR format.

---

## Key Results

### Performance Characteristics
- **GEMV is memory-bound:** Arithmetic intensity ~0.25 FLOP/byte (FP64), well below the ridge point of any modern GPU
- **GPU outperforms CPU** for large matrices due to higher memory bandwidth (e.g., T4: 320 GB/s vs CPU: ~50 GB/s)
- **Dense GEMV** achieves higher bandwidth utilization than **sparse SpMV** due to coalesced memory access patterns
- **CSR** is the right sparse format for random sparsity — ELL wastes storage on padding variable-length rows
- **cuBLAS** outperforms the custom tiled kernel due to auto-tuning, register blocking, and warp-level optimizations

### PCAM Analysis Summary

| Phase | CPU | GPU |
|-------|-----|-----|
| **P** (Partition) | Each row = one task | Each output element = one thread |
| **C** (Communication) | Shared vector x via L1/L2 cache | Shared x via L2 cache / shared memory |
| **A** (Agglomerate) | BLAS groups rows into cache blocks | cuBLAS uses register blocking + tiling |
| **M** (Map) | OpenMP maps row-blocks to CPU cores | CUDA maps thread blocks to SMs |

---

## Deliverables Checklist

- [x] Notes PDF — Quinn Chapter 8 study notes (LaTeX compiled)
- [x] Colab notebook — CPU + GPU benchmarks with PCAM analysis
- [x] Roofline notebook — GPU performance model with plot
- [x] Profile folder — Nsight analysis (theoretical due to Colab restrictions)
- [x] Code folder — Standalone Python scripts
- [x] AI Usage Log — All AI interactions documented (17 entries)
- [ ] Concept video — 5-minute YouTube explanation
- [ ] Demo video — 10-minute walkthrough of notebooks and results

---

## AI Usage

All AI usage is documented in `AQC08_KennethPeterFernandes_AI_Usage_Log.csv` (17 entries). AI (Claude Opus 4.6 via Claude Code CLI) was used as a learning aid and productivity tool for:
- Understanding assignment requirements and terminology
- Building study notes from Quinn Chapter 8
- Generating notebook and script code
- Adding descriptions, explanations, and full forms for abbreviations
- Writing theoretical Nsight analysis

All AI-generated code was reviewed for correctness. All benchmark numbers are from actual execution on Google Colab, not AI-generated estimates.
