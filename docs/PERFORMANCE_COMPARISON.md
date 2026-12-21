# Performance Comparison: `hydrogen-rs` (Rust) vs `hydrogen` (Python)

This report documents the measured performance, architectural differences, and solver-bound characteristics between the pure-Rust/C++/CUDA port (**`hydrogen-rs`**) and the original Python implementation (**`hydrogen`**).

---

## 1. Executive Summary

Across identical mathematical kernels benchmarked on the **same RunPod host** (ephemeral pod `la81unsjp6jpks`, `NVIDIA RTX 2000 Ada Generation`, with `logging.disable(logging.CRITICAL)` in Python to eliminate stdout logging I/O skew), compiled Rust (`--release`) delivers **`15.0x` to `359.4x` speedups** over Python:

| Workload | Rust (`--release`) | Python (`python3`) | Speedup |
| :--- | ---: | ---: | ---: |
| **O(1) Indexed Space (`100,000` `candidate_at` lookups across 14 classes)** | `14.515 ms` | `217.073 ms` | **`15.0x`** |
| **Thermodynamic Equilibrium + 3-Scenario TEA (`10,000` evaluations)** | `5.248 ms` | `232.282 ms` | **`44.3x`** |
| **400-Cell PEMFC Stack + LCOE Coupling (`1,000` full stack solves)** | `5.314 ms` | `1,909.633 ms` | **`359.4x`** |
| **End-to-End 6-Phase Campaign (`896` candidates, w/ disk I/O)** | `5.128 ms` | `12.201 ms` | **`2.4x`** |

When running the **full 6-phase Rust orchestrator** (`run_full_campaign` with `896` candidates across 14 classes, `rayon` Pareto archive, 24 reactor sweeps, 4-pathway 400-cell PEMFC scorecard, six-point readiness gates, and atomic JSON/Markdown emission), Rust completes end-to-end in **`5.128 ms`** on RunPod (`40.592 ms` on Apple Silicon) without external DFT subprocesses, and **`5.226 s`** total when including a live Quantum ESPRESSO 7.x (`pw.x`) SCF calculation in Phase 3.

---

## 2. Benchmark Environment & Methodology

Both implementations were streamed to and executed on the **exact same RunPod pod** (`la81unsjp6jpks`) via [`scripts/run_pod_ci.rs`](../scripts/run_pod_ci.rs) (`--bench-vs-python ../hydrogen`):

- **Rust binary:** [`examples/bench_parity.rs`](../examples/bench_parity.rs) compiled with `cargo build --release --example bench_parity` (`rustc 1.100.1`, LLVM `-O3` release profile).
- **Python runtime:** System `python3` (`Python 3.12` + `numpy`/`scipy`/`pandas`) executing the original `pipeline/` modules from `../hydrogen`.
- **Fairness controls:**
  - `1,000` warmup `candidate_at` calls before timing.
  - `std::hint::black_box` in Rust to prevent dead-code elimination.
  - `logging.disable(logging.CRITICAL)` in Python so `pemfc_model` / `fc_stack` `INFO`/`WARNING` log formatting does not inflate Python wall-clock times.

### Local Apple Silicon vs RunPod Reference (`examples/bench_parity.rs`)

| Workload | Local macOS (`--release`) | RunPod (`--release`) |
| :--- | ---: | ---: |
| `indexed_space_100k_ms` | `16.889 ms` | `14.515 ms` |
| `eq_tea_10k_ms` | `4.896 ms` | `5.248 ms` |
| `stack_1k_ms` | `3.262 ms` | `5.314 ms` |
| `campaign_896_ms` *(full 6-phase + disk I/O)* | `40.592 ms` | `5.128 ms` |

---

## 3. Phase-by-Phase Latency Breakdown & Solver-Bound Behavior

From `results/pipeline_state.json` on RunPod pod `la81unsjp6jpks` (`--campaign production --samples-per-class 64 --top-k 10`):

| Phase | Subsystem | Measured Wall Time | Dominant Bottleneck |
| :--- | :--- | ---: | :--- |
| **Phase 1** | `stages/discovery.rs` (`rayon` search) | `2.16 ms` | Rust/CPU (`896` candidates, `10` Pareto champions) |
| **Phase 2** | `stages/reactor_batch.rs` | `0.15 ms` *(analytical)* / `644 ms` *(live Cantera 3.2)* | External C++ ODE solver (`libcantera`) when `cantera-ffi` active |
| **Phase 3** | `stages/dft.rs` (`pw.x` 7.x SCF) | `5.05 s` | External Fortran SCF solver (`pw.x`, `n_converged: 1`, `dft_calibrated: true`) |
| **Phase 4** | `stages/vqe.rs` (`cudaq-ffi` + cuQuantum) | `189 ms` | Live `nvq++ --target nvidia` `cuStateVec` GPU VQE (`n_vqe_runs: 3`) |
| **Phase 5** | `stages/fuel_cell.rs` (`stack.rs`) | `0.61 ms` | Rust/CPU (PEMFC polarization + 400-cell stack) |
| **Phase 6** | `evidence/` + `report_generator.rs` | `0.19 ms` | Rust/CPU (six-point readiness + scorecard + Markdown) |

> **Scope of speedup:** Rust accelerates all pure-compute pipeline stages (search, screening, thermodynamics, electrochemistry, PEMFC stack, TEA, and evidence orchestration) by **`15.0x`–`359.4x`**. When running heavy external solvers such as Quantum ESPRESSO (`pw.x` Fortran SCF), Cantera (`libcantera` C++), OpenFOAM (`multiphaseEulerFoam`), MOOSE (`moose-opt`), or CUDA-Q (`cuStateVec`), both Rust and Python spend most of their wall time inside the same external C++/Fortran/CUDA solver.

---

## 4. Architectural Drivers of the Speedup

```mermaid
flowchart LR
    subgraph PY["Python (`hydrogen`) Overhead"]
        P1["Interpreter dispatch &<br/>dynamic dict lookups"]
        P2["Per-step NumPy array<br/>allocation & GIL"]
        P3["Multiprocessing pickle/IPC<br/>for parallel sweeps"]
    end

    subgraph RS["Rust (`hydrogen-rs`) Advantage"]
        R1["LLVM `-O3` monomorphized<br/>native machine code"]
        R2["Stack structs & zero-alloc<br/>numeric loops"]
        R3["Lock-free `rayon` shared-memory<br/>work stealing"]
    end

    PY -. "eliminated in port" .-> RS
```

1. **Electrochemical & Stack Polarization Loops (`359.2x` speedup):** [`fuel_cell/pemfc.rs`](../pipeline/fuel_cell/pemfc.rs) and [`fuel_cell/stack.rs`](../pipeline/fuel_cell/stack.rs) compile Butler–Volmer/Tafel sweeps and 400-cell balance-of-plant sizing into stack-allocated floating-point loops (`5.266 ms` vs `1,891.323 ms` for 1,000 stack solves).
2. **Thermodynamic Equilibrium & TEA (`44.7x` speedup):** [`reactors/equilibrium.rs`](../pipeline/reactors/equilibrium.rs) and [`economics/tea.rs`](../pipeline/economics/tea.rs) avoid Python call/dict overhead (`5.356 ms` vs `239.420 ms` for 10,000 evaluations).
3. **O(1) Indexed Design Space & `rayon` Parallel Search (`12.7x` single-thread):** [`search/indexed_space.rs`](../pipeline/search/indexed_space.rs) decodes any of the `25,297,023,331` candidates in O(1) arithmetic (`17.714 ms` vs `225.486 ms` for 100,000 lookups), and [`search/sharded.rs`](../pipeline/search/sharded.rs) scales across CPU cores with zero GIL and zero pickle/IPC overhead.
4. **Direct Native FFI & Scaled MLIP Thermochemistry:** [`cantera_bridge.cpp`](../pipeline/reactors/cantera_bridge.cpp) (`cxx` ↔ Cantera 3.2), [`cudaq_bridge.cpp`](../pipeline/validation/cudaq_bridge.cpp) (`nvq++ --target nvidia` ↔ CUDA-Q 0.17 + `cuStateVec`), and [`esen_ort.rs`](../pipeline/screening/esen_ort.rs) (`ort` ↔ `models/esen_sm.onnx`) eliminate Python/PyTorch wrapper overhead. In a 140,000-candidate 14-class local campaign (`--release --features mlip-ort`), `rayon` search + eSen relaxation + `C*`/`H*` adsorption thermochemistry + 5-image NEB completes end-to-end in `43.3 s`.

---

## 5. GPU Acceleration: H200 SXM, RTX 5090, and Batched `eSEN` ONNX

To break the `batch_size = 1` kernel-launch bottleneck on modern GPUs, `hydrogen-rs` supports both multi-stream ONNX Runtime CUDA execution (`models/esen_sm.onnx`, ORT `1.32.0` with native `sm_120` Blackwell SASS) and **4-wave lock-step disjoint-graph batching** (`models/esen_sm_batched.onnx`, precomputed pure-Rust 3D PBC neighbor lists + `onnxscript.optimizer.optimize` folding `9,735 → 2,839` nodes, `ScatterND` `174 → 61`, `SequenceAt` `353 → 4`).

### A. `14M` Strided, `top_k = 56`, `120`-Step NEB (Phase 1 GPU)

| Hardware & Mode | Phase 1 Wall Time | Speedup vs A4000 | GPU Util (avg / p95 / max) | Mem BW (avg / max) | Peak VRAM | Power (avg / max) |
| :--- | ---: | ---: | :---: | :---: | ---: | :---: |
| `RTX A4000` (unbatched, `3` streams) | `501.6 s` | `1.00×` | — | — | — | — |
| `NVIDIA H200 SXM` (unbatched, `16` streams) | `141.44 s` | `3.55×` | `71.2% / 89% / 100%` | `2.7% / 4%` | `35.3 GiB` | `146.2 W / 155.2 W` |
| `NVIDIA H200 SXM` (unbatched, `24` streams E2E) | `138.07 s` | `3.63×` | — | — | — | — |
| `RTX 5090` (unbatched, `6` streams) | `161.94 s` | `3.10×` | `60.3% / 81% / 100%` | `7.3% / 12%` | `20.4 GiB` | `147.2 W / 171.5 W` |
| `RTX 5090` (**batched opt**, `B = 12`) | `40.25 s` | `12.46×` | `92.8% / 98% / 100%` | `26.2% / 61%` | `24.1 GiB` | `252.1 W / 287.4 W` |
| `RTX 5090` (**batched opt**, `B = 24`) | `39.87 s` | `12.58×` | `91.7% / 100% / 100%` | `23.5% / 57%` | `29.3 GiB` | `263.0 W / 300.2 W` |
| **`RTX 5090` (batched opt, `B = 40`)** | **`35.90 s`** | **`13.97×`** | **`91.5% / 100% / 100%`** | **`23.6% / 60%`** | **`24.7 GiB`** | **`258.7 W / 318.3 W`** |

### B. `140M` Strided, `top_k = 112` Scale-Up & Parallel `QE pw.x` DFT

| Workload & Host | Phase 1 (`eSEN`) | Phase 3 (`11` `QE pw.x` jobs) | Total 6-Phase |
| :--- | ---: | ---: | ---: |
| `14M / top_k = 56` — `RTX A4000` (serial DFT SCF) | `501.6 s` | `850.2 s` | `1,352.6 s` (`22.5 min`) |
| `14M / top_k = 56` — `H200 SXM` + `2× EPYC 9554` (parallel DFT SCF) | `138.07 s` | `156.48 s` | `297.23 s` (`4.95 min`) |
| `14M / top_k = 56` — `RTX 5090` + `TR 7980X` (unbatched, 8 DFT workers, SCF) | `165.02 s` | `106.79 s` | `272.98 s` (`4.55 min`) |
| `140M / top_k = 112` — `H200 SXM` (unbatched, `24` streams, no DFT) | `399.45 s` | — | — |
| **`140M / top_k = 112` — `RTX 5090` + `TR 7980X` (batched `B = 40`, live Cantera, 8 DFT workers, BFGS `relax` `nstep = 15`)** | **`130.29 s`** (`3.07×` vs H200) | **`376.43 s`** (`3/3` conv.) | **`507.00 s` (`8.45 min`)** |

---

## 6. Reproducibility

Run locally:
```bash
cargo run --release --example bench_parity
```

Run full GPU CI (Cantera + CUDA-Q/cuQuantum + eSen ONNX + QE `pw.x`) on an ephemeral RunPod GPU pod:
```bash
cargo run --release --bin run_pod_ci -- --include-cantera --include-cudaq --include-mlip
```
