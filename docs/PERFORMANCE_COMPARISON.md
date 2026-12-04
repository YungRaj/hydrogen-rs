# Performance Comparison: `hydrogen-rs` (Rust) vs `hydrogen` (Python)

This report documents the measured performance, architectural differences, and scaling characteristics between the pure-Rust/C++/CUDA port (**`hydrogen-rs`**) and the original Python implementation (**`hydrogen`**).

---

## 1. Executive Summary

Across identical mathematical kernels benchmarked on the **same RunPod host** (ephemeral pod `27u91tof6o4jmk`, `NVIDIA RTX 2000 Ada Generation`), compiled Rust (`--release`) delivers **`14.7x` to `408.9x` speedups** over Python:

| Workload | Rust (`--release`) | Python (`python3`) | Speedup |
| :--- | ---: | ---: | ---: |
| **O(1) Indexed Space (`100,000` `candidate_at` lookups across 14 classes)** | `15.476 ms` | `227.320 ms` | **`14.7x`** |
| **Thermodynamic Equilibrium + 3-Scenario TEA (`10,000` evaluations)** | `5.545 ms` | `244.323 ms` | **`44.1x`** |
| **400-Cell PEMFC Stack + LCOE Coupling (`1,000` full stack solves)** | `5.424 ms` | `2,217.999 ms` | **`408.9x`** |

In addition, a full end-to-end 6-phase Rust campaign (`896` candidates across all 14 catalyst classes, 24 reactor simulations, 400-cell PEMFC stack coupling, readiness checks, and atomic JSON/Markdown artifact emission) completes in **`18.163 ms`** on RunPod (`36.520 ms` on macOS Apple Silicon) when external DFT/VQE subprocesses are not invoked, and **`5.222 s`** total when including a live Quantum ESPRESSO 7.x (`pw.x`) SCF calculation in Phase 3.

---

## 2. Benchmark Environment & Methodology

To eliminate hardware variance, both implementations were streamed to and executed on the **exact same RunPod pod** via [`scripts/run_pod_ci.rs`](../scripts/run_pod_ci.rs) (`--bench-vs-python ../hydrogen`):

- **Rust binary:** [`examples/bench_parity.rs`](../examples/bench_parity.rs) compiled with `cargo build --release --example bench_parity` (`rustc 1.100.1`, LLVM `-O3` release profile).
- **Python runtime:** System `python3` (`Python 3.12` + `numpy`/`scipy`) executing the original `pipeline/` modules from `../hydrogen`.
- **Warmup & timing:** Both benchmarks run 1,000 `candidate_at` warmup calls before timing via `std::time::Instant` (Rust) and `time.perf_counter()` (Python), with `std::hint::black_box` preventing dead-code elimination in Rust and `logging.disable(logging.CRITICAL)` eliminating stdout logging overhead in Python.

### Local Apple Silicon Reference (`examples/bench_parity.rs`)

| Workload | Local macOS (`--release`) | RunPod (`--release`) |
| :--- | ---: | ---: |
| `indexed_space_100k_ms` | `22.601 ms` | `15.476 ms` |
| `eq_tea_10k_ms` | `5.480 ms` | `5.545 ms` |
| `stack_1k_ms` | `3.558 ms` | `5.424 ms` |
| `campaign_896_ms` *(full 6-phase + disk I/O)* | `36.520 ms` | `18.163 ms` |

---

## 3. Phase-by-Phase Latency Breakdown (RunPod Production Campaign)

From `results/pipeline_state.json` on RunPod pod `27u91tof6o4jmk` (`--campaign production --samples-per-class 64 --top-k 10`):

| Phase | Subsystem | Measured Wall Time | Notes |
| :--- | :--- | ---: | :--- |
| **Phase 1** | `stages/discovery.rs` (`rayon` search) | `2.36 ms` | `896` candidates evaluated, `10` Pareto champions |
| **Phase 2** | `stages/reactor_batch.rs` | `0.18 ms` | `24` reactor points (`PFR`, `PBR`, `Fluidized`, `MMBCR`); `~170 ms` with live Cantera 3.2 C++ FFI |
| **Phase 3** | `stages/dft.rs` (`pw.x` 7.x SCF) | `5.218 s` | Live Quantum ESPRESSO SCF (`n_validated: 1`, `n_converged: 1`) |
| **Phase 4** | `stages/vqe.rs` | `0.004 ms` | Feature-gated (`--features cudaq-ffi` when `nvq++` + `cudaq` enabled) |
| **Phase 5** | `stages/fuel_cell.rs` (`stack.rs`) | `0.64 ms` | Single-cell polarization + 400-cell stack (`111.78 kW` net) |
| **Phase 6** | `evidence/` + `report_generator.rs` | `0.18 ms` | Six-point readiness + scorecard + Markdown report |

---

## 4. Why Rust Is `15x`–`409x` Faster Than Python

```mermaid
flowchart LR
    subgraph PY["Python (`hydrogen`) Overhead"]
        P1["Interpreter dispatch &<br/>dynamic dict lookups"]
        P2["Per-step NumPy array<br/>allocation & GIL"]
        P3["Multiprocessing pickle/IPC<br/>for parallel sweeps"]
        P4["PyTorch/ASE runtime<br/>initialization"]
    end

    subgraph RS["Rust (`hydrogen-rs`) Advantage"]
        R1["LLVM `-O3` monomorphized<br/>native machine code"]
        R2["Stack structs & zero-alloc<br/>numeric loops"]
        R3["Lock-free `rayon` shared-memory<br/>work stealing"]
        R4["Direct `cxx` C++ FFI &<br/>`ort` ONNX Runtime"]
    end

    PY -. "eliminated in port" .-> RS
```

1. **Electrochemical & Stack Polarization Loops (`408.9x` speedup)**
   - In Python, `couple_reactor_to_pemfc_stack` builds dictionaries, converts units dynamically, runs current-density sweep loops with per-call Python/NumPy dispatch, and logs per-iteration state.
   - In Rust ([`fuel_cell/pemfc.rs`](../pipeline/fuel_cell/pemfc.rs), [`fuel_cell/stack.rs`](../pipeline/fuel_cell/stack.rs)), polarization curves, Butler–Volmer/Tafel overpotentials, crossover, CO poisoning, and 400-cell balance-of-plant sizing compile down to tight, register-resident IEEE-754 floating-point loops (`5.424 ms` for 1,000 complete 400-cell stack solves vs `2,217.999 ms` in Python).

2. **Thermodynamic Equilibrium & TEA (`44.1x` speedup)**
   - [`reactors/equilibrium.rs`](../pipeline/reactors/equilibrium.rs) and [`economics/tea.rs`](../pipeline/economics/tea.rs) evaluate Shomate/van 't Hoff methane equilibrium and 3-scenario (`optimistic`, `base`, `conservative`) LCOH calculations without Python function-call or `dict` allocation overhead (`5.545 ms` vs `244.323 ms` for 10,000 evaluations).

3. **O(1) Indexed Design Space & `rayon` Parallel Search (`14.7x` single-thread, scaling linearly with cores)**
   - [`search/indexed_space.rs`](../pipeline/search/indexed_space.rs) decodes any of the `25,297,023,331` candidates across 14 classes in O(1) arithmetic (`15.476 ms` vs `227.320 ms` for 100,000 lookups).
   - For multi-core sweeps ([`search/sharded.rs`](../pipeline/search/sharded.rs), [`screening/gpu_executor.rs`](../pipeline/screening/gpu_executor.rs)), `rayon` shares read-only tables across threads with **zero GIL and zero pickle/IPC serialization**.

4. **Direct Native FFI & Zero-Python Solver Coupling**
   - **Cantera 3.2 (`--features cantera-ffi`):** [`cantera_bridge.cpp`](../pipeline/reactors/cantera_bridge.cpp) links directly to `libcantera` via `cxx`, avoiding Python binding marshaling.
   - **MLIP (`--features mlip-ort`):** [`esen_ort.rs`](../pipeline/screening/esen_ort.rs) executes exported `.onnx` models directly via `ort` (ONNX Runtime C++/CUDA), removing PyTorch/Python startup latency.
   - **Test Suite Velocity:** All `58` Rust unit, golden-parity, physics, and literature tests compile once and execute in **`<0.25 s`** (`cargo test --all-targets`).

---

## 5. How to Reproduce This Benchmark

Run locally (Rust release timings):
```bash
cargo run --release --example bench_parity
```

Run apples-to-apples Rust vs Python on an ephemeral RunPod GPU pod (auto-terminates on completion):
```bash
cargo run --release --bin run_pod_ci -- --bench-vs-python ../hydrogen
```
