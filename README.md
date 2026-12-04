# hydrogen-rs

A **pure-Rust, zero-Python / zero-PyO3** port of the original [`hydrogen`](https://github.com/YungRaj/hydrogen) computational catalysis, reactor multiphysics, PEMFC stack, and techno-economic discovery pipeline.

---

## Architecture & Key Differences from the Python Version

| Layer | Original Python (`hydrogen`) | Rust Port (`hydrogen-rs`) |
| :--- | :--- | :--- |
| **Directory Layout** | `pipeline/<subsystem>/<module>.py` | Identical `pipeline/<subsystem>/<module>.rs` structure (`144` → `145` modules) |
| **Python / PyO3** | Python 3.10+ (`numpy`, `scipy`, `pandas`, `ase`) | **0 Python, 0 PyO3** — compiled native Rust binaries (`hydrogen`, `run_pod_ci`) |
| **Search & Screening** | Python multiprocessing / NumPy | `rayon` data-parallel sharded sweeps over the `25.3B` O(1) `indexed_space` |
| **Crystallography** | ASE (`ase.build` / `Atoms`) | Pure-Rust lattice, slab, HEA, and SAC builders (`structure_builders.rs`) |
| **Reactors (Cantera)** | `cantera` Python bindings | Direct Rust ↔ C++ FFI via `cxx` (`--features cantera-ffi`) |
| **Quantum / VQE** | `cudaq` Python bindings | Direct Rust ↔ C++/CUDA FFI via `cxx` (`--features cudaq-ffi`, cuQuantum GPU) |
| **MLIP (eSen / FAIRChem)** | `fairchem` PyTorch runtime | Native ONNX Runtime (`ort`) inference (`--features mlip-ort`) |
| **QE / MOOSE / OpenFOAM** | Python `subprocess.run` | Native `std::process::Command` with fail-closed JSON & conservation contracts |
| **Verification** | `pytest` + `pyright` | `cargo test` unit + golden-fixture parity suites (`< 1e-12` vs Python) |

---

## Quick Start

```bash
# Run all unit tests and golden-fixture parity suites
cargo test --all-targets

# Build optimized release binaries
cargo build --release

# Run the pure-Rust pipeline CLI on a candidate index
cargo run --release --bin hydrogen -- --index 181440 --mode thermocatalytic --feedstock CH4
```

### Optional Native C++ / CUDA Backends

Enable any external C++/CUDA solver backend at compile time when its system libraries are available:

```bash
# Cantera C++ FFI (PFR, PBR, Fluidized, MMBCR)
cargo build --release --features cantera-ffi

# CUDA-Q + NVIDIA cuQuantum GPU FFI (VQE transition-state corrections)
cargo build --release --features cudaq-ffi

# ONNX Runtime C++/CUDA inference for exported eSen / FAIRChem models
cargo build --release --features mlip-ort
```

---

## CI & RunPod Integration

* **GitHub Actions:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `cargo test --all-targets`, `cargo build --release`, and CLI smoke tests on every push and pull request.
* **RunPod CI:** [`scripts/run_pod_ci.rs`](scripts/run_pod_ci.rs) provides a zero-Python RunPod GraphQL CI runner (`cargo run --bin run_pod_ci -- --dry-run`).
