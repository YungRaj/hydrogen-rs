# Turquoise Hydrogen — Autonomous Multi-Scale Catalyst Discovery (`hydrogen-rs`)

A **pure-Rust, zero-Python / zero-PyO3** computational pipeline for autonomous catalyst discovery targeting **turquoise hydrogen production** through thermocatalytic, molten-metal, NTEC, and broader electrochemical methane-conversion pathways, plus **PEM fuel cell (PEMFC)** energy conversion. It traverses a **25.3-billion-configuration** (`25,297,023,331`) O(1) indexed design space across **14 material classes** using `rayon`-parallel branch-and-bound search, native ONNX Runtime MLIP inference (`ort`), C++ Cantera 3.2 reactor multiphysics (`cxx`), Quantum ESPRESSO `pw.x` DFT/NEB, OpenFOAM / MOOSE continuum solvers, and CUDA-Q + NVIDIA cuQuantum VQE (`cxx`).

---

### 📖 Documentation & Deep-Dives

* 📐 **[Technical Architecture & Scientific Equations](docs/TECHNICAL_ARCHITECTURE.md)** — Stage boundaries, Rust/C++/CUDA FFI design, Kohn–Sham DFT/NEB, CHE ORR, VQE, and fail-closed evidence gates.
* ⚡ **[Performance Comparison (Rust vs Python)](docs/PERFORMANCE_COMPARISON.md)** — RunPod apples-to-apples benchmarks (`14.7x`–`408.9x` speedups) and architectural analysis.
* 🗺️ **[Architecture & Workflow Visual Atlas](docs/ARCHITECTURE_DIAGRAMS.md)** — Mermaid diagrams of the Rust orchestrator, `rayon` search traversal, solver ownership, reactor routing, and multi-fidelity feedback.
* 🔬 **[Turquoise Hydrogen Reference Guide](docs/TURQUOISE_HYDROGEN.md)** — Literature review of thermocatalytic, molten-metal, and nanotribo-mechano-electrochemical (NTEC) methane splitting.
* ⚡ **[Fuel Cell ORR & MEA Guide](docs/FUEL_CELL.md)** — PEMFC cathode catalyst classes, CO tolerance, membrane models, and 400-cell stack energetics.
* 📚 **[Literature Benchmarks](docs/LITERATURE_BENCHMARKS.md)** — Tabulated equilibrium, BEP/CHE scaling, Ergun/hydrodynamic, and Ni(111) DFT/experimental benchmarks.
* 📏 **[Experimental Data Contract](docs/EXPERIMENTAL_DATA.md)** — Raw-data provenance, DOI enforcement, anti-synthetic contamination checks, and blinded-holdout validation.
* 🧪 **[Physical Multiphysics Cases](docs/PHYSICAL_CASES.md)** — Reactor-input, parameter-provenance, mesh-independence, and conservation-budget contracts.
* 🔁 **[Modular Multi-Fidelity Workflow](docs/MODULAR_MULTIFIDELITY_WORKFLOW.md)** — Coupling high-fidelity OpenFOAM/MOOSE closures with fast Cantera screening.
* 📋 **[ADR 0001: Pyrolysis Phase Admissibility](docs/adr/0001-pyrolysis-phase-admissibility.md)** — Phase-stability, coking-regeneration, and application-temperature admissibility rules.

---

## Overview

The pipeline answers two coupled questions end-to-end:

1. **Which catalyst best cracks methane into hydrogen + solid carbon** at high yield, low coking, and low levelized cost of hydrogen (LCOH)?
2. **Which cathode catalyst + membrane + stack design** converts that hydrogen with the highest efficiency, lowest overpotential, and highest net electrical power (LCOE)?

```mermaid
flowchart TB
    subgraph EXPLORE["1 · Explore the design space (Rust + rayon)"]
        direction LR
        SPACE["25.3B indexed candidates<br/>across 14 material classes"]
        SEARCH["Coverage-safe sharded<br/>branch-and-bound search"]
        SCREEN["Physical descriptors +<br/>ONNX Runtime (ort) MLIP"]
        ARCHIVE["Pareto archive &<br/>class champions"]
        SPACE --> SEARCH --> SCREEN --> ARCHIVE
    end

    subgraph VALIDATE["2 · Multi-fidelity validation (C++ / CUDA / External)"]
        direction LR
        REACTOR["Cantera 3.2 C++ FFI +<br/>OpenFOAM / MOOSE"]
        ATOMISTIC["Quantum ESPRESSO (pw.x)<br/>DFT / NEB + CUDA-Q VQE"]
        POWER["CHE ORR, PEMFC &<br/>400-cell stack"]
    end

    subgraph EVIDENCE["3 · Fail-closed evidence & reporting"]
        direction LR
        NOVELTY["Prior-art & experimental<br/>DOI audit"]
        REPORT["Six-point readiness &<br/>multipathway scorecard"]
        NOVELTY --> REPORT
    end

    ARCHIVE --> REACTOR --> REPORT
    ARCHIVE --> ATOMISTIC --> REPORT
    ARCHIVE --> POWER --> REPORT
    ARCHIVE --> NOVELTY

    classDef explore fill:#e8f1ff,stroke:#2563eb,color:#172554
    classDef validate fill:#e8f8ee,stroke:#15803d,color:#052e16
    classDef evidence fill:#fff7dc,stroke:#b45309,color:#451a03
    class SPACE,SEARCH,SCREEN,ARCHIVE explore
    class REACTOR,ATOMISTIC,POWER validate
    class NOVELTY,REPORT evidence
```

---

## Architecture & Key Differences from the Python Repository

| Layer | Original Python (`hydrogen`) | Rust Port (`hydrogen-rs`) |
| :--- | :--- | :--- |
| **Directory Layout** | `pipeline/<subsystem>/<module>.py` (`160` files) | Identical `pipeline/<subsystem>/<module>.rs` hierarchy (`163` files) |
| **Runtime & Dependencies** | Python 3.10+ (`numpy`, `scipy`, `pandas`, `ase`, `torch`) | **0 Python, 0 PyO3** — compiled native binaries (`hydrogen`, `run_pod_ci`) |
| **Search & Screening** | Python multiprocessing / NumPy | `rayon` data-parallel sharded sweeps over the `25,297,023,331` O(1) `indexed_space` |
| **Crystallography** | ASE (`ase.build` / `Atoms`) | Pure-Rust lattice, fcc(111), HEA, and SAC builders (`structure_builders.rs`) |
| **MLIP (eSen / FAIRChem)** | `fairchem` PyTorch runtime | Native ONNX Runtime (`ort`) tensor inference (`--features mlip-ort`) |
| **Reactors (Cantera)** | `cantera` Python bindings | Direct Rust ↔ C++ 3.2 FFI via `cxx` (`--features cantera-ffi`) |
| **Quantum / VQE** | `cudaq` Python bindings | Direct Rust ↔ C++/CUDA FFI via `cxx` (`--features cudaq-ffi`, cuQuantum GPU) |
| **QE / MOOSE / OpenFOAM** | Python `subprocess.run` | Native `std::process::Command` with fail-closed JSON & conservation contracts |
| **Verification** | `pytest` (`40` files) + `pyright` | `cargo test --all-targets` (`58` tests across `19` suites: unit, golden parity, literature, physics) |

---

## Quick Start

```bash
# Run all 58 unit, golden-parity, physics, and literature tests
cargo test --all-targets

# Include native ONNX Runtime MLIP inference tests
cargo test --all-targets --features mlip-ort

# Build optimized release binaries
cargo build --release

# Run a single-candidate pipeline evaluation
cargo run --release --bin hydrogen -- --index 181440 --mode thermocatalytic --feedstock CH4

# Run the full 6-phase production campaign (writes results/)
cargo run --release --bin hydrogen -- --campaign production --results-dir ./results --samples-per-class 64 --top-k 10
```

### Optional Native C++ / CUDA Backends

```bash
# Cantera 3.2 C++ FFI (PFR, PBR, Fluidized, MMBCR)
cargo build --release --features cantera-ffi

# ONNX Runtime C++/CUDA inference for exported eSen / FAIRChem models
cargo build --release --features mlip-ort

# CUDA-Q + NVIDIA cuQuantum GPU FFI (VQE transition-state corrections)
cargo build --release --features cudaq-ffi
```

---

## Six-Phase Campaign Flow

1. **Phase 1 — Discovery (`stages/discovery.rs`, `screening/esen_ort.rs`)**: Sharded `rayon` traversal across all 14 catalyst classes, applying ADR 0001 scope rules and optional live ONNX Runtime MLIP evaluation (`HYDROGEN_ESEN_ONNX`).
2. **Phase 2 — Reactor Batch (`stages/reactor_batch.rs`, `reactors/cantera_ffi.rs`)**: Evaluates `PFR`, `PBR`, `Fluidized`, `MMBCR`, `NTEC`, and `Electrochemical` pathways using live Cantera 3.2 C++ FFI when compiled with `--features cantera-ffi`.
3. **Phase 3 — Atomistic DFT (`stages/dft.rs`, `validation/qe_workflows.rs`)**: Generates Quantum ESPRESSO `pw.x` inputs, resolves PSLibrary `.UPF` pseudopotentials (`QE_PSEUDO_DIR`), executes `pw.x`, and parses SCF/relaxation convergence.
4. **Phase 4 — Quantum VQE (`stages/vqe.rs`, `validation/cudaq_ffi.rs`)**: Runs CUDA-Q + cuQuantum VQE active-space checks when compiled with `--features cudaq-ffi`.
5. **Phase 5 — PEMFC & 400-Cell Stack (`stages/fuel_cell.rs`, `fuel_cell/stack.rs`)**: Couples post-PSA $\mathrm{H}_2$ purity and $\mathrm{CO}/\mathrm{C}_2\mathrm{H}_4$ anode poisoning into 400-cell PEMFC stack LCOE and well-to-power efficiency.
6. **Phase 6 — Readiness & Scorecard (`evidence/campaign_status.rs`, `evidence/multipathway_scorecard.rs`)**: Emits `results/pipeline_state.json`, `results/evidence/campaign_readiness.json`, `results/evidence/multipathway_champion_scorecard.json`, and `results/reports/campaign_report.md`.

---

## CI & RunPod GPU Verification

* **GitHub Actions:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `cargo test --all-targets`, `cargo build --release`, and CLI smoke tests on every push and pull request.
* **RunPod GPU CI:** [`scripts/run_pod_ci.rs`](scripts/run_pod_ci.rs) provisions an ephemeral RunPod GPU instance, bootstraps `libcantera-devel` (`micromamba`), Quantum ESPRESSO 7.x + PSLibrary `.UPF`s, OpenFOAM (`multiphaseEulerFoam`), and an ONNX MLIP checkpoint, runs `cargo test --all-targets --features cantera-ffi,mlip-ort` and the full 6-phase campaign, and terminates the pod automatically:

```bash
# Dry-run configuration check
cargo run --bin run_pod_ci -- --dry-run

# Full live-backend RunPod CI run
cargo run --release --bin run_pod_ci -- --include-cantera --include-mlip
```
