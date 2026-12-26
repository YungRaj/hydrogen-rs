# Turquoise Hydrogen — Autonomous Multi-Scale Catalyst Discovery (`hydrogen-rs`)

A **pure-Rust, zero-Python / zero-PyO3** GPU-accelerated computational pipeline for autonomous catalyst discovery targeting **turquoise hydrogen production** through thermocatalytic, molten-metal, NTEC, and broader electrochemical methane-conversion pathways, plus **PEM fuel cell (PEMFC)** energy conversion. It traverses a **25.3-billion-configuration** (`25,297,032,187`) O(1) indexed design space across **14 material classes** using `rayon`-parallel branch-and-bound search, native ONNX Runtime equivariant MLIP inference (`ort`), Cantera 3.2 C++ reactor multiphysics (`cxx`), Quantum ESPRESSO `pw.x` / `neb.x` DFT, OpenFOAM / MOOSE continuum solvers, and CUDA-Q + NVIDIA cuQuantum VQE (`cxx`).

---

### 📖 Documentation & Deep-Dives

* 📐 **[Technical Architecture and Scientific Equations](docs/TECHNICAL_ARCHITECTURE.md)** — Stage boundaries, Rust/C++/CUDA FFI design, Kohn–Sham/plane-wave DFT & NEB, CHE ORR, VQE, and fail-closed evidence gates.
* 🗺️ **[Architecture and Workflow Visual Atlas](docs/ARCHITECTURE_DIAGRAMS.md)** — Mermaid diagrams of the Rust engine, `rayon` search traversal, solver ownership, reactor routing, and multi-fidelity feedback.
* ⚡ **[Performance Comparison (Rust vs Python)](docs/PERFORMANCE_COMPARISON.md)** — RunPod apples-to-apples benchmarks (**`15.0x`–`359.4x` speedups** over Python) and phase-by-phase latency breakdown.
* 🔬 **[Turquoise Hydrogen Reference Guide](docs/TURQUOISE_HYDROGEN.md)** — Exhaustive literature review of thermocatalytic, molten-metal, and nanotribo-mechano-electrochemical (NTEC) methane splitting.
* ⚡ **[Fuel Cell ORR & MEA Guide](docs/FUEL_CELL.md)** — State-of-the-art ORR cathode catalysts, CO tolerance, membrane models, and 400-cell PEMFC stack configurations.
* 📚 **[Literature Benchmarks](docs/LITERATURE_BENCHMARKS.md)** — Automated comparison of pipeline outputs against peer-reviewed equilibrium, BEP/CHE, hydrodynamic, and Ni(111) DFT/experimental benchmarks.
* 🧪 **[Physical Multiphysics Cases](docs/PHYSICAL_CASES.md)** — Exact reactor-input, parameter-provenance, mesh-independence, and conservation-budget contracts.
* 🔁 **[Modular Multi-Fidelity Workflow](docs/MODULAR_MULTIFIDELITY_WORKFLOW.md)** — Coupling high-fidelity OpenFOAM/MOOSE closures with fast Cantera screening.
* 📏 **[Experimental Data Contract](docs/EXPERIMENTAL_DATA.md)** — Raw-data provenance, DOI enforcement, anti-synthetic contamination checks, and blinded-holdout validation.
* 📋 **[ADR 0001: Pyrolysis Phase Admissibility](docs/adr/0001-pyrolysis-phase-admissibility.md)** — Phase-stability, coking-regeneration, and application-temperature admissibility rules.

---

## Table of Contents

- [Overview](#overview)
- [Native Rust Architecture](#native-rust-architecture)
- [Current Reactor-Mode Readiness](#current-reactor-mode-readiness)
- [Design Space](#design-space)
- [Simulation Software Stack](#simulation-software-stack)
- [Pipeline Modules](#pipeline-modules)
- [Physical Models](#physical-models)
- [Building & Optional Backends](#building--optional-backends)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Hardware Requirements](#hardware-requirements)
- [How It Works — Phase by Phase](#how-it-works--phase-by-phase)
- [Outputs & Results](#outputs--results)
- [Citation](#citation)
- [License](#license)

---

## Overview

The pipeline answers two coupled questions end-to-end:

1. **Which catalyst best cracks methane into hydrogen + solid carbon** at high yield, low coking, and low levelized cost of hydrogen (LCOH)?
2. **Which cathode catalyst + membrane + stack design** converts that hydrogen with the highest efficiency and lowest overpotential, while maximizing net electrical power (LCOE)?

It does this autonomously across six phases:

```mermaid
flowchart TB
    subgraph EXPLORE["1 · Explore the design space (Rust + rayon)"]
        direction LR
        SPACE["25.3B indexed candidates<br/>across 14 material classes"]
        SEARCH["Catalyst-guided, coverage-safe<br/>branch-and-bound search"]
        SCREEN["Physical descriptors +<br/>ONNX Runtime (ort) MLIP"]
        ARCHIVE["Diverse Pareto archive &<br/>regional champions"]
        SPACE --> SEARCH --> SCREEN --> ARCHIVE
    end

    subgraph VALIDATE["2 · Evaluate independent scientific objectives"]
        direction LR
        REACTOR["Cantera 3.2 C++ FFI +<br/>OpenFOAM / MOOSE"]
        ATOMISTIC["Quantum ESPRESSO (pw.x / neb.x)<br/>+ CUDA-Q VQE"]
        POWER["CHE ORR, PEMFC &<br/>400-cell stack"]
    end

    subgraph EVIDENCE["3 · Establish evidence & fail-closed claim gates"]
        direction LR
        NOVELTY["Prior-art and<br/>DOI checks"]
        EXPERIMENT["Experimental calibration<br/>and blinded holdouts"]
        REPORT["Six-point readiness report<br/>with claim gates"]
        NOVELTY --> REPORT
        EXPERIMENT --> REPORT
    end

    ARCHIVE --> REACTOR --> REPORT
    ARCHIVE --> ATOMISTIC --> REPORT
    ARCHIVE --> POWER --> REPORT
    ARCHIVE --> NOVELTY
    REPORT -. "finished catalyst outcomes guide the next round" .-> SEARCH

    classDef explore fill:#e8f1ff,stroke:#2563eb,color:#172554
    classDef validate fill:#e8f8ee,stroke:#15803d,color:#052e16
    classDef evidence fill:#fff7dc,stroke:#b45309,color:#451a03
    class SPACE,SEARCH,SCREEN,ARCHIVE explore
    class REACTOR,ATOMISTIC,POWER validate
    class NOVELTY,EXPERIMENT,REPORT evidence
```

The 25.3-billion-candidate traversal is divide-and-conquer rather than a flat enumeration:

```mermaid
flowchart TB
    ROOT["Index the complete 25,297,032,187-candidate space"]
    PARTITION["Partition by 14 material classes<br/>and chemical region"]
    PROBE["Probe every region with<br/>rayon parallel low-discrepancy schedules"]
    PRIORITY{"Do surrogate/MLIP models predict<br/>better catalyst performance?"}
    REFINE["Subdivide and evaluate sooner"]
    DEFER["Lower priority<br/>but retain coverage"]
    FLOOR["Apply the fixed regional budget"]
    LEAF["Run resumable sharded scans"]
    RESULTS["Update regional champions<br/>and the Pareto archive"]
    CERTIFICATE["Issue a coverage certificate<br/>and atomic JSON state"]

    ROOT --> PARTITION --> PROBE --> PRIORITY
    PRIORITY -- "Yes" --> REFINE --> LEAF
    PRIORITY -- "Not yet" --> DEFER --> FLOOR --> LEAF
    LEAF --> RESULTS
    LEAF --> CERTIFICATE
    RESULTS -. "primary-metric catalyst feedback" .-> PROBE

    classDef structure fill:#eef2ff,stroke:#4338ca,color:#1e1b4b
    classDef decision fill:#fff1f2,stroke:#be123c,color:#4c0519
    classDef execution fill:#ecfdf5,stroke:#047857,color:#022c22
    classDef proof fill:#fffbeb,stroke:#b45309,color:#451a03
    class ROOT,PARTITION,PROBE structure
    class PRIORITY,REFINE,DEFER,FLOOR decision
    class LEAF execution
    class RESULTS,CERTIFICATE proof
```

---

## Native Rust Architecture

`hydrogen-rs` is a **zero-Python / zero-PyO3** native workspace compiled with `rustc` (`--release`):

| Layer | Native Implementation (`hydrogen-rs`) | Crate / Feature |
| :--- | :--- | :--- |
| **Binaries & Core** | Compiled native binaries (`hydrogen`, `hydrogen_tools`, `hydrogen_mlip_tools`, `run_pod_ci`, `export_esen_pod`, `bench_parity`) — **100% pure Rust (zero `.py` files)** | `hydrogen` (default) |
| **Search & Screening** | `rayon` lock-free parallel branch-and-bound & sharded sweeps over the `25.3B` O(1) `indexed_space` | `rayon` |
| **Crystallography** | Pure-Rust lattice, `fcc(111)`, `HEA`, and `SAC` slab/adsorbate builders (`structure_builders.rs`) | Pure Rust |
| **MLIP (eSen / OC25)** | Native ONNX Runtime (`ort`) inference over bundled `models/esen_sm.onnx` (`esen-md-direct-all-oc25`, energies + single-pass forces), relaxation & NEB | `--features mlip-ort` |
| **Reactors (Cantera)** | Direct Rust ↔ Cantera 3.2 C++ FFI via `cxx` + YAML mechanism serializer | `--features cantera-ffi` |
| **Quantum / VQE** | Direct Rust ↔ CUDA-Q / `cuStateVec` C++/CUDA FFI via `cxx` + Pauli Hamiltonian JSON generator | `--features cudaq-ffi` |
| **QE / MOOSE / OpenFOAM** | Native `std::process::Command` orchestration with fail-closed JSON & conservation contracts | Pure Rust |
| **Verification & Docs** | `cargo test --all-targets` (`60` default / `62` w/ `mlip-ort` tests across `19` suites) + strict `cargo doc` (`0` warnings) | `cargo` |
| **Performance** | **`15.0x`–`359.4x` faster** on pure-compute pipeline kernels ([benchmarks](docs/PERFORMANCE_COMPARISON.md)) | `--release` |

---

## Current Reactor-Mode Readiness

The repository distinguishes executable software from scientifically validated prediction:

| Mode | Software Status | Inputs Needed to Complete a Condition | Claim Boundary |
| :--- | :--- | :--- | :--- |
| `thermocatalytic_pfr` | Operational now | Candidate screening record; Cantera YAML mechanism | Qualified diagnostic screening, not experimentally validated prediction |
| `thermocatalytic_pbr` | Operational now | Candidate screening record; Cantera YAML; pellet diffusion & Ergun parameters | Qualified diagnostic screening with Thiele effectiveness and coupled Ergun $\Delta P$ |
| `thermocatalytic` | Operational dispatcher | PFR, PBR, and fluidized-bed conditions | PFR/PBR complete independently; fluidized OpenFOAM artifacts required for full CFD closure |
| `thermocatalytic_fluidized` | Solver integration complete | OpenFOAM case (`prepare_openfoam_fluidized_case`), hydrodynamics, calibration & holdout | Non-excluding until a valid artifact is present |
| `mmbcr` | Solver integration complete | Molten-metal case, OpenFOAM hydrodynamics, candidate interface kinetics, holdout | Non-excluding until a valid artifact is present |
| `ntec` | Solver integration complete | Coupled MOOSE/Cantera case (`prepare_moose_ntec_case`) and paired NTEC/control calibration | No speculative NTEC assistance or conversion |
| `electrochemical` | Solver integration complete | MOOSE/Cantera case, charge-transfer mechanism, aqueous/molten properties, holdout | No fabricated electrochemical performance |

### Turquoise Hydrogen Pathway Modes

- **`thermocatalytic`:** Evaluates PFR, PBR, and fluidized-bed operation over **500°C (773.15 K) to 1300 K** (`[773.15, 900.0, 923.15, 973.15, 1100.0, 1300.0] K`). Individual modes: `thermocatalytic_pfr`, `thermocatalytic_pbr`, `thermocatalytic_fluidized`, `mmbcr`.
- **`ntec` (Nanotribo-Mechano-Electrochemical):** Models mechanical shear-layer triboelectric activation (`electrochemistry/ntec_mechanics.rs`). NTEC assistance is strictly bounded and requires measured operating inputs.
- **`electrochemical`:** Single mode accepting `aqueous` or `molten` electrolyte phase with Butler–Volmer / Marcus kinetics (`electrochemistry/native_models.rs`).

---

## Design Space

**25,297,032,187** (`25.3B`) O(1)-addressable encoded configurations across **14 material classes** (`search/indexed_space.rs`, `search/design_space.rs`):

| Class | Description |
| :--- | :--- |
| **SolidCatalyst** | Active metals $\times$ supports $\times$ facets $\times$ strain $\times$ dopants $\times$ substitutions $\times$ vacancies |
| **HEA** | 4–6 component high-entropy alloys from 35 elements |
| **MetalHydride** | Hydride families, secondary metals, additives, and operating temperatures |
| **Perovskite** | $\mathrm{ABO}_3$ compositions with dopant fractions and defect types |
| **DAC** | Dual-atom metal pairs, coordination environments, and substrates |
| **MoltenMetal** | Low-melting hosts, promoters, concentrations, and temperatures |
| **MOF** | Metal nodes, organic linkers, cavities, and pore sizes |
| **COF** | Metals, covalent linkages, cavities, and pore sizes |
| **SAC** | Single atoms, coordinations, substrates, and axial ligands |
| **MAXPhase** | $\mathrm{M}_{n+1}\mathrm{AX}_n$ compositions, dopants, and facets |
| **Spinel** | $\mathrm{AB}_2\mathrm{O}_4$ choices, dopants, morphology, and carbon supports |
| **MetalFreeCarbon** | N configurations, defects, substrates, and co-dopants |
| **MXene** | Carbides/nitrides, surface terminations, and single-atom sites |
| **SAA** | Single-atom alloys: dilute trace metals in host facets and loadings |

---

## Simulation Software Stack

### Native C++ / CUDA / External Engines

| Software | Integration | Role | Phase |
| :--- | :--- | :--- | :--- |
| **ONNX Runtime (`ort`)** | `--features mlip-ort` (`screening/esen_ort.rs`) | Exported eSen / FAIRChem MLIP energy & forces, geometry relaxation (`relaxation.rs`), and MLIP-NEB (`mlip_neb.rs`) | 1, 5 |
| **Cantera 3.2** | `--features cantera-ffi` (`reactors/cantera_ffi.rs` ↔ `cantera_bridge.cpp`) | Surface + gas + `carbon_bulk` ODE integration for PFR, PBR, Fluidized, and MMBCR | 2 |
| **Quantum ESPRESSO 7.x** | `std::process::Command` (`validation/qe_workflows.rs`) | Plane-wave DFT (`pw.x`) SCF/relaxation and climbing-image NEB (`neb.x`) with PSLibrary `.UPF`s | 3 |
| **CUDA-Q + cuQuantum** | `--features cudaq-ffi` (`validation/cudaq_ffi.rs` ↔ `cudaq_bridge.cpp`) | Candidate-specific Jordan–Wigner Pauli Hamiltonian VQE on NVIDIA `cuStateVec` | 4 |
| **OpenFOAM (`multiphaseEulerFoam`)** | `std::process::Command` (`simulation/external_runner.rs`) | Multiphase fluidized/MMBCR hydrodynamics with 3-mesh convergence & balance checks | 2 |
| **MOOSE (`moose-opt`)** | `std::process::Command` (`simulation/moose_backend.rs`) | NTEC shear-layer & electrochemical continuum multiphysics | 2 |

### Core Pure-Rust Modules

| Module | Physics & Responsibility |
| :--- | :--- |
| `search/indexed_space.rs`, `search/discovery.rs` | O(1) candidate addressing, `rayon` branch-and-bound, Pareto archive |
| `screening/structure_builders.rs` | Pure-Rust `fcc(111)`, `HEA`, and `SAC` crystallography (replaces ASE) |
| `reactors/mechanism_yaml.rs` | Cantera 3.0+ YAML serializer (`ideal-gas` + `carbon_bulk` + `ideal-surface` + $\mathrm{C}_2$ & carbon-outfeed kinetics) |
| `fuel_cell/pemfc.rs`, `fuel_cell/stack.rs` | 1D PEMFC polarization (Tafel + Ohmic + mass transport + $\mathrm{CO}/\mathrm{C}_2\mathrm{H}_4$ poisoning) and 400-cell stack LCOE |
| `economics/tea.rs`, `economics/lcoe.rs` | Base / optimistic / conservative LCOH & LCOE techno-economic analysis |
| `evidence/experimental_dataset.rs` | DOI provenance & anti-synthetic contamination audit |

---

## Pipeline Modules

| Area | Modules | Responsibility |
| :--- | :--- | :--- |
| `data_models/`, `utils.rs` | Typed Serde handoffs, scientific records, constants | Compile-time enforced cross-stage data flow |
| `search/` | `indexed_space`, `design_space`, `discovery`, `scope`, `sharded` | Deterministic coverage and `rayon` multi-fidelity acquisition |
| `screening/` | `esen_ort`, `relaxation`, `mlip_neb`, `surface_screener`, `fc_cathode_screener`, `ood` | Structure generation, ONNX MLIP inference, and ranking |
| `validation/` | `qe_workflows`, `neb_path`, `cudaq_ffi`, `candidate_hamiltonian`, `viability` | QE `pw.x`/`neb.x`, CUDA-Q VQE, and fail-closed checks |
| `reactors/`, `simulation/`, `transport/` | `models`, `cantera_ffi`, `mechanism_yaml`, `external_runner`, `case_preparation`, `result_contract` | Methane-conversion simulation and continuum solver handoffs |
| `electrochemistry/`, `fuel_cell/` | `native_models`, `ntec_mechanics`, `pemfc`, `stack`, `poisoning` | NTEC, electrochemical, and PEMFC stack modeling |
| `campaigns/`, `economics/`, `evidence/` | `tea`, `lcoe`, `campaign_status`, `multipathway_scorecard`, `experimental_dataset` | Campaign readiness, TEA, and prior-art/DOI gates |
| `stages/` | `orchestration`, `discovery`, `reactor_batch`, `dft`, `vqe`, `fuel_cell` | End-to-end 6-phase campaign coordinator |

---

## Physical Models

### Methane Pyrolysis Descriptors

| Descriptor | Definition | Target |
| :--- | :--- | :--- |
| **$\mathrm{E}_{\mathrm{act}}$** | Class-specific BEP correlation `intercept + slope * dE_split`; provisional until NEB validation | `< 0.8 eV` |
| **$\Delta E_{\mathrm{H}}$** | `E(slab+H) - E(slab) - 0.5 * E(H2)` | `-0.3` to `-0.5 eV` |
| **$\Delta E_{\mathrm{C}}$** | `E(slab+C) - E(slab) - E(C)` | `> -4.0 eV` (resist coking) |
| **Coking index** | `dE_C - 2 * dE_H` | Slab binding descriptor |

### Reactor Kinetics & Hydrodynamics

- **Surface & Bulk Carbon:** Cantera `ReactorSurface` (`PT(S)`, `CH3(S)`, `H(S)`, `C(S)`) coupled with `gas` (`CH4`, `H2`, `C2H4`, `AR`) and `carbon_bulk` (`C(B)`), using sticking-coefficient $\mathrm{CH}_4$ activation, $\mathrm{C}_2$ coupling, and `C(S) => C(B) + PT(S)` outfeed.
- **Reactor Types:** Isothermal `PFR`, `PBR` (coupled Ergun $\Delta P$ + Thiele/Wakao–Funazkri effectiveness), `Fluidized` (Kunii–Levenspiel bubble bypass), `MMBCR` (molten-metal bubble column), `NTEC`, and `Electrochemical`.

### Fuel Cell Models

- **ORR Overpotential:** 4-electron Computational Hydrogen Electrode (CHE) overpotential across `O2 -> OOH* -> O* -> OH* -> H2O`.
- **Cell Voltage:** $V = E_{\mathrm{Nernst}} - \eta_{\mathrm{act}} - \eta_{\mathrm{ohm}} - \eta_{\mathrm{mass}}$ with $\mathrm{CO}/\mathrm{C}_2\mathrm{H}_4$ anode poisoning retention.
- **Stack Power:** $P_{\mathrm{net}} = n_{\mathrm{cells}} V j A_{\mathrm{cell}} - P_{\mathrm{BOP}}$ (400-cell default stack).

---

## Building & Optional Backends

```bash
# Default pure-Rust build (zero external C++/CUDA dependencies required)
cargo build --release

# Enable ONNX Runtime MLIP inference + geometry relaxation + NEB
cargo build --release --features mlip-ort

# Enable Cantera 3.2 C++ FFI (requires libcantera-devel; set CANTERA_INCLUDE_DIR / CANTERA_LIB_DIR if non-standard)
cargo build --release --features cantera-ffi

# Enable CUDA-Q + cuQuantum VQE (requires nvq++ and libcudaq / libcustatevec)
CUDAQ_CXX=nvq++ cargo build --release --features cudaq-ffi

# Run full RunPod GPU CI (Cantera + CUDA-Q/cuQuantum + eSen ONNX + QE pw.x)
cargo run --release --bin run_pod_ci -- --include-cantera --include-cudaq --include-mlip
```

---

## Usage

### Tests & Documentation

```bash
# Run all default unit, golden-parity, literature, physics, and contract tests
cargo test --all-targets

# Run with live ONNX Runtime MLIP energy + force parity & thermochemistry tests against models/esen_sm.onnx
cargo test --all-targets --features mlip-ort

# Build API docs strictly (0 warnings)
RUSTDOCFLAGS="-W missing_docs -D warnings" cargo doc --no-deps --open
```

### Pipeline CLI (`hydrogen`)

```bash
# Evaluate a single candidate index across the 25.3B space
cargo run --release --bin hydrogen -- --index 181440 --mode thermocatalytic --feedstock CH4

# Run the full 6-phase production campaign (writes results/)
cargo run --release --bin hydrogen -- \
  --campaign production \
  --results-dir ./results \
  --samples-per-class 64 \
  --top-k 10
```

Environment variables for live external solvers:
- `HYDROGEN_ESEN_ONNX`: Optional override path to an exported eSen / FAIRChem `.onnx` checkpoint (`mlip-ort`). When unset, Phase 1 automatically discovers the bundled [`models/esen_sm.onnx`](models/esen_sm.onnx) (`esen-md-direct-all-oc25`, tracked via Git LFS).
- `QE_PW_EXECUTABLE` & `QE_PSEUDO_DIR`: Path to Quantum ESPRESSO `pw.x` and `.UPF` pseudopotential directory (optional `QE_CALCULATION`, `QE_ECUTWFC`, `QE_KPOINTS`, `QE_NSPIN`, `QE_CONV_THR`).

### RunPod GPU CI, Model Export & Benchmarking (`run_pod_ci`, `export_esen_pod`, `bench_parity`)

```bash
# Local Rust performance microbenchmark
cargo run --release --example bench_parity

# RunPod dry-run check
cargo run --bin run_pod_ci -- --dry-run

# Full RunPod GPU CI (installs Cantera 3.2, QE 7.x + UPFs, OpenFOAM, ORT MLIP; auto-terminates pod)
cargo run --release --bin run_pod_ci -- --include-cantera --include-mlip

# Re-export Meta FAIRChem esen-md-direct-all-oc25 to models/esen_sm.onnx on an ephemeral RunPod GPU
HF_TOKEN=... cargo run --release --bin export_esen_pod

# Apples-to-apples Rust vs Python benchmark on the same RunPod host
cargo run --release --bin run_pod_ci -- --bench-vs-python ../hydrogen
```

---

## Project Structure

```text
hydrogen-rust/
├── Cargo.toml                         # Pure-Rust crate + optional FFI/ORT features
├── .gitattributes                     # Git LFS tracking for *.onnx checkpoints
├── build.rs                           # cxx_build bridges for cantera-ffi and cudaq-ffi
├── README.md                          # This file
├── .github/workflows/ci.yml           # GitHub Actions CI
├── docs/                              # Architecture, physics, benchmarks, ADRs, and evidence protocols
├── models/
│   └── esen_sm.onnx                   # Bundled eSen-MD-Direct (OC25) ONNX (207 MB, Git LFS)
├── examples/
│   └── bench_parity.rs                # Release-mode Rust performance benchmark suite
├── scripts/
│   ├── export_esen_pod.rs             # Pure-Rust RunPod launcher to export FAIRChem eSen -> ONNX
│   └── run_pod_ci.rs                  # Zero-Python RunPod GPU CI & benchmark orchestrator
├── fixtures/                          # Golden parity fixtures & design-space tables
├── pipeline/                          # Core Rust crate (consolidated domain modules)
│   ├── lib.rs                         # Library root
│   ├── orchestrator.rs                # Binary CLI entrypoint (`hydrogen`)
│   ├── utils.rs                       # Constants, Arrhenius/TST/BEP/CHE ORR helpers
│   ├── data_models/                   # Typed Serde cross-stage schemas
│   ├── search/                        # 25.3B O(1) indexed space, scope, sharded & diversified branch search
│   ├── screening/                     # Structure builders, ONNX MLIP, FIRE NEB, `surface_screening.rs`, `selection_and_optimization.rs`
│   ├── validation/                    # QE pw.x/neb.x, CUDA-Q VQE FFI, `reference_benchmarks.rs`, `workflow_validators.rs`
│   ├── reactors/                      # Cantera 3.2 C++ FFI, YAML mechanisms, PFR/PBR/Fluidized/MMBCR, `sweeps/runner.rs`
│   ├── simulation/                    # OpenFOAM/MOOSE case decks, `external_runner.rs`, numerics contracts
│   ├── transport/                     # Transport closures & surrogates
│   ├── electrochemistry/              # NTEC mechanics, Butler–Volmer, native models
│   ├── fuel_cell/                     # PEMFC polarization, poisoning, 400-cell stack
│   ├── campaigns/ & economics/        # `campaign_runner.rs`, element- & reactor-aware LCOH/LCOE TEA
│   ├── stages/                        # 6-phase orchestrator & `stage_helpers.rs`
│   └── evidence/                      # Readiness, scorecard, `campaign_audit.rs`, `benchmarks_and_crosschecks.rs`
└── tests/                             # 19 integration suites + 24 unit tests (`mlip-ort`)
```

---

## Hardware Requirements

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | 4+ cores | 16–32+ cores (`rayon` parallel search + QE `pw.x`) |
| **RAM** | 8 GB | 32–64+ GB (for full DFT/OpenFOAM campaigns) |
| **GPU** | Optional (pure-Rust CPU runs in `<50 ms`) | 1× NVIDIA GPU (16+ GB VRAM) for ONNX CUDA EP & CUDA-Q `cuStateVec` |
| **Storage** | 2 GB | 50+ GB (when archiving full QE/OpenFOAM runs) |

---

## How It Works — Phase by Phase

1. **Phase 1 — Discovery (`stages/discovery.rs`, `screening/esen_ort.rs`):** `rayon`-parallel sharded traversal across all 14 classes (`25.3B` indexed space), ADR 0001 scope filtering, Pareto ranking, and optional live ONNX Runtime MLIP evaluation (auto-discovering `models/esen_sm.onnx` or `HYDROGEN_ESEN_ONNX`).
2. **Phase 2 — Reactor Batch (`stages/reactor_batch.rs`, `reactors/cantera_ffi.rs`):** Evaluates `PFR`, `PBR`, `Fluidized`, and `MMBCR` pathways using live Cantera 3.2 C++ FFI (`cantera-ffi`) with `ideal-gas` + `carbon_bulk` + `ideal-surface` mechanisms.
3. **Phase 3 — DFT Validation (`stages/dft.rs`, `validation/qe_workflows.rs`):** Generates Quantum ESPRESSO `pw.x` / `neb.x` inputs, resolves `.UPF` pseudopotentials (`QE_PSEUDO_DIR`), runs `pw.x`, and parses convergence & energies.
4. **Phase 4 — Quantum VQE (`stages/vqe.rs`, `validation/cudaq_ffi.rs`):** Builds candidate-specific Jordan–Wigner Pauli Hamiltonian JSON (`render_candidate_pauli_terms_json`) and invokes CUDA-Q + `cuStateVec` when compiled with `--features cudaq-ffi`.
5. **Phase 5 — PEMFC & 400-Cell Stack (`stages/fuel_cell.rs`, `fuel_cell/stack.rs`):** Couples reactor $\mathrm{H}_2$ yield and post-PSA $\mathrm{CO}/\mathrm{C}_2\mathrm{H}_4$ purity into 1D PEMFC polarization and 400-cell stack LCOE.
6. **Phase 6 — Readiness & Reporting (`evidence/campaign_status.rs`, `evidence/multipathway_scorecard.rs`):** Evaluates six-point claim gates and writes atomic JSON & Markdown outputs under `results/`.

---

## Outputs & Results

| File | Contents |
| :--- | :--- |
| `results/pipeline_state.json` | Machine-readable 6-phase pipeline state, timings, and solver telemetry |
| `results/screening/top_candidates.json` | Diverse Pareto champions across material classes |
| `results/mechanisms/champion_surface.yaml` | Generated Cantera 3.0+ gas/bulk/surface mechanism |
| `results/dft/<candidate>/pw.{in,out}` | Quantum ESPRESSO DFT inputs and outputs |
| `results/fuel_cell/stack_400cell.json` | 400-cell PEMFC stack net power, efficiency, and LCOE |
| `results/evidence/multipathway_champion_scorecard.json` | Unified 4-pathway coupled reactor + PEMFC + TEA scorecard |
| `results/evidence/campaign_readiness.json` | Six-point readiness status and prior-art audit |
| `results/reports/campaign_report.md` | Human-readable campaign summary |

---

## Citation

```bibtex
@software{turquoise_h2_pipeline_rs,
  title  = {Turquoise Hydrogen: Autonomous Multi-Scale Catalyst Discovery Pipeline (Rust Port)},
  year   = {2026},
  url    = {https://github.com/YungRaj/hydrogen-rs},
  note   = {25.3B design space, 14 material classes, pure-Rust 6-phase pipeline}
}
```

## License

MIT — see [LICENSE](LICENSE).
