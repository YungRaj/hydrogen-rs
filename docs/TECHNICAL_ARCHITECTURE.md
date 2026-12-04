# Technical Architecture and Scientific Workflow (`hydrogen-rs`)

The companion [architecture and workflow visual atlas](ARCHITECTURE_DIAGRAMS.md) provides rendered Mermaid diagrams for the Rust stage graph, `rayon` search traversal, `cxx`/ONNX/subprocess solver ownership, and multi-fidelity feedback.

> The software is a search, screening, prioritization, simulation, and evidence management system. Enumeration, surrogate ranking, machine-learned atomistic energies, template microkinetics, toy VQE, and unconverged calculations are **never** treated as proof of a state-of-the-art catalyst. A final claim requires converged candidate-specific calculations, prior-art comparison, and measured reactor or MEA evidence.

---

## 1. Mission and Scope

The project searches a `25,297,023,331`-configuration heterogeneous catalyst design space across **14 material classes** for two coupled applications:

1. **Methane pyrolysis for turquoise hydrogen** across `thermocatalytic` (`PFR`, `PBR`, `Fluidized`), `mmbcr`, `ntec`, and `electrochemical` modes.
2. **ORR cathodes and PEM fuel-cell (PEMFC) systems** that convert the purified hydrogen into electrical power.

---

## 2. Pure-Rust Crate Layout (`pipeline/`)

All `163` Rust modules under `pipeline/` mirror the original package hierarchy with **0 Python and 0 PyO3**:

| Subsystem | Key Modules | Responsibility |
| :--- | :--- | :--- |
| **`data_models/`** | `core.rs`, `campaigns.rs`, `stages.rs`, `reference_validation.rs` | Typed Serde schemas matching the JSON contracts (`PipelineStateDocument`, `SixPointReadinessStatus`, `ReferenceObservation`) |
| **`search/`** | `indexed_space.rs`, `discovery.rs`, `scope.rs`, `surrogate.rs`, `sharded.rs` | O(1) bijective indexing across 14 classes (`25.3B` candidates), `rayon` sharded search, ADR 0001 phase-stability rules |
| **`screening/`** | `esen_ort.rs`, `structure_builders.rs`, `surface_screener.rs`, `fc_cathode_screener.rs`, `ood.rs` | Pure-Rust crystallography (`fcc(111)`, `HEA`, `SAC`), ONNX Runtime MLIP evaluation (`ort`), OOD confidence |
| **`reactors/`** | `cantera_ffi.rs`, `cantera_bridge.{hpp,cpp}`, `mechanism_yaml.rs`, `models.rs`, `equilibrium.rs`, `pbr.rs`, `modes.rs` | `cxx` C++ FFI to Cantera 3.2, NASA7 + `ideal-surface` YAML serializer, Ergun/effectiveness, T/P equilibrium |
| **`electrochemistry/`** | `kinetics.rs`, `native_models.rs`, `ntec_mechanics.rs`, `cantera_coupling.rs` | Butler–Volmer / Marcus kinetics, NTEC Couette-Robin carbon detachment, turquoise reversible voltage |
| **`fuel_cell/`** | `pemfc.rs`, `stack.rs`, `catalyst_layer.rs`, `poisoning.rs` | Single-cell & 400-cell PEMFC polarization, $\mathrm{CO}/\mathrm{C}_2\mathrm{H}_4$ anode poisoning, PSA-coupled LCOE |
| **`economics/`** | `tea.rs`, `lcoe.rs` | Base / optimistic / conservative LCOH & LCOE with compression and selectivity scaling |
| **`validation/`** | `qe_workflows.rs`, `cudaq_ffi.rs`, `cudaq_bridge.{hpp,cpp}`, `neb_path.rs`, `viability.rs` | Quantum ESPRESSO `pw.x` input/output + `.UPF` resolution, CUDA-Q VQE FFI, NEB linear interpolation |
| **`simulation/`** | `external_runner.rs`, `moose_backend.rs`, `result_contract.rs`, `executables.rs` | Subprocess execution for `moose-opt`, `multiphaseEulerFoam`, `pw.x` with mesh-independence & mass/carbon/charge conservation gates |
| **`stages/`** | `orchestration.rs`, `discovery.rs`, `reactor_batch.rs`, `dft.rs`, `vqe.rs`, `fuel_cell.rs` | 6-phase campaign coordinator (`run_full_campaign`, `run_candidate_pipeline`) |
| **`evidence/`** | `campaign_status.rs`, `experimental_dataset.rs`, `multipathway_scorecard.rs`, `readiness.rs`, `pyrolysis_benchmark.rs` | Six-point readiness gates, DOI & anti-synthetic dataset audit, multipathway champion scorecard |

---

## 3. Native FFI & External Solver Boundaries

### 3.1 Cantera 3.2 C++ FFI (`--features cantera-ffi`)
- [`cantera_ffi.rs`](../pipeline/reactors/cantera_ffi.rs) binds [`cantera_bridge.cpp`](../pipeline/reactors/cantera_bridge.cpp) via `cxx_build::bridge` in [`build.rs`](../build.rs).
- Uses Cantera 3.2's `std::shared_ptr<Cantera::IdealGasConstPressureReactor>`, `Cantera::ReactorSurface`, and `Cantera::ReactorNet` to integrate staged plug-flow, packed-bed, fluidized-bed, and MMBCR mechanisms serialized by [`mechanism_yaml.rs`](../pipeline/reactors/mechanism_yaml.rs).

### 3.2 ONNX Runtime MLIP Inference (`--features mlip-ort`)
- [`esen_ort.rs`](../pipeline/screening/esen_ort.rs) loads exported eSen / FAIRChem `.onnx` checkpoints via `ort::session::Session::builder(&env)`, constructs `atomic_numbers` (`i64`), `positions` (`f32`), and `cell` (`f32`) tensors, and extracts total energy [eV] and atomic forces [eV/Å].

### 3.3 Quantum ESPRESSO DFT & NEB (`validation/qe_workflows.rs`)
- Generates `&CONTROL`, `&SYSTEM`, `&ELECTRONS`, `&IONS`, `ATOMIC_SPECIES`, `CELL_PARAMETERS`, `ATOMIC_POSITIONS`, and `K_POINTS` for `pw.x`.
- Resolves `.UPF` pseudopotentials dynamically from `QE_PSEUDO_DIR` / `ESPRESSO_PSEUDO` (defaulting to PSLibrary PAW PBE filenames) and parses SCF convergence, total energy [Ry / eV], and Fermi energy [eV].

### 3.4 CUDA-Q VQE (`--features cudaq-ffi`)
- [`cudaq_ffi.rs`](../pipeline/validation/cudaq_ffi.rs) binds [`cudaq_bridge.cpp`](../pipeline/validation/cudaq_bridge.cpp) via `cxx` (compiled with `nvq++` when `CXX=nvq++`) to execute variational quantum eigensolver checks on NVIDIA `cuStateVec` (`nvidia` target).

### 3.5 Fail-Closed Multiphysics Contracts (`simulation/result_contract.rs`)
- `verify_numerics` requires `>= 3` monotonically refined meshes within `mesh_tolerance_relative` and conservation residuals `<= 1e-5` across all required balances (`mass`, `carbon`, `hydrogen`, `energy`, `charge`).
- `run_external_solver` fails closed (`RunnerError::MissingOutput`) unless `hydrogen_outputs.json` and `hydrogen_convergence.json` are produced and pass both `verify_numerics` and `verify_physical_outputs`.

---

## 4. Verification & Test Suite

Run `cargo test --all-targets` (`58` tests across `19` suites: `16` unit + `42` integration) or `cargo test --all-targets --features mlip-ort`:
- **Golden Parity (`tests/golden_*.rs`):** Workspace parity, indexed space across all 14 classes, reactor sweeps, PEMFC stack electrochemistry, and 6-phase orchestrator outputs.
- **Literature & Physics (`tests/test_literature_alignment.rs`, `tests/test_physics_fixes.rs`):** Tabulated $\mathrm{CH}_4$ equilibrium, Le Chatelier pressure/dilution, Ergun/pellet effectiveness, CHE ORR overpotential volcano, NTEC/electrochemical bounds, 12 PEMFC cathode classes + CO poisoning, and TEA scaling.
- **Contracts (`tests/test_*_contracts.rs`):** Experimental DOI & anti-synthetic validation, quantum reference bounds, reactor reference integration, MOOSE/QE/external-runner fail-closed checks, and VQE/TEA sensitivity.
