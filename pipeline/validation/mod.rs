//! Quantum-chemical, DFT/NEB, VQE, and benchmark validation workflows.

/// Active-space Pauli Hamiltonian builder for VQE transition-state correction.
pub mod candidate_hamiltonian;
/// Rust <-> C++20 `nvq++` FFI bridge to NVIDIA CUDA-Q + cuQuantum.
pub mod cudaq_ffi;
/// Candidate DFT validator with magnetic seeds and QE `pw.x` execution.
pub mod dft_validator;
/// Linear nudged elastic band (NEB) path interpolation.
pub mod neb_path;
/// Periodic-boundary-safe ORR surface site centroid enumeration.
pub mod orr_workflows;
/// Quantum ESPRESSO `pw.x` input writer, runner, and stdout parser.
pub mod qe_workflows;
/// Reference DFT/experimental benchmarks, Ni(111) constants, and Birch-Murnaghan EOS.
pub mod reference_benchmarks;
/// Validation task queue prioritization.
pub mod task_queue;
/// Pyrolysis catalyst viability gates.
pub mod viability;
/// Production DFT/ORR/VQE validation gates and transition-state energy corrections.
pub mod workflow_validators;

/// DFT-calibrated PEMFC cathode validation helpers (re-exported from [`workflow_validators`]).
pub mod dft_fuel_cell {
    pub use super::workflow_validators::validate_dft_orr_cathode;
}
/// Ni(111) CH4 -> CH3* + H* reference activation barrier benchmark (re-exported from [`reference_benchmarks`]).
pub mod ni111_methane_reference {
    pub use super::reference_benchmarks::{
        ni111_reference_residual_ev, NI111_CH4_EXPERIMENTAL_BARRIER_EV,
        NI111_CH4_PBE_D3_BARRIER_EV,
    };
}
/// Production validation workflow gates (re-exported from [`workflow_validators`]).
pub mod production_workflow {
    pub use super::workflow_validators::run_production_validation_gate;
}
/// Quantum ESPRESSO reference Equation-of-State validation (re-exported from [`reference_benchmarks`]).
pub mod qe_reference_eos {
    pub use super::reference_benchmarks::birch_murnaghan_energy;
}
/// VQE multi-reference transition-state barrier correction (re-exported from [`workflow_validators`]).
pub mod vqe_transition_state {
    pub use super::workflow_validators::{is_variational_bound_valid, vqe_barrier_correction_ev};
}
