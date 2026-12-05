//! Quantum-chemical, DFT/NEB, VQE, and benchmark validation workflows.

pub mod candidate_hamiltonian;
pub mod cudaq_ffi;
pub mod dft_fuel_cell;
pub mod dft_validator;
pub mod neb_path;
pub mod ni111_methane_reference;
pub mod orr_workflows;
pub mod production_workflow;
pub mod qe_reference_eos;
pub mod qe_workflows;
pub mod reference_benchmarks;
pub mod task_queue;
pub mod viability;
pub mod vqe_transition_state;
