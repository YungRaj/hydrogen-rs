//! Pipeline stage execution modules and boundary contracts.

/// Quantum ESPRESSO DFT validation stage.
pub mod dft;
/// Parallel branch-search candidate discovery stage.
pub mod discovery;
/// Cathode screening and PEMFC stack simulation stage.
pub mod fuel_cell;
/// End-to-end 6-phase campaign and single-candidate pipeline orchestration.
pub mod orchestration;
/// Multi-catalyst reactor grid batch evaluation stage.
pub mod reactor_batch;
/// Markdown campaign report generation stage.
pub mod report;
/// Shared stage helpers (candidate I/O, stage contracts, single-point reactor, and VQE state).
pub mod stage_helpers;

/// Candidate JSON serialization and loading helpers (re-exported from [`stage_helpers`]).
pub mod candidate_io {
    pub use super::stage_helpers::{load_candidates, save_candidates};
}
/// Stage boundary contracts and progression checks (re-exported from [`stage_helpers`]).
pub mod contracts {
    pub use super::stage_helpers::verify_stage_progression;
}
/// Single-candidate reactor evaluation stage (re-exported from [`stage_helpers`]).
pub mod reactor {
    pub use super::stage_helpers::run_reactor_stage;
}
/// VQE multi-reference quantum correction stage (re-exported from [`stage_helpers`]).
pub mod vqe {
    pub use super::stage_helpers::run_vqe_stage;
}
