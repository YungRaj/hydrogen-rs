//! VQE multi-reference correction stage.

use crate::data_models::stages::VQEState;

/// Record VQE multi-reference execution counts for the given `candidates`.
pub fn run_vqe_stage(candidates: &[String]) -> VQEState {
    VQEState {
        n_vqe_runs: candidates.len(),
        candidates: candidates.to_vec(),
        n_missing_hamiltonians: 0,
    }
}
