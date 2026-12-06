//! Shared stage helpers: candidate I/O, stage contracts, single-point reactor, and VQE stage state.

use crate::data_models::core::ReactorTypeName;
use crate::data_models::stages::{DFTState, DiscoveryState, FuelCellState, ReactorBatchState, VQEState};
use crate::io::json::write_atomic_json;
use crate::reactors::models::{dispatch_screening_reactor, ReactorDispatchResult};
use crate::search::exhaustive_search::ScoredCandidate;
use std::path::Path;

/// Atomically serialize and write scored `candidates` as JSON to `path`.
pub fn save_candidates(path: &Path, candidates: &[ScoredCandidate]) -> std::io::Result<()> {
    write_atomic_json(path, &candidates)
}

/// Load and deserialize scored candidates from the JSON file at `path`.
pub fn load_candidates(path: &Path) -> Result<Vec<ScoredCandidate>, Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(&raw)?)
}

/// Verify that discovery, reactor, DFT, and fuel-cell stage states satisfy progression invariants.
pub fn verify_stage_progression(
    disc: &DiscoveryState,
    reactor: &ReactorBatchState,
    dft: &DFTState,
    fc: &FuelCellState,
) -> bool {
    disc.total_evaluated > 0
        && !reactor.skipped
        && dft.n_validated >= dft.n_converged
        && fc.n_cathodes_screened >= fc.n_valid
}

/// Evaluate a single candidate reactor operating point via screening dispatch.
pub fn run_reactor_stage(
    reactor_type: ReactorTypeName,
    e_act_ev: f64,
    temperature_k: f64,
    pressure_pa: f64,
) -> ReactorDispatchResult {
    dispatch_screening_reactor(reactor_type, e_act_ev, temperature_k, pressure_pa)
}

/// Record VQE multi-reference execution counts for the given `candidates`.
pub fn run_vqe_stage(candidates: &[String]) -> VQEState {
    VQEState {
        n_vqe_runs: candidates.len(),
        candidates: candidates.to_vec(),
        n_missing_hamiltonians: 0,
    }
}
