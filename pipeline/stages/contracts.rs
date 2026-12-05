//! Stage boundary contracts & validation helpers.

use crate::data_models::stages::{DFTState, DiscoveryState, FuelCellState, ReactorBatchState};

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
