//! Reactor batch evaluation stage across multiple catalysts and temperatures.

use crate::data_models::core::ReactorTypeName;
use crate::data_models::stages::ReactorBatchState;
use crate::reactors::models::ReactorDispatchResult;
use crate::reactors::reactor_core::sweep_reactor_grid;

/// Sweep reactor operating grids across `barriers_ev` (`[eV]`) and aggregate batch statistics.
pub fn run_reactor_batch_stage(
    mode: &str,
    reactor_type: ReactorTypeName,
    barriers_ev: &[f64],
    pressure_pa: f64,
) -> (ReactorBatchState, Vec<ReactorDispatchResult>) {
    let mut results = Vec::new();
    for &e in barriers_ev {
        results.extend(sweep_reactor_grid(mode, reactor_type, e, pressure_pa));
    }
    let best_x = results
        .iter()
        .map(|r| r.ch4_conversion)
        .fold(0.0_f64, f64::max);
    let state = ReactorBatchState {
        n_simulations: results.len(),
        catalysts_attempted: barriers_ev.len(),
        catalysts_simulated: barriers_ev.len(),
        complete_sweeps: barriers_ev.len(),
        partial_sweeps: 0,
        failed_sweeps: 0,
        equilibrium_check: None,
        best_conversion: Some(best_x),
        best_h2_cost_usd_kg: None,
        skipped: false,
        reason: None,
    };
    (state, results)
}
