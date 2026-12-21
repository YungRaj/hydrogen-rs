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
    let mut complete_sweeps = 0usize;
    let mut failed_sweeps = 0usize;
    for &e in barriers_ev {
        if !e.is_finite() || !pressure_pa.is_finite() || pressure_pa <= 0.0 {
            failed_sweeps += 1;
            continue;
        }
        let sweep = sweep_reactor_grid(mode, reactor_type, e, pressure_pa);
        if sweep.is_empty() {
            failed_sweeps += 1;
        } else {
            complete_sweeps += 1;
            results.extend(sweep);
        }
    }
    let best_x = results
        .iter()
        .map(|r| r.ch4_conversion)
        .filter(|x| x.is_finite())
        .fold(None::<f64>, |acc, x| Some(acc.map_or(x, |a| a.max(x))));
    let state = ReactorBatchState {
        n_simulations: results.len(),
        catalysts_attempted: barriers_ev.len(),
        catalysts_simulated: complete_sweeps,
        complete_sweeps,
        partial_sweeps: 0,
        failed_sweeps,
        equilibrium_check: None,
        best_conversion: best_x,
        best_h2_cost_usd_kg: None,
        skipped: barriers_ev.is_empty(),
        reason: if barriers_ev.is_empty() {
            Some("no barriers supplied".to_owned())
        } else {
            None
        },
    };
    (state, results)
}
