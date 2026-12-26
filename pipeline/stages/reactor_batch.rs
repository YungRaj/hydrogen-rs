//! Reactor batch evaluation stage across multiple catalysts and temperatures.

use crate::data_models::core::ReactorTypeName;
use crate::data_models::stages::ReactorBatchState;
use crate::reactors::models::ReactorDispatchResult;
use crate::reactors::reactor_core::sweep_reactor_grid_with_thermo;

/// Candidate surface-thermochemistry tuple passed into Phase 2 reactor sweeps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatalystThermoInput {
    /// C–H activation barrier `[eV]`.
    pub e_act_ev: f64,
    /// Hydrogen adsorption energy `ΔE_H` relative to `0.5 H2` `[eV]`.
    pub de_h_ev: f64,
    /// Carbon adsorption energy `ΔE_C` relative to graphene `[eV]`.
    pub de_c_ev: f64,
}

/// Sweep reactor operating grids across `barriers_ev` (`[eV]`) and aggregate batch statistics.
pub fn run_reactor_batch_stage(
    mode: &str,
    reactor_type: ReactorTypeName,
    barriers_ev: &[f64],
    pressure_pa: f64,
) -> (ReactorBatchState, Vec<ReactorDispatchResult>) {
    let inputs: Vec<CatalystThermoInput> = barriers_ev
        .iter()
        .map(|&e_act_ev| CatalystThermoInput {
            e_act_ev,
            de_h_ev: -0.25,
            de_c_ev: 0.50,
        })
        .collect();
    run_reactor_batch_stage_with_thermo(mode, reactor_type, &inputs, pressure_pa)
}

/// Sweep reactor operating grids across candidate-specific `(e_act_ev, de_h_ev, de_c_ev)` tuples.
pub fn run_reactor_batch_stage_with_thermo(
    mode: &str,
    reactor_type: ReactorTypeName,
    inputs: &[CatalystThermoInput],
    pressure_pa: f64,
) -> (ReactorBatchState, Vec<ReactorDispatchResult>) {
    let mut results = Vec::new();
    let mut complete_sweeps = 0usize;
    let mut failed_sweeps = 0usize;
    for inp in inputs {
        if !inp.e_act_ev.is_finite() || !pressure_pa.is_finite() || pressure_pa <= 0.0 {
            failed_sweeps += 1;
            continue;
        }
        let sweep = sweep_reactor_grid_with_thermo(
            mode,
            reactor_type,
            inp.e_act_ev,
            inp.de_h_ev,
            inp.de_c_ev,
            pressure_pa,
        );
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
        catalysts_attempted: inputs.len(),
        catalysts_simulated: complete_sweeps,
        complete_sweeps,
        partial_sweeps: 0,
        failed_sweeps,
        equilibrium_check: None,
        best_conversion: best_x,
        best_h2_cost_usd_kg: None,
        skipped: inputs.is_empty(),
        reason: if inputs.is_empty() {
            Some("no barriers supplied".to_owned())
        } else {
            None
        },
    };
    (state, results)
}
