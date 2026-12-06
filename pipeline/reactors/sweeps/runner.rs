//! Reactor sweep runner across temperatures and catalyst barriers.

use crate::data_models::core::ReactorTypeName;
use crate::reactors::models::{dispatch_screening_reactor, ReactorDispatchResult};
use crate::reactors::reactor_core::sweep_reactor_grid;

/// Default activation-energy grid `[eV]` for catalyst screening sweeps.
pub const DEFAULT_E_ACT_GRID_EV: &[f64] = &[0.55, 0.70, 0.85, 1.00, 1.15, 1.30];

/// Sweep a reactor over all activation barriers in `barriers_ev` and mode temperatures.
pub fn run_parameter_sweep(
    mode: &str,
    reactor_type: ReactorTypeName,
    barriers_ev: &[f64],
    pressure_pa: f64,
) -> Vec<ReactorDispatchResult> {
    barriers_ev
        .iter()
        .flat_map(|&e| sweep_reactor_grid(mode, reactor_type, e, pressure_pa))
        .collect()
}

/// Evaluate a screening reactor across a sequence of stage temperatures `[K]`.
pub fn run_staged_profile(
    reactor_type: ReactorTypeName,
    e_act_ev: f64,
    temperatures_k: &[f64],
    pressure_pa: f64,
) -> Vec<ReactorDispatchResult> {
    temperatures_k
        .iter()
        .map(|&t| dispatch_screening_reactor(reactor_type, e_act_ev, t, pressure_pa))
        .collect()
}
