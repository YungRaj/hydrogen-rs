//! Reactor sweep runner across temperatures and catalyst barriers.

use crate::data_models::core::ReactorTypeName;
use crate::reactors::models::ReactorDispatchResult;
use crate::reactors::reactor_core::sweep_reactor_grid;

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
