//! Core reactor sweep orchestration and result assembly.

use crate::data_models::core::ReactorTypeName;
use crate::reactors::models::{
    dispatch_screening_reactor, dispatch_screening_reactor_with_thermo, ReactorDispatchResult,
};
use crate::reactors::modes::reactor_temperatures_for_mode;

/// Sweep `reactor_type` over the standard temperature grid for `mode` at fixed `e_act_ev` and `pressure_pa`.
pub fn sweep_reactor_grid(
    mode: &str,
    reactor_type: ReactorTypeName,
    e_act_ev: f64,
    pressure_pa: f64,
) -> Vec<ReactorDispatchResult> {
    let temps = reactor_temperatures_for_mode(Some(mode)).unwrap_or(&[973.15, 1073.15]);
    temps
        .iter()
        .map(|&t_k| dispatch_screening_reactor(reactor_type, e_act_ev, t_k, pressure_pa))
        .collect()
}

/// Sweep `reactor_type` over the standard temperature grid using candidate-specific `(e_act_ev, de_h_ev, de_c_ev)`.
pub fn sweep_reactor_grid_with_thermo(
    mode: &str,
    reactor_type: ReactorTypeName,
    e_act_ev: f64,
    de_h_ev: f64,
    de_c_ev: f64,
    pressure_pa: f64,
) -> Vec<ReactorDispatchResult> {
    let temps = reactor_temperatures_for_mode(Some(mode)).unwrap_or(&[973.15, 1073.15]);
    temps
        .iter()
        .map(|&t_k| {
            dispatch_screening_reactor_with_thermo(
                reactor_type,
                e_act_ev,
                de_h_ev,
                de_c_ev,
                t_k,
                pressure_pa,
            )
        })
        .collect()
}
