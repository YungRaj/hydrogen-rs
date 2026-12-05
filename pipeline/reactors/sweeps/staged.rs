//! Staged Lagrangian reactor integration helpers.

use crate::reactors::models::{dispatch_screening_reactor, ReactorDispatchResult};
use crate::data_models::core::ReactorTypeName;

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
