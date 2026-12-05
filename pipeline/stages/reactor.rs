//! Single-candidate reactor evaluation stage.

use crate::data_models::core::ReactorTypeName;
use crate::reactors::models::{dispatch_screening_reactor, ReactorDispatchResult};

/// Evaluate a single candidate reactor operating point via screening dispatch.
pub fn run_reactor_stage(
    reactor_type: ReactorTypeName,
    e_act_ev: f64,
    temperature_k: f64,
    pressure_pa: f64,
) -> ReactorDispatchResult {
    dispatch_screening_reactor(reactor_type, e_act_ev, temperature_k, pressure_pa)
}
