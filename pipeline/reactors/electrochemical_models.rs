//! Electrochemical & NTEC reactor-dispatch models.

use crate::electrochemistry::native_models::{
    coupled_electrochemical_operating_point, coupled_ntec_operating_point,
    CoupledElectrochemicalConditions, CoupledElectrochemicalResult, CoupledNtecConditions,
    CoupledNtecResult, NativeModelError,
};

/// Evaluate the coupled NTEC reactor operating point for the given barrier and conditions.
pub fn run_ntec_reactor(
    e_act_ev: f64,
    temperature_k: f64,
    pressure_pa: f64,
) -> Result<CoupledNtecResult, NativeModelError> {
    let mut cond = CoupledNtecConditions::default();
    cond.e_act_ev = e_act_ev;
    cond.temperature_k = temperature_k;
    cond.pressure_pa = pressure_pa;
    coupled_ntec_operating_point(cond)
}

/// Evaluate the coupled electrochemical reactor operating point for the given conditions.
pub fn run_electrochemical_reactor(
    e_act_ev: f64,
    temperature_k: f64,
    pressure_pa: f64,
    applied_potential_v: Option<f64>,
) -> CoupledElectrochemicalResult {
    let mut cond = CoupledElectrochemicalConditions::default();
    cond.e_act_ev = e_act_ev;
    cond.temperature_k = temperature_k;
    cond.pressure_pa = Some(pressure_pa);
    cond.applied_potential_v = applied_potential_v;
    coupled_electrochemical_operating_point(cond)
}
