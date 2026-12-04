//! Small, explicit electrochemical kinetics equations for screening diagnostics.

use thiserror::Error;

pub const FARADAY_C_MOL: f64 = 96485.33212;
pub const K_B_EV_K: f64 = 8.617333262e-5;
pub const R_J_MOL_K: f64 = 8.314462618;

#[derive(Debug, Error, PartialEq)]
pub enum KineticsError {
    #[error("reference current and temperature must be positive")]
    NonPositiveReferenceOrTemp,
    #[error("descriptor values must be finite")]
    NonFiniteDescriptor,
    #[error("current, temperature, and electron count are invalid")]
    InvalidButlerVolmerInputs,
    #[error("symmetry_factor must lie strictly between zero and one")]
    InvalidSymmetryFactor,
}

pub fn exchange_current_density(
    descriptor_ev: f64,
    optimum_ev: f64,
    reference_a_cm2: f64,
    temperature_k: f64,
) -> Result<f64, KineticsError> {
    if reference_a_cm2 <= 0.0 || temperature_k <= 0.0 {
        return Err(KineticsError::NonPositiveReferenceOrTemp);
    }
    if !descriptor_ev.is_finite() || !optimum_ev.is_finite() {
        return Err(KineticsError::NonFiniteDescriptor);
    }
    Ok(reference_a_cm2 * (-(descriptor_ev - optimum_ev).abs() / (K_B_EV_K * temperature_k)).exp())
}

pub fn butler_volmer_current_density(
    exchange_current_a_cm2: f64,
    overpotential_v: f64,
    temperature_k: f64,
    symmetry_factor: f64,
    electrons: u32,
) -> Result<f64, KineticsError> {
    if exchange_current_a_cm2 < 0.0 || temperature_k <= 0.0 || electrons == 0 {
        return Err(KineticsError::InvalidButlerVolmerInputs);
    }
    if symmetry_factor <= 0.0 || symmetry_factor >= 1.0 {
        return Err(KineticsError::InvalidSymmetryFactor);
    }
    let factor = (electrons as f64) * FARADAY_C_MOL / (R_J_MOL_K * temperature_k);
    Ok(exchange_current_a_cm2
        * (((1.0 - symmetry_factor) * factor * overpotential_v).exp()
            - (-symmetry_factor * factor * overpotential_v).exp()))
}
