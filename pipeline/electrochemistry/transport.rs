//! Analytic first-tier electrolyte transport relations.

use crate::electrochemistry::kinetics::{FARADAY_C_MOL, R_J_MOL_K};
use thiserror::Error;

/// Validation errors for first-tier electrolyte transport equations.
#[derive(Debug, Error, PartialEq)]
pub enum TransportError {
    /// Electrode gap, conductivity, or area was non-positive.
    #[error("gap, conductivity, and area must be positive")]
    NonPositiveOhmicInputs,
    /// Diffusivity, concentration, area, boundary layer, or electron count was non-positive.
    #[error("transport inputs must be positive")]
    NonPositiveLimitingInputs,
    /// Limiting current, temperature, or electron count was non-positive.
    #[error("limiting current, temperature, and electrons are invalid")]
    InvalidConcentrationInputs,
    /// Operating current lay outside `[0, I_lim)`.
    #[error("current must satisfy 0 <= I < I_lim")]
    CurrentOutOfRange,
}

/// Compute planar electrolyte ohmic resistance in ohms (`[Ohm]`).
pub fn ohmic_resistance_ohm(
    gap_m: f64,
    conductivity_s_m: f64,
    area_m2: f64,
) -> Result<f64, TransportError> {
    if gap_m <= 0.0 || conductivity_s_m <= 0.0 || area_m2 <= 0.0 {
        return Err(TransportError::NonPositiveOhmicInputs);
    }
    Ok(gap_m / (conductivity_s_m * area_m2))
}

/// Compute mass-transfer limiting current in amperes (`[A]`).
pub fn limiting_current_a(
    electrons: u32,
    diffusivity_m2_s: f64,
    concentration_mol_m3: f64,
    area_m2: f64,
    boundary_layer_m: f64,
) -> Result<f64, TransportError> {
    if electrons == 0
        || diffusivity_m2_s <= 0.0
        || concentration_mol_m3 <= 0.0
        || area_m2 <= 0.0
        || boundary_layer_m <= 0.0
    {
        return Err(TransportError::NonPositiveLimitingInputs);
    }
    Ok((electrons as f64)
        * FARADAY_C_MOL
        * diffusivity_m2_s
        * concentration_mol_m3
        * area_m2
        / boundary_layer_m)
}

/// Compute concentration overpotential in volts (`[V]`).
pub fn concentration_overpotential_v(
    current_a: f64,
    limiting_current_a_value: f64,
    temperature_k: f64,
    electrons: u32,
) -> Result<f64, TransportError> {
    if limiting_current_a_value <= 0.0 || temperature_k <= 0.0 || electrons == 0 {
        return Err(TransportError::InvalidConcentrationInputs);
    }
    let fraction = current_a / limiting_current_a_value;
    if fraction < 0.0 || fraction >= 1.0 {
        return Err(TransportError::CurrentOutOfRange);
    }
    Ok(R_J_MOL_K * temperature_k / ((electrons as f64) * FARADAY_C_MOL)
        * (1.0 / (1.0 - fraction)).ln())
}
