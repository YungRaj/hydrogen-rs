//! Analytic first-tier electrochemical cell balance.

use crate::electrochemistry::transport::{concentration_overpotential_v, TransportError};
use thiserror::Error;

/// Operating inputs for a first-tier electrochemical cell voltage balance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellOperatingPoint {
    /// Thermodynamic reversible cell voltage in volts (`[V]`).
    pub reversible_voltage_v: f64,
    /// Anode activation overpotential in volts (`[V]`).
    pub anode_overpotential_v: f64,
    /// Cathode activation overpotential in volts (`[V]`).
    pub cathode_overpotential_v: f64,
    /// Total cell current in amperes (`[A]`).
    pub current_a: f64,
    /// Mass-transfer limiting current in amperes (`[A]`).
    pub limiting_current_a: f64,
    /// Effective ohmic resistance in ohms (`[Ohm]`).
    pub resistance_ohm: f64,
    /// Operating temperature in kelvin (`[K]`).
    pub temperature_k: f64,
    /// Number of electrons transferred per reaction event.
    pub electrons: u32,
}

/// Validation and transport errors from [`cell_voltage`].
#[derive(Debug, Error, PartialEq)]
pub enum CellError {
    /// Current or ohmic resistance was negative.
    #[error("current and resistance must be nonnegative")]
    NegativeCurrentOrResistance,
    /// Underlying electrolyte transport calculation failed.
    #[error(transparent)]
    Transport(#[from] TransportError),
}

/// Compute total cell voltage in volts (`[V]`) at the given operating point.
pub fn cell_voltage(point: CellOperatingPoint) -> Result<f64, CellError> {
    if point.current_a < 0.0 || point.resistance_ohm < 0.0 {
        return Err(CellError::NegativeCurrentOrResistance);
    }
    let concentration = concentration_overpotential_v(
        point.current_a,
        point.limiting_current_a,
        point.temperature_k,
        point.electrons,
    )?;
    Ok(point.reversible_voltage_v
        + point.anode_overpotential_v
        + point.cathode_overpotential_v.abs()
        + point.current_a * point.resistance_ohm
        + concentration)
}
