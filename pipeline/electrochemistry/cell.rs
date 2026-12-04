//! Analytic first-tier electrochemical cell balance.

use crate::electrochemistry::transport::{concentration_overpotential_v, TransportError};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellOperatingPoint {
    pub reversible_voltage_v: f64,
    pub anode_overpotential_v: f64,
    pub cathode_overpotential_v: f64,
    pub current_a: f64,
    pub limiting_current_a: f64,
    pub resistance_ohm: f64,
    pub temperature_k: f64,
    pub electrons: u32,
}

#[derive(Debug, Error, PartialEq)]
pub enum CellError {
    #[error("current and resistance must be nonnegative")]
    NegativeCurrentOrResistance,
    #[error(transparent)]
    Transport(#[from] TransportError),
}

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
