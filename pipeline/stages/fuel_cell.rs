//! Fuel-cell cathode & PEMFC stack stage.

use crate::data_models::stages::FuelCellState;
use crate::fuel_cell::pemfc::{
    simulate_pemfc, tafel_slope_by_class, PEMFCConfig, PEMFCError,
};
use crate::fuel_cell::stack::{model_stack, StackConfig, StackResult};

/// Simulate a PEMFC single cell and 400-cell stack for `cathode_name` at `orr_overpotential_v` (`[V]`).
pub fn run_fuel_cell_stage(
    cathode_name: &str,
    orr_overpotential_v: f64,
) -> Result<(FuelCellState, StackResult), PEMFCError> {
    run_fuel_cell_stage_for_class(cathode_name, "HEA", orr_overpotential_v)
}

/// Simulate a PEMFC single cell and 400-cell stack using `material_class`-specific ORR Tafel slope.
pub fn run_fuel_cell_stage_for_class(
    cathode_name: &str,
    material_class: &str,
    orr_overpotential_v: f64,
) -> Result<(FuelCellState, StackResult), PEMFCError> {
    let cell = simulate_pemfc(&PEMFCConfig {
        cathode_catalyst: cathode_name.to_owned(),
        orr_overpotential_v,
        orr_tafel_slope_mv_dec: tafel_slope_by_class(material_class),
        ..Default::default()
    })?;
    Ok(summarize_fuel_cell_stage(&cell, orr_overpotential_v))
}

/// Build a [`FuelCellState`] and 400-cell [`StackResult`] directly from a pre-simulated
/// [`crate::fuel_cell::pemfc::PEMFCResult`] so stack power and efficiency strictly match the winning membrane.
pub fn summarize_fuel_cell_stage(
    cell: &crate::fuel_cell::pemfc::PEMFCResult,
    orr_overpotential_v: f64,
) -> (FuelCellState, StackResult) {
    let stack = model_stack(&StackConfig {
        cell_voltage_v: cell.peak_voltage_v,
        current_density_a_cm2: cell.peak_current_a_cm2,
        ..Default::default()
    });
    let state = FuelCellState {
        n_cathodes_screened: 1,
        n_valid: 1,
        n_pemfc_simulations: Some(1),
        best_power_w_cm2: Some(cell.peak_power_w_cm2),
        best_efficiency: Some(cell.efficiency_at_peak),
        best_overpotential_v: Some(orr_overpotential_v),
        stack_net_kw: Some(stack.net_power_kw),
        stack_efficiency: Some(stack.system_efficiency),
    };
    (state, stack)
}
