//! Plug Flow Reactor (PFR) simulation via Cantera C++ FFI or analytical screening fallback.

use crate::reactors::cantera_ffi::{run_pfr_isothermal, CanteraFfiError, CanteraPfrResult};

/// Simulate an isothermal plug-flow reactor via the Cantera C++ FFI bridge.
pub fn simulate_pfr(
    mech_path: Option<&str>,
    temperature_k: f64,
    pressure_pa: f64,
    residence_time_s: f64,
    surface_area_vol_ratio: f64,
    n_stages: u32,
) -> Result<CanteraPfrResult, CanteraFfiError> {
    let path = mech_path.unwrap_or("mechanisms/ch4_pyrolysis.yaml");
    run_pfr_isothermal(
        path,
        temperature_k,
        pressure_pa,
        residence_time_s,
        surface_area_vol_ratio,
        n_stages,
    )
}
