//! Molten Metal Bubble Column Reactor (MMBCR) hydrodynamics and Cantera C++ FFI.

use crate::data_models::reactors::MMBCRHydrodynamicsResult;
use crate::reactors::cantera_ffi::{run_mmbcr, CanteraFfiError, CanteraPfrResult};

/// Compute bubble rise velocity, gas holdup, and interfacial area for an MMBCR column.
pub fn mmbcr_hydrodynamics(
    superficial_gas_velocity_m_s: f64,
    bubble_diameter_mm: f64,
) -> MMBCRHydrodynamicsResult {
    let u_g = superficial_gas_velocity_m_s.max(1e-4);
    let d_b_m = (bubble_diameter_mm / 1000.0).max(1e-4);
    let rise_vel = 0.711 * (9.81 * d_b_m).sqrt();
    let holdup = (u_g / (u_g + rise_vel)).clamp(0.01, 0.60);
    let interfacial_area = 6.0 * holdup / d_b_m;
    MMBCRHydrodynamicsResult {
        bubble_diameter_mm,
        rise_velocity_m_s: rise_vel,
        gas_holdup_fraction: holdup,
        interfacial_area_m2_m3: interfacial_area,
    }
}

/// Simulate a molten-metal bubble column reactor via the Cantera C++ FFI bridge.
pub fn simulate_mmbcr(
    mech_path: Option<&str>,
    temperature_k: f64,
    pressure_pa: f64,
    residence_time_s: f64,
    interfacial_area_per_vol: f64,
    n_cstrs: u32,
) -> Result<CanteraPfrResult, CanteraFfiError> {
    let path = mech_path.unwrap_or("mechanisms/ch4_pyrolysis.yaml");
    run_mmbcr(
        path,
        temperature_k,
        pressure_pa,
        residence_time_s,
        interfacial_area_per_vol,
        n_cstrs,
    )
}
