//! Fluidized Bed Reactor Kunii-Levenspiel hydrodynamics and Cantera C++ FFI.

use crate::data_models::reactors::KuniiLevenspielExchangeMetrics;
use crate::reactors::cantera_ffi::{run_fluidized_bed, CanteraFfiError, CanteraPfrResult};

/// Compute Kunii-Levenspiel two-phase fluidized-bed bubble-emulsion exchange metrics.
pub fn kunii_levenspiel_metrics(
    superficial_velocity_m_s: f64,
    u_mf_m_s: f64,
    bubble_diameter_m: f64,
) -> KuniiLevenspielExchangeMetrics {
    let u0 = superficial_velocity_m_s.max(1e-6);
    let umf = u_mf_m_s.max(1e-6);
    let db = bubble_diameter_m.max(1e-3);
    let u_br = 0.711 * (9.81 * db).sqrt();
    let u_b = (u0 - umf).max(0.0) + u_br;
    let delta_b = ((u0 - umf).max(0.0) / u_b.max(1e-6)).clamp(0.0, 0.85);
    let k_be = 4.5 * (umf / db) + 5.85 * (2.0e-5_f64.sqrt() * 9.81_f64.powf(0.25)) / db.powf(1.25);
    let bypass = (delta_b * (-k_be * 0.5).exp()).clamp(0.0, 0.90);
    KuniiLevenspielExchangeMetrics {
        u_mf_m_s: umf,
        bubble_fraction: delta_b,
        k_be_1_s: k_be,
        bypass_fraction: bypass,
    }
}

/// Simulate a fluidized-bed reactor via the Cantera C++ FFI bridge.
pub fn simulate_fluidized_bed(
    mech_path: Option<&str>,
    temperature_k: f64,
    pressure_pa: f64,
    residence_time_s: f64,
    surface_area_vol_ratio: f64,
    bubble_bypass_fraction: f64,
    n_stages: u32,
) -> Result<CanteraPfrResult, CanteraFfiError> {
    let path = mech_path.unwrap_or("mechanisms/ch4_pyrolysis.yaml");
    run_fluidized_bed(
        path,
        temperature_k,
        pressure_pa,
        residence_time_s,
        surface_area_vol_ratio,
        bubble_bypass_fraction,
        n_stages,
    )
}
