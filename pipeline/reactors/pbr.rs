//! Packed Bed Reactor (PBR) Ergun pressure drop, Thiele effectiveness, and Cantera C++ FFI.

use crate::data_models::reactors::{PBRErgunDiagnosticsSummary, PBRPelletEffectivenessMetrics};
use crate::reactors::cantera_ffi::{run_pbr_isothermal, CanteraFfiError, CanteraPfrResult};

/// Compute Ergun packed-bed pressure drop `[bar]` and particle Reynolds number.
pub fn ergun_pressure_drop(
    bed_length_m: f64,
    particle_diameter_m: f64,
    void_fraction: f64,
    superficial_velocity_m_s: f64,
    gas_density_kg_m3: f64,
    gas_viscosity_pa_s: f64,
) -> PBRErgunDiagnosticsSummary {
    let eps = void_fraction.clamp(0.15, 0.90);
    let dp = particle_diameter_m.max(1e-5);
    let re_p = gas_density_kg_m3 * superficial_velocity_m_s * dp / gas_viscosity_pa_s.max(1e-9);
    let viscous = 150.0 * (1.0 - eps).powi(2) / eps.powi(3) * gas_viscosity_pa_s * superficial_velocity_m_s / (dp * dp);
    let inertial = 1.75 * (1.0 - eps) / eps.powi(3) * gas_density_kg_m3 * superficial_velocity_m_s.powi(2) / dp;
    let delta_p_pa = (viscous + inertial) * bed_length_m.max(0.0);
    PBRErgunDiagnosticsSummary {
        delta_p_bar: delta_p_pa / 1.0e5,
        superficial_velocity_m_s,
        reynolds_particle: re_p,
    }
}

/// Spherical-pellet Thiele modulus & internal/external effectiveness factor.
pub fn pellet_effectiveness(
    k_v_1_s: f64,
    pellet_radius_m: f64,
    d_eff_m2_s: f64,
    k_mass_transfer_m_s: f64,
) -> PBRPelletEffectivenessMetrics {
    let r_p = pellet_radius_m.max(1e-6);
    let d_e = d_eff_m2_s.max(1e-12);
    let phi = r_p * (k_v_1_s.max(0.0) / d_e).sqrt();
    let eta_int = if phi < 1e-3 {
        1.0
    } else {
        (3.0 / phi) * (1.0 / phi.tanh() - 1.0 / phi)
    };
    let da_ext = (k_v_1_s.max(0.0) * r_p) / (3.0 * k_mass_transfer_m_s.max(1e-9));
    let eta_overall = (eta_int / (1.0 + eta_int * da_ext)).clamp(0.01, 1.0);
    PBRPelletEffectivenessMetrics {
        effectiveness_factor: eta_overall,
        thiele_modulus: phi,
        external_damkohler: da_ext,
        pore_diffusion_m2_s: d_e,
    }
}

/// Simulate an isothermal packed-bed reactor via the Cantera C++ FFI bridge.
pub fn simulate_pbr(
    mech_path: Option<&str>,
    temperature_k: f64,
    pressure_pa: f64,
    residence_time_s: f64,
    catalyst_area_per_vol: f64,
    effectiveness_factor: f64,
    n_stages: u32,
) -> Result<CanteraPfrResult, CanteraFfiError> {
    let path = mech_path.unwrap_or("mechanisms/ch4_pyrolysis.yaml");
    run_pbr_isothermal(
        path,
        temperature_k,
        pressure_pa,
        residence_time_s,
        catalyst_area_per_vol,
        effectiveness_factor,
        n_stages,
    )
}
