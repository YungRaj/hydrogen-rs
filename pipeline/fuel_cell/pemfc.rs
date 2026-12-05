//! 1D Through-MEA PEMFC Electrochemical Model.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Universal gas constant (`J / (mol * K)`).
pub const R_GAS: f64 = 8.314462618;
/// Faraday constant (`C / mol`).
pub const F_CONST: f64 = 96485.33212;
/// Lower heating value of hydrogen (`J / mol`).
pub const H2_LHV_J_MOL: f64 = 241_800.0;
/// Thermoneutral LHV-equivalent hydrogen cell voltage (`V`).
pub const LHV_VOLTAGE_V: f64 = H2_LHV_J_MOL / (2.0 * F_CONST);
/// Nominal rated cell voltage used to evaluate rated power (`V`).
pub const RATED_VOLTAGE_V: f64 = 0.6;

/// Returns the default ORR Tafel slope (`mV / dec`) for a catalyst material class.
pub fn tafel_slope_by_class(material_class: &str) -> f64 {
    match material_class {
        "SolidCatalyst" => 65.0,
        "HEA" => 70.0,
        "CoreShell" => 63.0,
        "Intermetallic" => 62.0,
        "SAC" => 78.0,
        "DAC" => 72.0,
        "SAA" => 66.0,
        "Perovskite" => 110.0,
        "Spinel" => 105.0,
        "MOF" => 85.0,
        "COF" => 90.0,
        "MetalFreeCarbon" => 130.0,
        "MoltenMetal" => 70.0,
        "MetalHydride" => 70.0,
        "MAXPhase" => 85.0,
        "MXene" => 80.0,
        _ => 70.0,
    }
}

/// Operating conditions and material parameters for a 1D through-MEA PEMFC simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PEMFCConfig {
    /// Cell operating temperature (`[K]`).
    pub t_k: f64,
    /// Anode gas channel total pressure (`Pa`).
    pub p_anode_pa: f64,
    /// Cathode gas channel total pressure (`Pa`).
    pub p_cathode_pa: f64,
    /// Anode inlet relative humidity in `[0, 1]`.
    pub rh_anode: f64,
    /// Cathode inlet relative humidity in `[0, 1]`.
    pub rh_cathode: f64,
    /// Polymer electrolyte membrane identifier.
    pub membrane_name: String,
    /// Membrane thickness (`m`).
    pub membrane_thickness_m: f64,
    /// Reference membrane proton conductivity at 353.15 K and RH = 1 (`S / m`).
    pub membrane_conductivity_s_m: f64,
    /// Cathode ORR catalyst identifier.
    pub cathode_catalyst: String,
    /// Cathode PGM catalyst loading (`mg / cm2`).
    pub cathode_loading_mg_cm2: f64,
    /// Cathode electrochemical roughness factor (`cm2_ECSA / cm2_geo`).
    pub cathode_roughness_factor: f64,
    /// Cathode catalyst layer thickness (`m`).
    pub catalyst_layer_thickness_m: f64,
    /// Cathode catalyst layer oxygen transport resistance (`s / m`).
    pub catalyst_layer_oxygen_resistance_s_m: f64,
    /// Catalyst layer ionomer volume fraction.
    pub ionomer_fraction: f64,
    /// Nominal ORR kinetic overpotential (`V`).
    pub orr_overpotential_v: f64,
    /// ORR Tafel slope (`mV / dec`).
    pub orr_tafel_slope_mv_dec: f64,
    /// Anode HOR catalyst identifier.
    pub anode_catalyst: String,
    /// Anode PGM catalyst loading (`mg / cm2`).
    pub anode_loading_mg_cm2: f64,
    /// Anode HOR exchange current density (`A / cm2`).
    pub hor_exchange_current_a_cm2: f64,
    /// Anode hydrogen feed purity mole fraction in `(0, 1]`.
    pub hydrogen_purity: f64,
    /// Carbon monoxide impurity concentration in hydrogen feed (`ppm`).
    pub co_ppm: f64,
    /// Sulfur impurity concentration in hydrogen feed (`ppb`).
    pub sulfur_ppb: f64,
    /// Parasitic hydrogen crossover current density (`A / cm2`).
    pub h2_crossover_current_a_cm2: f64,
    /// Optional voltage degradation rate (`uV / h`).
    pub voltage_degradation_uv_h: Option<f64>,
    /// Gas diffusion layer (GDL) thickness (`m`).
    pub gdl_thickness_m: f64,
    /// Gas diffusion layer porosity in `(0, 1]`.
    pub gdl_porosity: f64,
    /// Gas diffusion layer tortuosity factor.
    pub gdl_tortuosity: f64,
    /// Maximum current density for polarization curve sweep (`A / cm2`).
    pub i_max_a_cm2: f64,
    /// Number of current density points in the polarization curve (must be >= 2).
    pub n_points: usize,
}

impl Default for PEMFCConfig {
    fn default() -> Self {
        Self {
            t_k: 353.15,
            p_anode_pa: 150_000.0,
            p_cathode_pa: 150_000.0,
            rh_anode: 1.0,
            rh_cathode: 1.0,
            membrane_name: "Nafion_212".to_owned(),
            membrane_thickness_m: 50e-6,
            membrane_conductivity_s_m: 10.0,
            cathode_catalyst: "Pt/C".to_owned(),
            cathode_loading_mg_cm2: 0.1,
            cathode_roughness_factor: 100.0,
            catalyst_layer_thickness_m: 10e-6,
            catalyst_layer_oxygen_resistance_s_m: 20.0,
            ionomer_fraction: 0.30,
            orr_overpotential_v: 0.35,
            orr_tafel_slope_mv_dec: 70.0,
            anode_catalyst: "Pt/C".to_owned(),
            anode_loading_mg_cm2: 0.05,
            hor_exchange_current_a_cm2: 0.5,
            hydrogen_purity: 0.99997,
            co_ppm: 0.0,
            sulfur_ppb: 0.0,
            h2_crossover_current_a_cm2: 0.002,
            voltage_degradation_uv_h: None,
            gdl_thickness_m: 200e-6,
            gdl_porosity: 0.7,
            gdl_tortuosity: 1.5,
            i_max_a_cm2: 3.0,
            n_points: 100,
        }
    }
}

/// Polarization curve and performance metrics from a 1D PEMFC simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PEMFCResult {
    /// Cathode catalyst identifier.
    pub cathode_catalyst: String,
    /// Membrane identifier.
    pub membrane: String,
    /// Cell operating temperature (`[K]`).
    #[serde(rename = "T_K")]
    pub t_k: f64,
    /// Dry-gas Nernst open-circuit voltage (`V`).
    #[serde(rename = "OCV_V")]
    pub ocv_v: f64,
    /// Humidified-gas Nernst open-circuit voltage (`V`).
    #[serde(rename = "OCV_wet_V")]
    pub ocv_wet_v: f64,
    /// Effective membrane proton conductivity at nominal humidity (`S / m`).
    #[serde(rename = "effective_membrane_conductivity_S_m")]
    pub effective_membrane_conductivity_s_m: f64,
    /// Total PGM catalyst loading across cathode and anode (`mg / cm2`).
    pub pgm_loading_mg_cm2: f64,
    /// Peak electrical power density across the sweep (`W / cm2`).
    #[serde(rename = "peak_power_W_cm2")]
    pub peak_power_w_cm2: f64,
    /// Current density at peak power (`A / cm2`).
    #[serde(rename = "peak_current_A_cm2")]
    pub peak_current_a_cm2: f64,
    /// Cell voltage at peak power (`V`).
    #[serde(rename = "peak_voltage_V")]
    pub peak_voltage_v: f64,
    /// Whether peak power occurred at the upper sweep bound `i_max_a_cm2`.
    pub peak_power_limited_by_sweep: bool,
    /// LHV electrical efficiency at peak power.
    pub efficiency_at_peak: f64,
    /// Heating-value basis used for efficiency calculations (`"LHV"`).
    pub efficiency_basis: String,
    /// Multiplicative anode HOR exchange-current retention factor after impurity poisoning.
    pub hydrogen_impurity_factor: f64,
    /// Total through-MEA oxygen mass-transport resistance (`s / m`).
    pub oxygen_transport_resistance_s_m: f64,
    /// Optional voltage degradation rate (`uV / h`).
    #[serde(rename = "voltage_degradation_uV_h")]
    pub voltage_degradation_uv_h: Option<f64>,
    /// Epistemic evidence classification label (`"modeled"`).
    pub evidence_level: String,
    /// Whether experimental MEA validation is required.
    pub requires_mea_validation: bool,
    /// Electrical power density at nominal rated voltage (`0.6 V`, `W / cm2`).
    #[serde(rename = "rated_power_W_cm2")]
    pub rated_power_w_cm2: Option<f64>,
    /// Current density at nominal rated voltage (`0.6 V`, `A / cm2`).
    #[serde(rename = "rated_current_A_cm2")]
    pub rated_current_a_cm2: Option<f64>,
    /// LHV electrical efficiency at nominal rated voltage.
    pub efficiency_at_rated: Option<f64>,
    /// Mass-transport-limited cathode current density (`A / cm2`).
    #[serde(rename = "limiting_current_A_cm2")]
    pub limiting_current_a_cm2: f64,
    /// Nominal total area-specific ohmic resistance (`ohm * cm2`).
    #[serde(rename = "R_ohmic_ohm_cm2")]
    pub r_ohmic_ohm_cm2: f64,
    /// Configured ORR kinetic overpotential (`V`).
    #[serde(rename = "orr_overpotential_V")]
    pub orr_overpotential_v: f64,
    /// Configured ORR Tafel slope (`mV / dec`).
    #[serde(rename = "tafel_slope_mV_dec")]
    pub tafel_slope_mv_dec: f64,
    /// Simulated current density grid (`A / cm2`).
    pub current_density: Vec<f64>,
    /// Simulated cell voltage curve (`V`).
    pub voltage: Vec<f64>,
    /// Simulated power density curve (`W / cm2`).
    pub power_density: Vec<f64>,
}

/// Errors returned by PEMFC polarization simulations.
#[derive(Debug, Error, PartialEq)]
pub enum PEMFCError {
    /// Hydrogen purity or impurity concentrations are outside valid bounds.
    #[error("invalid hydrogen impurity specification")]
    InvalidImpuritySpec,
    /// Number of polarization grid points is less than 2.
    #[error("n_points must be at least 2")]
    InvalidGridPoints,
}

/// Computes water vapor saturation pressure (`Pa`) at temperature `t_k` (`[K]`) using Springer's correlation.
pub fn water_saturation_pressure_pa(t_k: f64) -> f64 {
    let t_c = t_k - 273.15;
    let log10_p_atm =
        -2.1794 + 0.02953 * t_c - 9.1837e-5 * t_c.powi(2) + 1.4454e-7 * t_c.powi(3);
    10.0_f64.powf(log10_p_atm) * 101_325.0
}

/// Computes the dimensionless Springer membrane conductivity multiplier relative to 353.15 K and RH = 1.
pub fn springer_conductivity_multiplier(t_k: f64, rh_anode: f64, rh_cathode: f64) -> f64 {
    let a_w = (0.5 * (rh_anode + rh_cathode)).clamp(0.0, 1.0);
    let lam = 0.043 + 17.81 * a_w - 39.85 * a_w.powi(2) + 36.0 * a_w.powi(3);
    let sigma_raw =
        (0.005139 * lam - 0.00326).max(0.001) * (1268.0 * (1.0 / 303.15 - 1.0 / t_k.max(273.15))).exp();
    let lam_ref = 0.043 + 17.81 - 39.85 + 36.0;
    let sigma_ref =
        (0.005139 * lam_ref - 0.00326) * (1268.0_f64 * (1.0 / 303.15 - 1.0 / 353.15)).exp();
    sigma_raw / sigma_ref
}

/// Computes the reversible Nernst potential (`V`) for H2/O2 at temperature `t_k` (`[K]`) and partial pressures (`atm`).
pub fn nernst_voltage(t_k: f64, p_h2_atm: f64, p_o2_atm: f64) -> f64 {
    let e0 = 1.229 - 0.85e-3 * (t_k - 298.15);
    e0 + (R_GAS * t_k / (2.0 * F_CONST)) * (p_h2_atm * p_o2_atm.sqrt()).ln()
}

/// Computes cathode ORR activation overpotential (`V`) using a Butler-Volmer `asinh` form.
pub fn cathode_activation_loss(j: f64, j0_cathode: f64, tafel_slope_v: f64) -> f64 {
    if j <= 0.0 || j0_cathode <= 0.0 {
        return 0.0;
    }
    let b_natural = tafel_slope_v / 10.0_f64.ln();
    b_natural * (j / (2.0 * j0_cathode)).asinh()
}

/// Computes anode HOR activation overpotential (`V`) using a symmetric Butler-Volmer `asinh` form.
pub fn anode_activation_loss(j: f64, j0_anode: f64, t_k: f64) -> f64 {
    let alpha = 0.5;
    (R_GAS * t_k / (alpha * F_CONST)) * (j / (2.0 * j0_anode)).asinh()
}

/// Computes ohmic voltage loss (`V`) from current density (`A / cm2`) and area-specific resistance (`ohm * cm2`).
pub fn ohmic_loss(j: f64, r_ohmic_ohm_cm2: f64) -> f64 {
    j * r_ohmic_ohm_cm2
}

/// Computes concentration/mass-transport voltage loss (`V`) relative to limiting current density `j_l` (`A / cm2`).
pub fn mass_transport_loss(j: f64, j_l: f64, t_k: f64) -> f64 {
    if j <= 0.0 || j_l <= 0.0 {
        return 0.0;
    }
    let c = R_GAS * t_k.max(273.15) / (4.0 * F_CONST);
    -c * (1.0 - j / j_l).max(0.01).ln()
}

/// Computes total cathode oxygen transport resistance (`s / m`) through GDL and catalyst layer.
pub fn oxygen_transport_resistance_s_m(config: &PEMFCConfig) -> f64 {
    let d_o2_bulk =
        2.1e-5 * (config.t_k / 293.15).powf(1.75) * (101_325.0 / config.p_cathode_pa);
    let d_o2_eff = d_o2_bulk * config.gdl_porosity / config.gdl_tortuosity;
    config.gdl_thickness_m / d_o2_eff + config.catalyst_layer_oxygen_resistance_s_m
}

/// Computes cathode oxygen-transport limiting current density (`A / cm2`).
pub fn compute_limiting_current(config: &PEMFCConfig) -> f64 {
    let x_o2 = 0.21;
    let c_o2 = x_o2 * config.p_cathode_pa / (R_GAS * config.t_k);
    let j_l = 4.0 * F_CONST * c_o2 / oxygen_transport_resistance_s_m(config);
    j_l * 1e-4
}

fn rated_point(j_array: &[f64], v_array: &[f64], voltage: f64) -> (Option<f64>, Option<f64>, Option<f64>) {
    let Some(index) = v_array.iter().position(|&v| v <= voltage) else {
        return (None, None, None);
    };
    if index == 0 && v_array[0] < voltage {
        return (None, None, None);
    }
    let current = if index == 0 {
        j_array[0]
    } else {
        let v_hi = v_array[index - 1];
        let v_lo = v_array[index];
        let j_lo = j_array[index - 1];
        let j_hi = j_array[index];
        let fraction = if v_hi != v_lo {
            (v_hi - voltage) / (v_hi - v_lo)
        } else {
            0.0
        };
        j_lo + fraction * (j_hi - j_lo)
    };
    (Some(current), Some(current * voltage), Some(voltage / LHV_VOLTAGE_V))
}

/// Runs a 1D through-MEA PEMFC polarization curve simulation and returns cell performance metrics.
pub fn simulate_pemfc(config: &PEMFCConfig) -> Result<PEMFCResult, PEMFCError> {
    if config.hydrogen_purity <= 0.0
        || config.hydrogen_purity > 1.0
        || config.co_ppm < 0.0
        || config.sulfur_ppb < 0.0
    {
        return Err(PEMFCError::InvalidImpuritySpec);
    }
    if config.n_points < 2 {
        return Err(PEMFCError::InvalidGridPoints);
    }

    let p_h2 = config.p_anode_pa / 101_325.0;
    let p_o2 = 0.21 * config.p_cathode_pa / 101_325.0;
    let ocv = nernst_voltage(config.t_k, p_h2, p_o2);
    let p_sat = water_saturation_pressure_pa(config.t_k);
    let p_h2_wet = (config.p_anode_pa - config.rh_anode * p_sat).max(1000.0) / 101_325.0;
    let p_o2_wet =
        0.21 * (config.p_cathode_pa - config.rh_cathode * p_sat).max(1000.0) / 101_325.0;
    let ocv_wet = nernst_voltage(config.t_k, p_h2_wet, p_o2_wet);

    let tafel_slope = config.orr_tafel_slope_mv_dec * 1e-3;
    let b_natural = tafel_slope / 10.0_f64.ln();
    let loading_scale = if config.cathode_loading_mg_cm2 > 0.0 {
        config.cathode_loading_mg_cm2 / 0.4
    } else {
        1.0
    };
    let j0_cathode = 1e-3
        * (-config.orr_overpotential_v / b_natural).exp()
        * config.cathode_roughness_factor
        * loading_scale;

    let impurity_factor =
        config.hydrogen_purity * (-0.08 * config.co_ppm - 0.002 * config.sulfur_ppb).exp();
    let j0_anode = config.hor_exchange_current_a_cm2 * impurity_factor;

    let cond_mult = springer_conductivity_multiplier(config.t_k, config.rh_anode, config.rh_cathode);
    let eff_conductivity = (config.membrane_conductivity_s_m * cond_mult).max(1e-4);
    let r_membrane = config.membrane_thickness_m / eff_conductivity * 1e4;
    let r_electronic = 0.005;
    let r_contact = 0.01;
    let r_total = r_membrane + r_electronic + r_contact;
    let r_o2 = oxygen_transport_resistance_s_m(config);
    let j_l = compute_limiting_current(config);

    let j_cross = config.h2_crossover_current_a_cm2.max(0.0);
    let j_upper = config.i_max_a_cm2.min(j_l * 0.98);
    let n = config.n_points;
    let mut j_array = Vec::with_capacity(n);
    let mut v_array = Vec::with_capacity(n);
    let mut p_array = Vec::with_capacity(n);

    for i in 0..n {
        let j = 0.001 + (j_upper - 0.001) * (i as f64) / ((n - 1) as f64);
        let rh_drag_shift = 0.04 * j * (config.membrane_thickness_m / 50e-6);
        let rh_c_eff = (config.rh_cathode + rh_drag_shift).clamp(0.05, 1.0);
        let rh_a_eff = (config.rh_anode - 0.25 * rh_drag_shift).clamp(0.05, 1.0);
        let cond_mult_j = springer_conductivity_multiplier(config.t_k, rh_a_eff, rh_c_eff);
        let eff_cond_j = (config.membrane_conductivity_s_m * cond_mult_j).max(1e-4);
        let r_total_j = (config.membrane_thickness_m / eff_cond_j * 1e4) + r_electronic + r_contact;

        let eta_cathode = cathode_activation_loss(j + j_cross, j0_cathode, tafel_slope);
        let eta_anode = anode_activation_loss(j, j0_anode, config.t_k);
        let eta_ohmic = ohmic_loss(j, r_total_j);
        let eta_mt = mass_transport_loss(j, j_l, config.t_k);

        let v = (ocv_wet - eta_cathode - eta_anode - eta_ohmic - eta_mt).max(0.0);
        j_array.push(j);
        v_array.push(v);
        p_array.push(j * v);
    }

    let (peak_idx, &peak_power) = p_array
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();
    let peak_current = j_array[peak_idx];
    let peak_voltage = v_array[peak_idx];
    let peak_limited_by_sweep = peak_idx == n - 1 && config.i_max_a_cm2 < j_l * 0.98;
    let efficiency_peak = peak_voltage / LHV_VOLTAGE_V;
    let (rated_current, rated_power, efficiency_rated) =
        rated_point(&j_array, &v_array, RATED_VOLTAGE_V);

    Ok(PEMFCResult {
        cathode_catalyst: config.cathode_catalyst.clone(),
        membrane: config.membrane_name.clone(),
        t_k: config.t_k,
        ocv_v: ocv,
        ocv_wet_v: ocv_wet,
        effective_membrane_conductivity_s_m: eff_conductivity,
        pgm_loading_mg_cm2: config.cathode_loading_mg_cm2 + config.anode_loading_mg_cm2,
        peak_power_w_cm2: peak_power,
        peak_current_a_cm2: peak_current,
        peak_voltage_v: peak_voltage,
        peak_power_limited_by_sweep: peak_limited_by_sweep,
        efficiency_at_peak: efficiency_peak,
        efficiency_basis: "LHV".to_owned(),
        hydrogen_impurity_factor: impurity_factor,
        oxygen_transport_resistance_s_m: r_o2,
        voltage_degradation_uv_h: config.voltage_degradation_uv_h,
        evidence_level: "modeled".to_owned(),
        requires_mea_validation: true,
        rated_power_w_cm2: rated_power,
        rated_current_a_cm2: rated_current,
        efficiency_at_rated: efficiency_rated,
        limiting_current_a_cm2: j_l,
        r_ohmic_ohm_cm2: r_total,
        orr_overpotential_v: config.orr_overpotential_v,
        tafel_slope_mv_dec: config.orr_tafel_slope_mv_dec,
        current_density: j_array,
        voltage: v_array,
        power_density: p_array,
    })
}
