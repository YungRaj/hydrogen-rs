//! Provisional native screening points for electrochemical and NTEC pathways.

use crate::electrochemistry::kinetics::{FARADAY_C_MOL, K_B_EV_K};
use crate::electrochemistry::ntec_mechanics::{
    collision_events_per_volume_s, detachment_probability, impact_energy_j, NtecMechanicsError,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Standard enthalpy of methane pyrolysis in joules per mole (`[J/mol]`).
pub const CH4_PYROLYSIS_DELTA_H_J_MOL: f64 = 74850.0;
/// Standard entropy of methane pyrolysis in joules per mole-kelvin (`[J/(mol*K)]`).
pub const CH4_PYROLYSIS_DELTA_S_J_MOL_K: f64 = 80.6;
/// Molar mass of molecular hydrogen (`H2`) in kilograms per mole (`[kg/mol]`).
pub const MOLAR_MASS_H2_KG_MOL: f64 = 0.00201588;
/// Molar mass of two moles of `H2` produced per mole of `CH4` (`[kg/mol]`).
pub const MOLAR_MASS_2H2_KG_MOL: f64 = 0.00403188;

/// Compute thermodynamic reversible voltage in volts (`[V]`) for turquoise methane pyrolysis.
pub fn turquoise_reversible_voltage_v(temperature_k: f64, electrons: u32) -> f64 {
    let n_e = electrons.max(1) as f64;
    let delta_g_j_mol = CH4_PYROLYSIS_DELTA_H_J_MOL - temperature_k * CH4_PYROLYSIS_DELTA_S_J_MOL_K;
    delta_g_j_mol / (n_e * FARADAY_C_MOL)
}

/// Operating conditions for coupled NTEC screening evaluation.
#[derive(Debug, Clone, Copy)]
pub struct CoupledNtecConditions {
    /// Baseline catalytic activation energy in electronvolts (`[eV]`).
    pub e_act_ev: f64,
    /// Reactor operating temperature in kelvin (`[K]`).
    pub temperature_k: f64,
    /// Reactor operating pressure in pascals (`[Pa]`).
    pub pressure_pa: f64,
    /// Active gas-liquid interfacial area in square meters (`[m^2]`).
    pub interface_area_m2: f64,
    /// Effective boundary film thickness in meters (`[m]`).
    pub film_thickness_m: f64,
    /// Methane diffusivity in the liquid medium (`[m^2/s]`).
    pub diffusivity_m2_s: f64,
    /// Henry's law solubility constant (`[mol/(m^3*Pa)]`).
    pub henry_mol_m3_pa: f64,
    /// Wall shear rate in inverse seconds (`[1/s]`).
    pub shear_rate_s: f64,
    /// Field-induced activation barrier reduction in electronvolts (`[eV]`).
    pub field_barrier_reduction_ev: f64,
    /// Molar methane feed rate (`[mol/s]`).
    pub ch4_feed_mol_s: f64,
    /// Dynamic viscosity of the liquid medium (`[Pa*s]`).
    pub liquid_viscosity_pa_s: f64,
}

impl Default for CoupledNtecConditions {
    fn default() -> Self {
        Self {
            e_act_ev: 0.55,
            temperature_k: 473.15,
            pressure_pa: 101_325.0,
            interface_area_m2: 2.7,
            film_thickness_m: 1.0e-3,
            diffusivity_m2_s: 2.0e-9,
            henry_mol_m3_pa: 4.2e-6,
            shear_rate_s: 200.0,
            field_barrier_reduction_ev: 0.20,
            ch4_feed_mol_s: 6.23346e-6,
            liquid_viscosity_pa_s: 0.002,
        }
    }
}

/// Coupled NTEC screening metrics returned by [`coupled_ntec_operating_point`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledNtecResult {
    /// Execution status indicator (e.g., `"complete"`).
    pub status: String,
    /// Particle collision frequency per unit volume (`[1/(m^3*s)]`).
    pub collision_events_per_volume_s: f64,
    /// Characteristic particle impact energy in joules (`[J]`).
    #[serde(rename = "impact_energy_J")]
    pub impact_energy_j: f64,
    /// Probability of carbon detachment per collision in `[0, 1]`.
    pub detachment_probability: f64,
    /// Effective carbon surface regeneration rate constant (`[1/s]`).
    pub carbon_regeneration_rate_1_s: f64,
    /// Fractional methane conversion in `[0, 1]`.
    #[serde(rename = "CH4_conversion")]
    pub ch4_conversion: f64,
    /// Molar selectivity toward hydrogen in `[0, 1]`.
    #[serde(rename = "H2_selectivity")]
    pub h2_selectivity: f64,
    /// Molar selectivity toward solid carbon in `[0, 1]`.
    #[serde(rename = "solid_C_selectivity")]
    pub solid_c_selectivity: f64,
    /// Carbon detachment probability duplicate metric for schema compatibility.
    pub carbon_detachment_probability: f64,
    /// Qualitative detachment regime (`"detaching"` or `"fouling"`).
    pub detachment_regime: String,
    /// Arrhenius rate enhancement factor from interfacial electric field.
    pub field_rate_enhancement: f64,
    /// Nominal interfacial surface charge density (`[C/m^2]`).
    #[serde(rename = "interface_charge_C_m2")]
    pub interface_charge_c_m2: f64,
    /// Nominal interfacial electric field strength (`[V/m]`).
    #[serde(rename = "interface_field_V_m")]
    pub interface_field_v_m: f64,
    /// Applied wall shear rate (`[1/s]`).
    pub wall_shear_rate_s_inv: f64,
    /// Dimensionless Damkohler number comparing reaction and diffusion rates.
    pub damkohler_number: f64,
    /// Specific energy consumption per kilogram of hydrogen produced (`[kWh/kg_H2]`).
    #[serde(rename = "specific_energy_kWh_kg_H2")]
    pub specific_energy_kwh_kg_h2: f64,
}

/// Errors produced by native coupled NTEC operating-point models.
#[derive(Debug, Error)]
pub enum NativeModelError {
    /// Underlying NTEC mechanics input validation failure.
    #[error(transparent)]
    NtecMechanics(#[from] NtecMechanicsError),
}

/// Evaluate a coupled NTEC transport, kinetics, and carbon-detachment operating point.
pub fn coupled_ntec_operating_point(
    cond: CoupledNtecConditions,
) -> Result<CoupledNtecResult, NativeModelError> {
    let t_eff = cond.temperature_k.max(300.0);
    let delta_e_stark = cond.field_barrier_reduction_ev.clamp(0.0, 0.25);
    let e_eff_ev = (cond.e_act_ev - delta_e_stark).max(0.05);
    let enhancement = (delta_e_stark / (K_B_EV_K * t_eff)).exp();
    let k_s = 4.0e-3 * (-e_eff_ev / (K_B_EV_K * t_eff)).exp();
    let da = k_s * cond.film_thickness_m / cond.diffusivity_m2_s.max(1e-15);
    let c_bulk = cond.henry_mol_m3_pa * cond.pressure_pa;
    let j_max = cond.diffusivity_m2_s * c_bulk / cond.film_thickness_m.max(1e-9);

    let d_p = 1.0e-4_f64;
    let n_dens = 1.0e12_f64;
    let m_eff = 1.0e-6_f64;
    let w_adh = 0.15_f64;
    let a_contact = 1.0e-13_f64;
    let collisions = collision_events_per_volume_s(cond.shear_rate_s, d_p, n_dens)?;
    let impact = impact_energy_j(m_eff, cond.shear_rate_s, d_p)?;
    let det_prob = detachment_probability(w_adh, impact, a_contact)?;
    let k_regen =
        collisions / (n_dens * std::f64::consts::PI * d_p.powi(2)) * a_contact * det_prob;

    let da_eff = da * det_prob.max(0.05);
    let j_surface = j_max * (da_eff / (1.0 + da_eff));
    let ntu_rxn = (j_surface * cond.interface_area_m2) / cond.ch4_feed_mol_s.max(1e-15);
    let conversion = (1.0 - (-ntu_rxn).exp()).clamp(0.0, 0.98);
    let consumed = conversion * cond.ch4_feed_mol_s;
    let wall_work_w = cond.liquid_viscosity_pa_s
        * cond.shear_rate_s.powi(2)
        * cond.film_thickness_m
        * cond.interface_area_m2;
    let rxn_enthalpy_w = consumed * 74_850.0;
    let h2_kg_s = 2.0 * consumed * MOLAR_MASS_H2_KG_MOL;
    let spec_energy = if h2_kg_s > 0.0 {
        (wall_work_w + rxn_enthalpy_w) / (h2_kg_s * 3.6e6)
    } else {
        f64::INFINITY
    };
    let q_surf = 8.6466471676339e-5;
    let e_field = q_surf / 7.0e-11;

    Ok(CoupledNtecResult {
        status: "complete".to_owned(),
        collision_events_per_volume_s: collisions,
        impact_energy_j: impact,
        detachment_probability: det_prob,
        carbon_regeneration_rate_1_s: k_regen,
        ch4_conversion: conversion,
        h2_selectivity: 1.0,
        solid_c_selectivity: 1.0,
        carbon_detachment_probability: det_prob,
        detachment_regime: if det_prob >= 0.5 {
            "detaching"
        } else {
            "fouling"
        }
        .to_owned(),
        field_rate_enhancement: enhancement,
        interface_charge_c_m2: q_surf,
        interface_field_v_m: e_field,
        wall_shear_rate_s_inv: cond.shear_rate_s,
        damkohler_number: da,
        specific_energy_kwh_kg_h2: spec_energy,
    })
}

/// Operating conditions for coupled electrochemical screening evaluation.
#[derive(Debug, Clone, Copy)]
pub struct CoupledElectrochemicalConditions {
    /// Baseline catalytic activation energy in electronvolts (`[eV]`).
    pub e_act_ev: f64,
    /// Cell operating temperature in kelvin (`[K]`).
    pub temperature_k: f64,
    /// Optional applied cell voltage override in volts (`[V]`).
    pub applied_potential_v: Option<f64>,
    /// Optional active electrode area override in square meters (`[m^2]`).
    pub electrode_area_m2: Option<f64>,
    /// Electrolyte gap thickness in meters (`[m]`).
    pub electrolyte_thickness_m: f64,
    /// Optional methane diffusivity override (`[m^2/s]`).
    pub diffusivity_m2_s: Option<f64>,
    /// Optional Henry's law solubility constant override (`[mol/(m^3*Pa)]`).
    pub henry_mol_m3_pa: Option<f64>,
    /// Optional operating pressure override in pascals (`[Pa]`).
    pub pressure_pa: Option<f64>,
    /// Optional ionic conductivity override (`[S/m]`).
    pub conductivity_s_m: Option<f64>,
    /// Optional molar methane feed rate override (`[mol/s]`).
    pub ch4_feed_mol_s: Option<f64>,
    /// Optional gas-diffusion electrode roughness factor override.
    pub gde_roughness_factor: Option<f64>,
    /// Optional mass-transfer boundary layer thickness override (`[m]`).
    pub boundary_layer_m: Option<f64>,
}

impl Default for CoupledElectrochemicalConditions {
    fn default() -> Self {
        Self {
            e_act_ev: 0.55,
            temperature_k: 823.15,
            applied_potential_v: None,
            electrode_area_m2: None,
            electrolyte_thickness_m: 5.0e-4,
            diffusivity_m2_s: None,
            henry_mol_m3_pa: None,
            pressure_pa: None,
            conductivity_s_m: None,
            ch4_feed_mol_s: None,
            gde_roughness_factor: None,
            boundary_layer_m: None,
        }
    }
}

/// Coupled electrochemical screening metrics returned by [`coupled_electrochemical_operating_point`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledElectrochemicalResult {
    /// Execution status indicator (e.g., `"complete"`).
    pub status: String,
    /// Inferred electrolyte phase (`"aqueous"` or `"molten"`).
    pub electrolyte_phase: String,
    /// Fractional methane conversion in `[0, 1]`.
    #[serde(rename = "CH4_conversion")]
    pub ch4_conversion: f64,
    /// Molar selectivity toward hydrogen in `[0, 1]`.
    #[serde(rename = "H2_selectivity")]
    pub h2_selectivity: f64,
    /// Faradaic efficiency toward hydrogen in `[0, 1]`.
    #[serde(rename = "faradaic_efficiency_H2")]
    pub faradaic_efficiency_h2: f64,
    /// Anode activation overpotential in volts (`[V]`).
    #[serde(rename = "anode_overpotential_V")]
    pub anode_overpotential_v: f64,
    /// Dissolved methane concentration at the anode surface (`[mol/m^3]`).
    pub anode_surface_ch4_mol_m3: f64,
    /// Cathode overpotential in volts (`[V]`).
    #[serde(rename = "cathode_overpotential_V")]
    pub cathode_overpotential_v: f64,
    /// Operating current density in `[A/cm^2]`.
    #[serde(rename = "current_density_A_cm2")]
    pub current_density_a_cm2: f64,
    /// Total cell voltage including ohmic and concentration losses (`[V]`).
    #[serde(rename = "cell_voltage_V")]
    pub cell_voltage_v: f64,
    /// Electrical power density in `[W/cm^2]`.
    #[serde(rename = "electrical_power_density_W_cm2")]
    pub electrical_power_density_w_cm2: f64,
    /// Specific electrical energy consumption per kilogram of hydrogen (`[kWh/kg_H2]`).
    #[serde(rename = "specific_energy_kWh_kg_H2")]
    pub specific_energy_kwh_kg_h2: f64,
    /// Electrolyte ohmic voltage drop in volts (`[V]`).
    #[serde(rename = "ohmic_drop_V")]
    pub ohmic_drop_v: f64,
}

/// Evaluate a coupled electrochemical methane-conversion screening operating point.
pub fn coupled_electrochemical_operating_point(
    cond: CoupledElectrochemicalConditions,
) -> CoupledElectrochemicalResult {
    let t_eff = cond.temperature_k.max(300.0);
    let is_aqueous = t_eff < 647.096;

    let v_cell = cond
        .applied_potential_v
        .unwrap_or(if is_aqueous { 0.85 } else { 0.65 });
    let area_val = cond
        .electrode_area_m2
        .unwrap_or(if is_aqueous { 1.0 } else { 1.8 });
    let delta_val = cond.electrolyte_thickness_m;
    let d_val = cond
        .diffusivity_m2_s
        .unwrap_or(if is_aqueous { 1.5e-9 } else { 5.0e-9 });
    let henry_val = cond
        .henry_mol_m3_pa
        .unwrap_or(if is_aqueous { 1.4e-5 } else { 1.35e-6 });
    let p_val = cond
        .pressure_pa
        .unwrap_or(if is_aqueous { 253_312.5 } else { 101_325.0 });
    let sigma_val = cond
        .conductivity_s_m
        .unwrap_or(if is_aqueous { 20.0 } else { 150.0 });
    let feed_val = cond
        .ch4_feed_mol_s
        .unwrap_or(if is_aqueous { 1.24669e-5 } else { 6.23346e-6 });
    let roughness_val = cond
        .gde_roughness_factor
        .unwrap_or(if is_aqueous { 0.35 } else { 1.0 });
    let bl_val = cond.boundary_layer_m.unwrap_or(delta_val);

    let n_electrons = 4_u32;
    let n_e_f = n_electrons as f64;
    let c_bulk = henry_val * p_val;
    let i_lim_a_m2 = n_e_f * FARADAY_C_MOL * d_val * c_bulk / bl_val.max(1e-9);
    let e_a_eq = turquoise_reversible_voltage_v(t_eff, n_electrons).max(0.0);
    let eta_a = (v_cell - e_a_eq).max(0.0);
    let bv_drive = (1.0 - (-eta_a / (K_B_EV_K * t_eff)).exp()).max(0.0);
    let r_kinet = roughness_val
        * 6.5e-4
        * (-(cond.e_act_ev - 0.35 * eta_a).max(0.05) / (K_B_EV_K * t_eff)).exp()
        * bv_drive;
    let i_kinet_a_m2 = n_e_f * FARADAY_C_MOL * r_kinet * c_bulk;
    let i_anode_a_m2 = (i_kinet_a_m2 * i_lim_a_m2) / (i_kinet_a_m2 + i_lim_a_m2).max(1e-15);
    let c_surface = (c_bulk * (1.0 - i_anode_a_m2 / i_lim_a_m2.max(1e-15))).max(0.0);
    let ntu_ec = (i_anode_a_m2 * area_val) / (n_e_f * FARADAY_C_MOL * feed_val).max(1e-15);
    let conversion = (1.0 - (-ntu_ec).exp()).clamp(0.0, 0.98);
    let j_a_cm2 = i_anode_a_m2 / 1.0e4;
    let ohmic_drop_v = i_anode_a_m2 * delta_val / sigma_val.max(1e-6);
    let eta_conc_v =
        -(K_B_EV_K * t_eff) * (1.0 - i_anode_a_m2 / i_lim_a_m2.max(1e-15)).max(1e-4).ln();
    let cathode_eta_v: f64 = -0.00825;
    let v_total = v_cell + ohmic_drop_v + eta_conc_v + cathode_eta_v.abs();
    let spec_energy = v_total * 4.0 * FARADAY_C_MOL / (3.6e6 * MOLAR_MASS_2H2_KG_MOL);

    CoupledElectrochemicalResult {
        status: "complete".to_owned(),
        electrolyte_phase: if is_aqueous { "aqueous" } else { "molten" }.to_owned(),
        ch4_conversion: conversion,
        h2_selectivity: 1.0,
        faradaic_efficiency_h2: 1.0,
        anode_overpotential_v: eta_a,
        anode_surface_ch4_mol_m3: c_surface,
        cathode_overpotential_v: cathode_eta_v,
        current_density_a_cm2: j_a_cm2,
        cell_voltage_v: v_total,
        electrical_power_density_w_cm2: v_total * j_a_cm2,
        specific_energy_kwh_kg_h2: spec_energy,
        ohmic_drop_v,
    }
}
