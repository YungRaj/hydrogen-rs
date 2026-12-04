//! Fuel Cell Stack-Level Scaling Model & Coupled Reactor-PSA-PEMFC Well-to-Power Model.

use crate::economics::tea::{estimate_scenario_range, TEAOptions, LHV_H2_KWH_PER_KG};
use crate::fuel_cell::pemfc::{
    simulate_pemfc, PEMFCConfig, PEMFCError, F_CONST, H2_LHV_J_MOL, LHV_VOLTAGE_V,
};
use crate::reactors::feedstocks::resolve_feedstock;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackConfig {
    pub n_cells: usize,
    pub active_area_cm2: f64,
    pub cell_voltage_v: f64,
    pub current_density_a_cm2: f64,
    pub mea_mass_g: f64,
    pub bipolar_plate_mass_g: f64,
    pub endplate_mass_g: f64,
    pub gasket_mass_g: f64,
    pub cell_pitch_mm: f64,
    pub pgm_loading_mg_cm2: f64,
    pub pgm_price_usd_g: f64,
    pub membrane_cost_usd_cm2: f64,
    pub compressor_efficiency: f64,
    pub compressor_pressure_ratio: f64,
    pub coolant_pump_power_w: f64,
    pub blower_power_w: f64,
    pub controller_power_w: f64,
    pub t_cell_k: f64,
    pub t_ambient_k: f64,
}

impl Default for StackConfig {
    fn default() -> Self {
        Self {
            n_cells: 300,
            active_area_cm2: 300.0,
            cell_voltage_v: 0.65,
            current_density_a_cm2: 1.5,
            mea_mass_g: 5.0,
            bipolar_plate_mass_g: 150.0,
            endplate_mass_g: 3000.0,
            gasket_mass_g: 3.0,
            cell_pitch_mm: 2.5,
            pgm_loading_mg_cm2: 0.1,
            pgm_price_usd_g: 31.0,
            membrane_cost_usd_cm2: 0.025,
            compressor_efficiency: 0.75,
            compressor_pressure_ratio: 1.5,
            coolant_pump_power_w: 200.0,
            blower_power_w: 150.0,
            controller_power_w: 50.0,
            t_cell_k: 353.15,
            t_ambient_k: 298.15,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackResult {
    pub n_cells: usize,
    #[serde(rename = "stack_voltage_V")]
    pub stack_voltage_v: f64,
    #[serde(rename = "stack_current_A")]
    pub stack_current_a: f64,
    #[serde(rename = "stack_power_kW")]
    pub stack_power_kw: f64,
    #[serde(rename = "net_power_kW")]
    pub net_power_kw: f64,
    #[serde(rename = "bop_power_kW")]
    pub bop_power_kw: f64,
    #[serde(rename = "heat_rejection_kW")]
    pub heat_rejection_kw: f64,
    pub radiator_area_m2: f64,
    pub stack_efficiency: f64,
    pub system_efficiency: f64,
    #[serde(rename = "H2_consumption_g_s")]
    pub h2_consumption_g_s: f64,
    pub stack_mass_kg: f64,
    pub total_mass_kg: f64,
    #[serde(rename = "stack_volume_L")]
    pub stack_volume_l: f64,
    #[serde(rename = "total_volume_L")]
    pub total_volume_l: f64,
    #[serde(rename = "gravimetric_W_kg")]
    pub gravimetric_w_kg: f64,
    #[serde(rename = "volumetric_W_L")]
    pub volumetric_w_l: f64,
    pub catalyst_cost_usd: f64,
    pub membrane_cost_usd: f64,
    pub total_cost_usd: f64,
    #[serde(rename = "cost_per_kW")]
    pub cost_per_kw: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledReactorInput {
    pub feedstock: Option<String>,
    pub reactor_type: Option<String>,
    pub champion_catalyst: Option<String>,
    pub catalyst_name: Option<String>,
    #[serde(rename = "dft_calibrated_single_pass_CH4_conversion")]
    pub dft_calibrated_single_pass_ch4_conversion: Option<f64>,
    pub single_pass_feedstock_conversion: Option<f64>,
    #[serde(rename = "single_pass_CH4_conversion")]
    pub single_pass_ch4_conversion: Option<f64>,
    #[serde(rename = "CH4_conversion")]
    pub ch4_conversion: Option<f64>,
    #[serde(rename = "H2_selectivity")]
    pub h2_selectivity: Option<f64>,
    #[serde(rename = "C2_carbon_selectivity")]
    pub c2_carbon_selectivity: Option<f64>,
    #[serde(rename = "solid_C_selectivity")]
    pub solid_c_selectivity: Option<f64>,
    #[serde(rename = "exit_x_H2")]
    pub exit_x_h2: Option<f64>,
    #[serde(rename = "exit_x_CO")]
    pub exit_x_co: Option<f64>,
    #[serde(rename = "exit_x_C2H4")]
    pub exit_x_c2h4: Option<f64>,
    #[serde(rename = "T_K")]
    pub t_k: Option<f64>,
    #[serde(rename = "specific_energy_kWh_kg_H2")]
    pub specific_energy_kwh_kg_h2: Option<f64>,
    pub dft_calibrated_energy_input_kwh_kg_h2_base: Option<f64>,
    pub ergun_delta_p_bar: Option<f64>,
    pub dft_calibrated_tea_base_h2_usd_kg: Option<f64>,
    pub dft_calibrated_tea_optimistic_h2_usd_kg: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct CouplingOptions<'a> {
    pub cathode_catalyst: &'a str,
    pub orr_overpotential_v: f64,
    pub orr_tafel_slope_mv_dec: f64,
    pub cathode_loading_mg_cm2: f64,
    pub anode_loading_mg_cm2: f64,
    pub n_cells: usize,
    pub psa_h2_recovery: f64,
    pub psa_co_rejection: f64,
    pub psa_c2h4_rejection: f64,
    pub feedstock: Option<&'a str>,
}

impl Default for CouplingOptions<'_> {
    fn default() -> Self {
        Self {
            cathode_catalyst: "b5e764d896815bfcfca7",
            orr_overpotential_v: 0.2583,
            orr_tafel_slope_mv_dec: 78.0,
            cathode_loading_mg_cm2: 0.0,
            anode_loading_mg_cm2: 0.05,
            n_cells: 400,
            psa_h2_recovery: 0.90,
            psa_co_rejection: 0.99985,
            psa_c2h4_rejection: 0.9995,
            feedstock: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledReactorPEMFCResult {
    pub feedstock: String,
    pub reactor_type: String,
    pub catalyst_name: String,
    pub single_pass_conversion: f64,
    pub h2_selectivity: f64,
    pub h2_yield: f64,
    pub psa_h2_recovery: f64,
    pub post_psa_h2_purity: f64,
    pub post_psa_co_ppm: f64,
    pub post_psa_c2h4_ppm: f64,
    pub anode_hor_activity_retention: f64,
    pub cathode_catalyst: String,
    #[serde(rename = "cell_peak_power_W_cm2")]
    pub cell_peak_power_w_cm2: f64,
    #[serde(rename = "cell_rated_power_W_cm2")]
    pub cell_rated_power_w_cm2: Option<f64>,
    pub stack_cells: usize,
    #[serde(rename = "stack_net_power_kW")]
    pub stack_net_power_kw: f64,
    pub stack_system_efficiency: f64,
    pub well_to_hydrogen_lhv_efficiency: f64,
    pub well_to_power_lhv_efficiency: f64,
    pub lcoh_base_usd_kg: f64,
    pub lcoh_optimistic_usd_kg: f64,
    pub lcoe_fuel_usd_kwh_e: f64,
    pub lcoe_stack_capex_usd_kwh_e: f64,
    pub lcoe_total_usd_kwh_e: f64,
    pub lcoe_optimistic_total_usd_kwh_e: f64,
}

#[derive(Debug, Error)]
pub enum StackError {
    #[error(transparent)]
    Pemfc(#[from] PEMFCError),
    #[error(transparent)]
    Feedstock(#[from] crate::reactors::feedstocks::FeedstockError),
    #[error(transparent)]
    Tea(#[from] crate::economics::tea::TEAError),
}

fn round_n(v: f64, decimals: i32) -> f64 {
    let factor = 10.0_f64.powi(decimals);
    (v * factor).round() / factor
}

pub fn model_stack(config: &StackConfig) -> StackResult {
    let n_cells_f = config.n_cells as f64;
    let cell_current_a = config.current_density_a_cm2 * config.active_area_cm2;
    let cell_power_w = config.cell_voltage_v * cell_current_a;

    let stack_voltage_v = config.cell_voltage_v * n_cells_f;
    let stack_power_w = cell_power_w * n_cells_f;
    let stack_power_kw = stack_power_w / 1000.0;

    let e_thermo = 1.48;
    let heat_per_cell_w = (e_thermo - config.cell_voltage_v) * cell_current_a;
    let total_heat_w = heat_per_cell_w * n_cells_f;
    let total_heat_kw = total_heat_w / 1000.0;

    let delta_t = (config.t_cell_k - config.t_ambient_k).max(1.0);
    let radiator_area_m2 = total_heat_w / (50.0 * delta_t);

    let gamma_air = 1.4_f64;
    let cp_air = 1005.0_f64;
    let air_stoichiometry = 2.0_f64;
    let m_dot_o2 = cell_current_a * n_cells_f / (4.0 * F_CONST) * 32e-3;
    let m_dot_air = (m_dot_o2 / 0.233) * air_stoichiometry;

    let pr = config.compressor_pressure_ratio;
    let t_in = config.t_ambient_k;
    let compressor_power_w = m_dot_air * cp_air * t_in / config.compressor_efficiency
        * (pr.powf((gamma_air - 1.0) / gamma_air) - 1.0);

    let bop_power_w = compressor_power_w
        + config.coolant_pump_power_w
        + config.blower_power_w
        + config.controller_power_w;
    let bop_power_kw = bop_power_w / 1000.0;

    let net_power_w = stack_power_w - bop_power_w;
    let net_power_kw = net_power_w / 1000.0;

    let h2_consumed_mol_s = cell_current_a * n_cells_f / (2.0 * F_CONST);
    let h2_energy_input_w = h2_consumed_mol_s * H2_LHV_J_MOL;
    let system_efficiency = if h2_energy_input_w > 0.0 {
        net_power_w / h2_energy_input_w
    } else {
        0.0
    };
    let stack_efficiency = config.cell_voltage_v / LHV_VOLTAGE_V;

    let mea_total_kg = config.mea_mass_g * n_cells_f / 1000.0;
    let plate_total_kg = config.bipolar_plate_mass_g * n_cells_f / 1000.0;
    let endplate_kg = config.endplate_mass_g / 1000.0;
    let gasket_kg = config.gasket_mass_g * n_cells_f / 1000.0;
    let stack_mass_kg = mea_total_kg + plate_total_kg + endplate_kg + gasket_kg;
    let bop_mass_kg = stack_mass_kg * 0.4;
    let total_mass_kg = stack_mass_kg + bop_mass_kg;

    let stack_length_m = config.cell_pitch_mm * 1e-3 * n_cells_f + 0.05;
    let stack_cross_section_m2 = config.active_area_cm2 * 1e-4 * 1.3;
    let stack_volume_l = stack_length_m * stack_cross_section_m2 * 1000.0;
    let total_volume_l = stack_volume_l * 1.5;

    let gravimetric_w_kg = if total_mass_kg > 0.0 {
        net_power_w / total_mass_kg
    } else {
        0.0
    };
    let volumetric_w_l = if total_volume_l > 0.0 {
        net_power_w / total_volume_l
    } else {
        0.0
    };

    let pgm_mass_g = config.pgm_loading_mg_cm2 * config.active_area_cm2 * n_cells_f / 1000.0;
    let catalyst_cost_usd = pgm_mass_g * config.pgm_price_usd_g;
    let membrane_cost_usd = config.membrane_cost_usd_cm2 * config.active_area_cm2 * n_cells_f;
    let plate_cost_usd = n_cells_f * 5.0;
    let assembly_cost_usd = n_cells_f * 1.0;
    let bop_cost_usd = 500.0 + bop_power_kw * 100.0;

    let total_cost_usd =
        catalyst_cost_usd + membrane_cost_usd + plate_cost_usd + assembly_cost_usd + bop_cost_usd;
    let cost_per_kw = if net_power_kw > 0.0 {
        total_cost_usd / net_power_kw
    } else {
        f64::INFINITY
    };

    StackResult {
        n_cells: config.n_cells,
        stack_voltage_v,
        stack_current_a: cell_current_a,
        stack_power_kw,
        net_power_kw,
        bop_power_kw,
        heat_rejection_kw: total_heat_kw,
        radiator_area_m2,
        stack_efficiency,
        system_efficiency,
        h2_consumption_g_s: h2_consumed_mol_s * 2.016,
        stack_mass_kg,
        total_mass_kg,
        stack_volume_l,
        total_volume_l,
        gravimetric_w_kg,
        volumetric_w_l,
        catalyst_cost_usd,
        membrane_cost_usd,
        total_cost_usd,
        cost_per_kw,
    }
}

pub fn couple_reactor_to_pemfc_stack(
    reactor_result: &CoupledReactorInput,
    opts: CouplingOptions<'_>,
) -> Result<CoupledReactorPEMFCResult, StackError> {
    let feed_key = opts
        .feedstock
        .or(reactor_result.feedstock.as_deref())
        .unwrap_or("CH4");
    let spec = resolve_feedstock(Some(feed_key))?;
    let rtype = reactor_result
        .reactor_type
        .as_deref()
        .unwrap_or("PFR")
        .to_owned();
    let cat_name = reactor_result
        .champion_catalyst
        .as_deref()
        .or(reactor_result.catalyst_name.as_deref())
        .unwrap_or("unknown")
        .to_owned();

    let raw_x = reactor_result
        .dft_calibrated_single_pass_ch4_conversion
        .or(reactor_result.single_pass_feedstock_conversion)
        .or(reactor_result.single_pass_ch4_conversion)
        .or(reactor_result.ch4_conversion);
    let x_pass = match raw_x {
        Some(v) if v.is_finite() && v > 0.0 => v.clamp(1e-4, 0.9999),
        _ => 0.50,
    };

    let h2_sel = match reactor_result.h2_selectivity {
        Some(v) if v.is_finite() => v.clamp(0.01, 1.0),
        _ => 1.0,
    };
    let c2_sel = match reactor_result.c2_carbon_selectivity {
        Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
        _ => (1.0 - reactor_result.solid_c_selectivity.unwrap_or(1.0)).max(0.0),
    };
    let solid_c_sel = (1.0 - c2_sel).max(0.0);
    let h2_yield = x_pass * h2_sel;

    let total_moles_out = (1.0 + (spec.nu_h2() + spec.nu_co() - 1.0) * 0.95 * x_pass).max(1e-6);
    let x_h2_out = match reactor_result.exit_x_h2 {
        Some(v) if v > 1e-6 => v,
        _ => ((spec.nu_h2() * 0.95 * x_pass * h2_sel) / total_moles_out).max(1e-4),
    };
    let x_co_out = match reactor_result.exit_x_co {
        Some(v) if v >= 0.0 => v,
        _ => (spec.nu_co() * 0.95 * x_pass) / total_moles_out,
    };
    let x_c2h4_out = match reactor_result.exit_x_c2h4 {
        Some(v) if v >= 0.0 => v,
        _ => (0.65 * 0.5 * spec.nu_c() * 0.95 * x_pass * c2_sel) / total_moles_out,
    };

    let co_to_h2_raw = x_co_out / x_h2_out.max(1e-6);
    let c2h4_to_h2_raw = x_c2h4_out / x_h2_out.max(1e-6);

    let co_rej = opts.psa_co_rejection.clamp(0.90, 0.99999);
    let c2h4_rej = opts.psa_c2h4_rejection.clamp(0.90, 0.99999);
    let h2_rec = opts.psa_h2_recovery.clamp(0.50, 0.99);

    let post_psa_co_ppm = (co_to_h2_raw * (1.0 - co_rej) / h2_rec) * 1e6;
    let post_psa_c2h4_ppm = (c2h4_to_h2_raw * (1.0 - c2h4_rej) / h2_rec) * 1e6;
    let post_psa_h2_purity =
        (1.0 - 30e-6 - (post_psa_co_ppm + post_psa_c2h4_ppm) * 1e-6).clamp(0.05, 0.99999);
    let effective_co_ppm = post_psa_co_ppm + 0.15 * post_psa_c2h4_ppm;

    let cell_res = simulate_pemfc(&PEMFCConfig {
        t_k: 353.15,
        membrane_name: "AquivionE87".to_owned(),
        membrane_thickness_m: 30e-6,
        membrane_conductivity_s_m: 14.0,
        cathode_catalyst: opts.cathode_catalyst.to_owned(),
        cathode_loading_mg_cm2: opts.cathode_loading_mg_cm2,
        anode_loading_mg_cm2: opts.anode_loading_mg_cm2,
        orr_overpotential_v: opts.orr_overpotential_v,
        orr_tafel_slope_mv_dec: opts.orr_tafel_slope_mv_dec,
        hydrogen_purity: post_psa_h2_purity,
        co_ppm: effective_co_ppm,
        i_max_a_cm2: 4.0,
        ..Default::default()
    })?;

    let stack_res = model_stack(&StackConfig {
        n_cells: opts.n_cells,
        cell_voltage_v: cell_res.peak_voltage_v,
        current_density_a_cm2: cell_res.peak_current_a_cm2,
        pgm_loading_mg_cm2: opts.cathode_loading_mg_cm2 + opts.anode_loading_mg_cm2,
        membrane_cost_usd_cm2: 0.025,
        ..Default::default()
    });

    let t_k = reactor_result.t_k.filter(|&t| t > 298.15);
    let spec_e = reactor_result
        .specific_energy_kwh_kg_h2
        .or(reactor_result.dft_calibrated_energy_input_kwh_kg_h2_base)
        .filter(|&e| e > 0.0 && e < 1e6);
    let dp_bar = reactor_result
        .ergun_delta_p_bar
        .filter(|&dp| dp > 0.0)
        .unwrap_or(0.0);

    let tea_range = estimate_scenario_range(
        x_pass,
        TEAOptions {
            temperature_k: t_k,
            solid_c_selectivity: solid_c_sel,
            h2_selectivity: h2_sel,
            specific_energy_kwh_kg_h2: spec_e,
            feedstock: Some(spec.formula.as_str()),
            compression_delta_p_bar: dp_bar,
            ..Default::default()
        },
    )?;

    let lcoh_base = reactor_result
        .dft_calibrated_tea_base_h2_usd_kg
        .filter(|&v| spec.formula == crate::reactors::feedstocks::DEFAULT_FEEDSTOCK && v > 0.0)
        .unwrap_or(tea_range.estimates["base"].h2_cost_usd_kg);
    let lcoh_opt = reactor_result
        .dft_calibrated_tea_optimistic_h2_usd_kg
        .filter(|&v| spec.formula == crate::reactors::feedstocks::DEFAULT_FEEDSTOCK && v > 0.0)
        .unwrap_or(tea_range.estimates["optimistic"].h2_cost_usd_kg);
    let energy_in_kwh_kg_h2 = tea_range.estimates["base"].energy_input_kwh_kg_h2;
    let net_util = tea_range.estimates["base"].net_feedstock_utilization;

    let feed_lhv_kwh_per_kg_h2 =
        (spec.kg_feed_per_kg_h2() / (net_util * h2_sel).max(1e-4)) * (0.91 * spec.hhv_mj_kg) / 3.6;
    let c_credit_energy_kwh = spec.kg_c_per_kg_h2() * solid_c_sel * (32.8 / 3.6);
    let net_well_to_h2_input_kwh = (feed_lhv_kwh_per_kg_h2 - c_credit_energy_kwh
        + energy_in_kwh_kg_h2)
        .max(LHV_H2_KWH_PER_KG * 1.05);
    let wth2_eff = ((LHV_H2_KWH_PER_KG * h2_rec) / net_well_to_h2_input_kwh).clamp(0.01, 0.95);
    let stack_sys_eff = stack_res.system_efficiency;
    let wtp_eff = wth2_eff * stack_sys_eff;

    let stack_capex_usd_kwh_e = stack_res.cost_per_kw / (40_000.0 * 0.85);
    let lcoe_fuel_base =
        (lcoh_base.max(0.01) / h2_rec.max(0.5)) / (LHV_H2_KWH_PER_KG * stack_sys_eff).max(1e-6);
    let lcoe_fuel_opt =
        (lcoh_opt.max(0.01) / h2_rec.max(0.5)) / (LHV_H2_KWH_PER_KG * stack_sys_eff).max(1e-6);

    Ok(CoupledReactorPEMFCResult {
        feedstock: spec.formula.as_str().to_owned(),
        reactor_type: rtype,
        catalyst_name: cat_name,
        single_pass_conversion: round_n(x_pass, 4),
        h2_selectivity: round_n(h2_sel, 4),
        h2_yield: round_n(h2_yield, 4),
        psa_h2_recovery: round_n(h2_rec, 4),
        post_psa_h2_purity: round_n(post_psa_h2_purity, 6),
        post_psa_co_ppm: round_n(post_psa_co_ppm, 3),
        post_psa_c2h4_ppm: round_n(post_psa_c2h4_ppm, 3),
        anode_hor_activity_retention: round_n(cell_res.hydrogen_impurity_factor, 4),
        cathode_catalyst: opts.cathode_catalyst.to_owned(),
        cell_peak_power_w_cm2: round_n(cell_res.peak_power_w_cm2, 4),
        cell_rated_power_w_cm2: cell_res.rated_power_w_cm2.map(|v| round_n(v, 4)),
        stack_cells: stack_res.n_cells,
        stack_net_power_kw: round_n(stack_res.net_power_kw, 2),
        stack_system_efficiency: round_n(stack_sys_eff, 4),
        well_to_hydrogen_lhv_efficiency: round_n(wth2_eff, 4),
        well_to_power_lhv_efficiency: round_n(wtp_eff, 4),
        lcoh_base_usd_kg: round_n(lcoh_base, 3),
        lcoh_optimistic_usd_kg: round_n(lcoh_opt, 3),
        lcoe_fuel_usd_kwh_e: round_n(lcoe_fuel_base, 4),
        lcoe_stack_capex_usd_kwh_e: round_n(stack_capex_usd_kwh_e, 4),
        lcoe_total_usd_kwh_e: round_n(lcoe_fuel_base + stack_capex_usd_kwh_e, 4),
        lcoe_optimistic_total_usd_kwh_e: round_n(lcoe_fuel_opt + stack_capex_usd_kwh_e, 4),
    })
}
