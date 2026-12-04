//! Transparent scenario-level screening TEA for turquoise hydrogen.

use crate::data_models::core::FeedstockName;
use crate::reactors::feedstocks::{
    feedstock_reaction_enthalpy_kj_mol, feedstock_spec, resolve_feedstock, FeedstockError,
    DEFAULT_FEEDSTOCK,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

pub const KG_CH4_PER_KG_H2: f64 = 16.043 / (2.0 * 2.016);
pub const MMBTU_CH4_PER_KG_H2: f64 = KG_CH4_PER_KG_H2 * 55.5 / 1055.06;
pub const PSA_FEEDSTOCK_RECOVERY: f64 = 0.96;
pub const RECYCLE_ENERGY_FRACTION: f64 = 0.25;
pub const RECYCLE_CAPEX_SCALING: f64 = 0.12;
pub const LHV_H2_KWH_PER_KG: f64 = 33.33;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TEAAssumptions {
    pub natural_gas_usd_mmbtu: f64,
    pub electricity_usd_kwh: f64,
    pub base_energy_kwh_kg_h2: f64,
    pub capex_usd_kg_h2: f64,
    pub carbon_value_usd_kg_h2: f64,
    pub source_id: String,
}

pub fn scenario_assumptions(scenario: &str) -> Option<TEAAssumptions> {
    match scenario {
        "optimistic" => Some(TEAAssumptions {
            natural_gas_usd_mmbtu: 2.50,
            electricity_usd_kwh: 0.035,
            base_energy_kwh_kg_h2: 7.0,
            capex_usd_kg_h2: 0.30,
            carbon_value_usd_kg_h2: 1.00,
            source_id: "screening-tea-v3:optimistic".to_owned(),
        }),
        "base" => Some(TEAAssumptions {
            natural_gas_usd_mmbtu: 3.50,
            electricity_usd_kwh: 0.060,
            base_energy_kwh_kg_h2: 8.5,
            capex_usd_kg_h2: 0.50,
            carbon_value_usd_kg_h2: 0.80,
            source_id: "screening-tea-v3:base".to_owned(),
        }),
        "conservative" => Some(TEAAssumptions {
            natural_gas_usd_mmbtu: 6.00,
            electricity_usd_kwh: 0.120,
            base_energy_kwh_kg_h2: 12.0,
            capex_usd_kg_h2: 1.20,
            carbon_value_usd_kg_h2: 0.20,
            source_id: "screening-tea-v3:conservative".to_owned(),
        }),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TEAScenarioEstimate {
    pub scenario: String,
    pub feedstock: FeedstockName,
    pub feedstock_name: String,
    pub kg_feed_per_kg_h2: f64,
    pub kg_c_per_kg_h2: f64,
    pub gross_h2_cost_usd_kg: f64,
    pub h2_cost_usd_kg: f64,
    pub conversion: f64,
    pub recycle_ratio: f64,
    pub net_feedstock_utilization: f64,
    pub psa_feedstock_recovery: f64,
    pub net_ch4_utilization: f64,
    pub psa_ch4_recovery: f64,
    pub solid_c_selectivity: f64,
    pub carbon_credit_usd_kg_h2: f64,
    pub energy_input_kwh_kg_h2: f64,
    pub effective_capex_usd_kg_h2: f64,
    pub assumptions: TEAAssumptions,
    pub evidence_level: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TEAScenarioRangeResult {
    pub estimates: BTreeMap<String, TEAScenarioEstimate>,
    pub min_usd_kg: f64,
    pub max_usd_kg: f64,
    pub evidence_level: String,
}

#[derive(Debug, Error, PartialEq)]
pub enum TEAError {
    #[error("unknown TEA scenario: {0}")]
    UnknownScenario(String),
    #[error("conversion must be in (0, 1]")]
    InvalidConversion,
    #[error(transparent)]
    Feedstock(#[from] FeedstockError),
}

#[derive(Debug, Clone, Copy)]
pub struct TEAOptions<'a> {
    pub psa_feedstock_recovery: f64,
    pub temperature_k: Option<f64>,
    pub solid_c_selectivity: f64,
    pub h2_selectivity: f64,
    pub specific_energy_kwh_kg_h2: Option<f64>,
    pub feedstock: Option<&'a str>,
    pub compression_delta_p_bar: f64,
}

impl Default for TEAOptions<'_> {
    fn default() -> Self {
        Self {
            psa_feedstock_recovery: PSA_FEEDSTOCK_RECOVERY,
            temperature_k: None,
            solid_c_selectivity: 1.0,
            h2_selectivity: 1.0,
            specific_energy_kwh_kg_h2: None,
            feedstock: None,
            compression_delta_p_bar: 0.0,
        }
    }
}

fn round_n(v: f64, decimals: i32) -> f64 {
    let factor = 10.0_f64.powi(decimals);
    (v * factor).round() / factor
}

pub fn estimate_hydrogen_cost(
    conversion: f64,
    scenario: &str,
    opts: TEAOptions<'_>,
) -> Result<TEAScenarioEstimate, TEAError> {
    let assumptions = scenario_assumptions(scenario)
        .ok_or_else(|| TEAError::UnknownScenario(scenario.to_owned()))?;
    if !conversion.is_finite() || conversion <= 0.0 || conversion > 1.0 {
        return Err(TEAError::InvalidConversion);
    }
    let spec = resolve_feedstock(opts.feedstock)?;
    let ch4_ref = feedstock_spec(DEFAULT_FEEDSTOCK);

    let r_psa = opts.psa_feedstock_recovery.clamp(0.0, 0.999);
    let s_c = opts.solid_c_selectivity.clamp(0.0, 1.0);
    let s_h2 = opts.h2_selectivity.clamp(0.05, 1.0);
    let h2_yield_scale = 1.0 / s_h2;
    let recycle_ratio = (1.0 - conversion) / conversion;
    let net_feedstock_utilization = conversion / (1.0 - r_psa * (1.0 - conversion)).max(1e-6);

    let dh_min_kwh_kg_h2 = (spec.dh_rxn_298_kj_mol_h2() / 2.016e-3 / 3600.0).max(0.0);
    let mut base_energy = assumptions.base_energy_kwh_kg_h2;
    if let Some(se) = opts.specific_energy_kwh_kg_h2.filter(|&v| v > 0.0) {
        base_energy = se;
    } else if let Some(t_k) = opts.temperature_k.filter(|&t| t > 298.15) {
        let dh_ref_ch4 = 74.85 + 0.0155 * (1073.15 - 298.15);
        let dh_t_feed = feedstock_reaction_enthalpy_kj_mol(t_k, spec);
        let dh_per_h2_ratio = (dh_t_feed / spec.nu_h2()) / (dh_ref_ch4 / ch4_ref.nu_h2()).max(1.0);
        let sensible_ratio = (t_k - 298.15).max(0.0) / (1073.15 - 298.15);
        let thermal_scale = 0.65 * dh_per_h2_ratio + 0.35 * sensible_ratio;
        base_energy = (base_energy * thermal_scale.max(0.5)).max(dh_min_kwh_kg_h2);
    } else if spec.formula != DEFAULT_FEEDSTOCK {
        let dh_per_h2_ratio = spec.dh_rxn_298_kj_mol_h2() / ch4_ref.dh_rxn_298_kj_mol_h2();
        base_energy = (base_energy * (0.65 * dh_per_h2_ratio + 0.35).max(0.5)).max(dh_min_kwh_kg_h2);
    }

    let mut energy = base_energy * (1.0 + RECYCLE_ENERGY_FRACTION * recycle_ratio) * h2_yield_scale;
    let dp_bar = opts.compression_delta_p_bar.max(0.0);
    if dp_bar > 0.0 {
        let mol_feed_per_kg_h2 =
            (1.0 / (0.002016 * spec.nu_h2().max(0.5))) * (h2_yield_scale / conversion.max(0.05));
        let comp_kwh =
            (mol_feed_per_kg_h2 * 8.314462618 * 300.0 * dp_bar.ln_1p()) / (0.72 * 3.6e6);
        energy += comp_kwh;
    }

    let effective_capex =
        assumptions.capex_usd_kg_h2 * (1.0 + RECYCLE_CAPEX_SCALING * recycle_ratio) * h2_yield_scale;

    let (mmbtu_feed_per_kg_h2, price_mult, c_mass_ratio) = if spec.formula == DEFAULT_FEEDSTOCK {
        (MMBTU_CH4_PER_KG_H2, 1.0, 1.0)
    } else {
        (
            spec.kg_feed_per_kg_h2() * spec.hhv_mj_kg / 1055.06,
            spec.base_price_usd_mmbtu_multiplier,
            spec.kg_c_per_kg_h2() / ch4_ref.kg_c_per_kg_h2(),
        )
    };

    let carbon_credit = assumptions.carbon_value_usd_kg_h2 * c_mass_ratio * s_c;
    let gross_cost = (assumptions.natural_gas_usd_mmbtu * price_mult)
        * (mmbtu_feed_per_kg_h2 * h2_yield_scale)
        / net_feedstock_utilization
        + energy * assumptions.electricity_usd_kwh
        + effective_capex;
    let cost = gross_cost - carbon_credit;

    Ok(TEAScenarioEstimate {
        scenario: scenario.to_owned(),
        feedstock: spec.formula,
        feedstock_name: spec.name.to_owned(),
        kg_feed_per_kg_h2: round_n(spec.kg_feed_per_kg_h2(), 4),
        kg_c_per_kg_h2: round_n(spec.kg_c_per_kg_h2(), 4),
        gross_h2_cost_usd_kg: round_n(gross_cost, 3),
        h2_cost_usd_kg: round_n(cost, 3),
        conversion,
        recycle_ratio: round_n(recycle_ratio, 4),
        net_feedstock_utilization: round_n(net_feedstock_utilization, 4),
        psa_feedstock_recovery: r_psa,
        net_ch4_utilization: round_n(net_feedstock_utilization, 4),
        psa_ch4_recovery: r_psa,
        solid_c_selectivity: round_n(s_c, 4),
        carbon_credit_usd_kg_h2: round_n(carbon_credit, 4),
        energy_input_kwh_kg_h2: energy,
        effective_capex_usd_kg_h2: round_n(effective_capex, 4),
        assumptions,
        evidence_level: "screening_scenario_not_measured_tea".to_owned(),
    })
}

pub fn estimate_scenario_range(
    conversion: f64,
    opts: TEAOptions<'_>,
) -> Result<TEAScenarioRangeResult, TEAError> {
    let mut estimates = BTreeMap::new();
    for name in ["optimistic", "base", "conservative"] {
        estimates.insert(
            name.to_owned(),
            estimate_hydrogen_cost(conversion, name, opts)?,
        );
    }
    let min_usd_kg = estimates
        .values()
        .map(|x| x.h2_cost_usd_kg)
        .fold(f64::INFINITY, f64::min);
    let max_usd_kg = estimates
        .values()
        .map(|x| x.h2_cost_usd_kg)
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(TEAScenarioRangeResult {
        estimates,
        min_usd_kg,
        max_usd_kg,
        evidence_level: "screening_sensitivity_range".to_owned(),
    })
}
