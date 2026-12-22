//! Transparent scenario-level screening TEA for turquoise hydrogen.

use crate::data_models::core::FeedstockName;
use crate::reactors::feedstocks::{
    feedstock_reaction_enthalpy_kj_mol, feedstock_spec, resolve_feedstock, FeedstockError,
    DEFAULT_FEEDSTOCK,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Stoichiometric mass of methane consumed per kilogram of hydrogen produced (`kg CH4 / kg H2`).
pub const KG_CH4_PER_KG_H2: f64 = 16.043 / (2.0 * 2.016);
/// Stoichiometric lower-heating-value energy of methane per kilogram of hydrogen (`MMBtu / kg H2`).
pub const MMBTU_CH4_PER_KG_H2: f64 = KG_CH4_PER_KG_H2 * 55.5 / 1055.06;
/// Default pressure-swing adsorption (PSA) unreacted feedstock recovery fraction.
pub const PSA_FEEDSTOCK_RECOVERY: f64 = 0.96;
/// Fractional energy penalty factor applied per unit recycle ratio.
pub const RECYCLE_ENERGY_FRACTION: f64 = 0.25;
/// Fractional capital expenditure scaling factor applied per unit recycle ratio.
pub const RECYCLE_CAPEX_SCALING: f64 = 0.12;
/// Lower heating value of hydrogen (`kWh / kg H2`).
pub const LHV_H2_KWH_PER_KG: f64 = 33.33;

/// Economic and energy input assumptions for a screening TEA scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TEAAssumptions {
    /// Natural gas feedstock price (`USD / MMBtu`).
    pub natural_gas_usd_mmbtu: f64,
    /// Grid or process electricity price (`USD / kWh`).
    pub electricity_usd_kwh: f64,
    /// Baseline process energy requirement (`kWh / kg H2`).
    pub base_energy_kwh_kg_h2: f64,
    /// Baseline annualized capital cost contribution (`USD / kg H2`).
    pub capex_usd_kg_h2: f64,
    /// Solid carbon co-product credit basis (`USD / kg H2` at CH4 stoichiometry).
    pub carbon_value_usd_kg_h2: f64,
    /// Identifier of the parameter source or scenario version.
    pub source_id: String,
}

/// Returns the screening TEA assumptions for `"optimistic"`, `"base"`, or `"conservative"` scenarios.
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

/// Screening-level hydrogen production cost estimate for a single TEA scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TEAScenarioEstimate {
    /// Scenario name (e.g. `"optimistic"`, `"base"`, `"conservative"`).
    pub scenario: String,
    /// Feedstock chemical identifier.
    pub feedstock: FeedstockName,
    /// Human-readable feedstock name.
    pub feedstock_name: String,
    /// Stoichiometric feedstock mass required per kilogram of hydrogen (`kg / kg H2`).
    pub kg_feed_per_kg_h2: f64,
    /// Stoichiometric solid carbon co-product mass per kilogram of hydrogen (`kg C / kg H2`).
    pub kg_c_per_kg_h2: f64,
    /// Gross levelized hydrogen production cost before carbon credit (`USD / kg H2`).
    pub gross_h2_cost_usd_kg: f64,
    /// Net levelized hydrogen production cost after carbon credit (`USD / kg H2`).
    pub h2_cost_usd_kg: f64,
    /// Single-pass feedstock conversion fraction in `(0, 1]`.
    pub conversion: f64,
    /// Unreacted feedstock recycle ratio `(1 - conversion) / conversion`.
    pub recycle_ratio: f64,
    /// Net overall feedstock utilization accounting for PSA recycle recovery.
    pub net_feedstock_utilization: f64,
    /// Effective PSA unreacted feedstock recovery fraction.
    pub psa_feedstock_recovery: f64,
    /// Legacy alias for net feedstock utilization (`net_feedstock_utilization`).
    pub net_ch4_utilization: f64,
    /// Legacy alias for PSA feedstock recovery (`psa_feedstock_recovery`).
    pub psa_ch4_recovery: f64,
    /// Effective solid carbon selectivity clamped to `[0, 1]`.
    pub solid_c_selectivity: f64,
    /// Carbon co-product revenue credit (`USD / kg H2`).
    pub carbon_credit_usd_kg_h2: f64,
    /// Total electrical/thermal energy input (`kWh / kg H2`).
    pub energy_input_kwh_kg_h2: f64,
    /// Recycle- and yield-adjusted capital cost contribution (`USD / kg H2`).
    pub effective_capex_usd_kg_h2: f64,
    /// Scenario assumptions used for this estimate.
    pub assumptions: TEAAssumptions,
    /// Epistemic evidence classification label.
    pub evidence_level: String,
}

/// Aggregated hydrogen cost estimates across all screening TEA scenarios.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TEAScenarioRangeResult {
    /// Map of scenario name to its individual TEA estimate.
    pub estimates: BTreeMap<String, TEAScenarioEstimate>,
    /// Minimum net hydrogen cost across scenarios (`USD / kg H2`).
    pub min_usd_kg: f64,
    /// Maximum net hydrogen cost across scenarios (`USD / kg H2`).
    pub max_usd_kg: f64,
    /// Epistemic evidence classification label.
    pub evidence_level: String,
}

/// Errors returned during screening TEA evaluation.
#[derive(Debug, Error, PartialEq)]
pub enum TEAError {
    /// Requested scenario name is not recognized.
    #[error("unknown TEA scenario: {0}")]
    UnknownScenario(String),
    /// Single-pass conversion is non-finite or outside `(0, 1]`.
    #[error("conversion must be in (0, 1]")]
    InvalidConversion,
    /// Feedstock lookup or validation failed.
    #[error(transparent)]
    Feedstock(#[from] FeedstockError),
}

/// Optional reactor and separation parameters for screening TEA calculations.
#[derive(Debug, Clone, Copy)]
pub struct TEAOptions<'a> {
    /// PSA recovery fraction for unreacted feedstock.
    pub psa_feedstock_recovery: f64,
    /// Optional reactor operating temperature in Kelvin (`[K]`).
    pub temperature_k: Option<f64>,
    /// Selectivity toward solid carbon co-product in `[0, 1]`.
    pub solid_c_selectivity: f64,
    /// Selectivity toward hydrogen product in `[0.05, 1]`.
    pub h2_selectivity: f64,
    /// Optional explicit specific energy input (`kWh / kg H2`).
    pub specific_energy_kwh_kg_h2: Option<f64>,
    /// Optional feedstock identifier (defaults to CH4 when `None`).
    pub feedstock: Option<&'a str>,
    /// Feedstock compression or reactor pressure drop (`bar`).
    pub compression_delta_p_bar: f64,
    /// Optional catalyst operating lifetime before regeneration/replacement (`[h]`).
    pub catalyst_lifetime_h: Option<f64>,
    /// Reference catalyst replacement cost (`USD / kg H2`) at a 2,000 h baseline lifetime.
    pub catalyst_replacement_usd_kg_h2_ref: f64,
    /// Optional reactor topology identifier (`"PFR"`, `"PBR"`, `"Fluidized"`, `"MMBCR"`).
    pub reactor_type: Option<&'a str>,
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
            catalyst_lifetime_h: None,
            catalyst_replacement_usd_kg_h2_ref: 0.15,
            reactor_type: None,
        }
    }
}

/// Approximate industrial bulk metal/element price (`USD / kg`) for fair catalyst material costing.
pub fn element_price_usd_kg(symbol: &str) -> f64 {
    match symbol {
        "C" | "N" | "O" | "H" | "S" | "P" | "Cl" | "F" => 2.0,
        "Fe" | "Al" | "Si" | "Ca" | "Mg" | "Na" | "K" | "Mn" => 3.0,
        "Zn" | "Pb" | "Ti" | "B" | "Ba" | "Sr" | "Cr" | "Cu" => 12.0,
        "Ni" | "Sn" | "Sb" | "Bi" | "Mo" | "W" | "V" | "Zr" | "Li" | "La" | "Ce" => 30.0,
        "Co" | "Nb" | "Cd" | "Se" | "Te" | "As" | "Y" | "Pr" | "Nd" | "Sm" | "Gd" => 65.0,
        "Ga" | "In" | "Ge" | "Ta" | "Hf" | "Rb" | "Cs" | "Eu" | "Dy" | "Er" | "Yb" => 450.0,
        "Ag" | "Re" => 900.0,
        "Sc" => 2_800.0,
        "Ru" => 15_000.0,
        "Pt" | "Pd" => 32_000.0,
        "Au" => 65_000.0,
        "Ir" | "Rh" | "Os" => 130_000.0,
        _ => 30.0,
    }
}

/// Reactor-topology CAPEX multiplier reflecting vessel internals, solids handling, and thermal integration.
pub fn reactor_capex_multiplier(reactor_type: Option<&str>) -> f64 {
    match reactor_type {
        Some("PFR") => 1.00,
        Some("PBR") => 1.10,
        Some("Fluidized") => 1.25,
        Some("MMBCR") => 1.35,
        Some("NTEC") => 1.20,
        Some("Electrochemical") => 1.30,
        _ => 1.00,
    }
}

/// Estimate fair 2,000 h reference catalyst replacement cost (`USD / kg H2`) from class loading,
/// element spot prices, and metal recyclability (bounded to `[0.04, 0.85]` so material cost informs
/// economics fairly without overwhelming kinetic/lifetime performance).
pub fn estimate_catalyst_replacement_ref_usd_kg_h2(
    material_class: &str,
    elements: &[&str],
) -> f64 {
    let mut unique: Vec<&str> = Vec::with_capacity(elements.len());
    for &s in elements {
        if !matches!(s, "None" | "none" | "") && !unique.contains(&s) {
            unique.push(s);
        }
    }
    let avg_price = if unique.is_empty() {
        5.0
    } else if material_class == "SAA" && unique.len() >= 2 {
        // Single-atom alloy: ~1 at% trace promoter in ~99 at% host (genome order: [trace, host]).
        0.01 * element_price_usd_kg(unique[0]) + 0.99 * element_price_usd_kg(unique[1])
    } else {
        unique.iter().map(|&s| element_price_usd_kg(s)).sum::<f64>() / (unique.len() as f64)
    };
    let (active_frac, unrecovered_frac) = match material_class {
        "SAC" | "DAC" | "SAA" => (0.015, 0.25),
        "MetalFreeCarbon" | "COF" | "MOF" => (0.05, 0.90),
        "SolidCatalyst" => (0.10, 0.35),
        "MoltenMetal" => (1.00, 0.05),
        "HEA" | "MAXPhase" | "Spinel" | "Perovskite" | "MXene" | "MetalHydride" => (0.35, 0.25),
        _ => (0.15, 0.35),
    };
    let effective_cat_usd_kg = 8.0 + avg_price * active_frac * unrecovered_frac;
    // Assume ~0.002 kg catalyst inventory consumed per kg H2 at 2,000 h baseline (WHSV ~ 5 h^-1)
    let raw_ref = 0.08 + 0.002 * effective_cat_usd_kg;
    raw_ref.clamp(0.04, 0.85)
}

/// Estimate catalyst operating lifetime `[h]` from material class, coking index `ΔE_C - 2ΔE_H` `[eV]`,
/// operating temperature `[K]`, and optional host melting point `[K]` (Tammann sintering check).
pub fn estimate_catalyst_lifetime_hours(
    material_class: &str,
    coking_index_ev: f64,
    temperature_k: f64,
    host_melt_k: Option<f64>,
) -> f64 {
    let base_h = match material_class {
        "MoltenMetal" => 8000.0,
        "HEA" | "SAA" => 4000.0,
        "MAXPhase" | "Spinel" | "Perovskite" => 2200.0,
        "MetalFreeCarbon" | "COF" | "MOF" => 2500.0,
        "SolidCatalyst" => 1500.0,
        "SAC" | "DAC" | "MXene" | "MetalHydride" => 1200.0,
        _ => 1500.0,
    };
    let coking_factor = if material_class == "MoltenMetal" {
        1.0
    } else if !coking_index_ev.is_finite() {
        0.5
    } else if coking_index_ev < 0.0 {
        (coking_index_ev * 1.2).exp().clamp(0.05, 1.0)
    } else {
        (1.0 + 0.15 * coking_index_ev).min(1.5)
    };
    let sintering_factor = if material_class == "MoltenMetal" {
        1.0
    } else if let Some(tm) = host_melt_k.filter(|&t| t.is_finite() && t > 0.0) {
        let ratio = if temperature_k.is_finite() {
            (temperature_k / tm).max(0.0)
        } else {
            1.0
        };
        if ratio >= 1.0 {
            return 0.0;
        } else if ratio > 0.55 {
            1.0 / (1.0 + 4.0 * (ratio - 0.55).powi(2))
        } else {
            1.0
        }
    } else {
        1.0
    };
    (base_h * coking_factor * sintering_factor).clamp(25.0, 20_000.0)
}

fn round_n(v: f64, decimals: i32) -> f64 {
    let factor = 10.0_f64.powi(decimals);
    (v * factor).round() / factor
}

/// Estimates screening-level levelized hydrogen production cost for a single scenario.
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

    let finite_or = |v: f64, fallback: f64| if v.is_finite() { v } else { fallback };
    let r_psa = finite_or(opts.psa_feedstock_recovery, 0.90).clamp(0.0, 0.999);
    let s_c = finite_or(opts.solid_c_selectivity, 1.0).clamp(0.0, 1.0);
    let s_h2 = finite_or(opts.h2_selectivity, 1.0).clamp(0.05, 1.0);
    let h2_yield_scale = 1.0 / s_h2;
    let recycle_ratio = r_psa * (1.0 - conversion) / conversion;
    let net_feedstock_utilization = conversion / (1.0 - r_psa * (1.0 - conversion)).max(1e-6);

    let dh_min_kwh_kg_h2 = (spec.dh_rxn_298_kj_mol_h2() / 2.016e-3 / 3600.0).max(0.0);
    let mut base_energy = assumptions.base_energy_kwh_kg_h2;
    if let Some(se) = opts.specific_energy_kwh_kg_h2.filter(|&v| v.is_finite() && v > 0.0) {
        base_energy = se;
    } else if let Some(t_k) = opts.temperature_k.filter(|&t| t.is_finite() && t > 298.15) {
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
    let dp_bar = finite_or(opts.compression_delta_p_bar, 0.0).max(0.0);
    if dp_bar > 0.0 {
        let mol_feed_per_kg_h2 =
            (1.0 / (0.002016 * spec.nu_h2().max(0.5))) * (h2_yield_scale / conversion.max(0.05));
        let comp_kwh =
            (mol_feed_per_kg_h2 * 8.314462618 * 300.0 * dp_bar.ln_1p()) / (0.72 * 3.6e6);
        energy += comp_kwh;
    }

    let reactor_mult = reactor_capex_multiplier(opts.reactor_type);
    let mut effective_capex = assumptions.capex_usd_kg_h2
        * reactor_mult
        * (1.0 + RECYCLE_CAPEX_SCALING * recycle_ratio)
        * h2_yield_scale;
    if let Some(life_h) = opts.catalyst_lifetime_h.filter(|&h| h.is_finite() && h >= 0.0) {
        let ref_cost = finite_or(opts.catalyst_replacement_usd_kg_h2_ref, 0.15).max(0.0);
        effective_capex += ref_cost * (2000.0 / life_h.max(25.0));
    }

    let (mmbtu_feed_per_kg_h2, price_mult, c_mass_ratio) = if spec.formula == DEFAULT_FEEDSTOCK {
        (MMBTU_CH4_PER_KG_H2, 1.0, 1.0)
    } else {
        (
            spec.kg_feed_per_kg_h2() * spec.hhv_mj_kg / 1055.06,
            spec.base_price_usd_mmbtu_multiplier,
            spec.kg_c_per_kg_h2() / ch4_ref.kg_c_per_kg_h2(),
        )
    };

    let carbon_credit = assumptions.carbon_value_usd_kg_h2 * c_mass_ratio * s_c * h2_yield_scale;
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

/// Evaluates hydrogen cost across `"optimistic"`, `"base"`, and `"conservative"` scenarios.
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
    let mut min_usd_kg = f64::INFINITY;
    let mut max_usd_kg = f64::NEG_INFINITY;
    for v in estimates.values().map(|x| x.h2_cost_usd_kg).filter(|v| v.is_finite()) {
        if v < min_usd_kg {
            min_usd_kg = v;
        }
        if v > max_usd_kg {
            max_usd_kg = v;
        }
    }
    if !min_usd_kg.is_finite() || !max_usd_kg.is_finite() {
        min_usd_kg = 0.0;
        max_usd_kg = 0.0;
    }
    Ok(TEAScenarioRangeResult {
        estimates,
        min_usd_kg,
        max_usd_kg,
        evidence_level: "screening_sensitivity_range".to_owned(),
    })
}
