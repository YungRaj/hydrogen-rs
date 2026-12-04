//! End-to-end pure-Rust pipeline stage orchestration (screening -> reactor -> TEA -> PEMFC).

use crate::economics::tea::{estimate_scenario_range, TEAOptions, TEAScenarioRangeResult};
use crate::electrochemistry::native_models::{
    coupled_electrochemical_operating_point, coupled_ntec_operating_point,
    CoupledElectrochemicalConditions, CoupledNtecConditions,
};
use crate::fuel_cell::stack::{
    couple_reactor_to_pemfc_stack, CoupledReactorInput, CoupledReactorPEMFCResult,
    CouplingOptions,
};
use crate::reactors::equilibrium::equilibrium_ch4_conversion_tp;
use crate::reactors::feedstocks::{feedstock_equilibrium_conversion, resolve_feedstock};
use crate::reactors::modes::{reactor_temperatures_for_mode, resolve_pathway_mode};
use crate::screening::ood::{compute_model_confidence, confidence_penalty};
use crate::search::indexed_space::candidate_at;
use crate::search::scope::{
    phase_stable_at_application_t, ScopeResult, APPLICATION_PYROLYSIS,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone)]
pub struct PipelineRunConfig {
    pub global_index: u64,
    pub mode: String,
    pub feedstock: String,
    pub temperature_k: Option<f64>,
    pub pressure_pa: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineStageSummary {
    pub global_index: u64,
    pub mode: String,
    pub feedstock: String,
    pub temperature_k: f64,
    pub material_class: String,
    pub scope: ScopeResult,
    pub ood_confidence: f64,
    pub ood_penalty: f64,
    pub equilibrium_conversion: f64,
    pub tea_range: TEAScenarioRangeResult,
    pub coupled_pemfc: Option<CoupledReactorPEMFCResult>,
}

#[derive(Debug, Error)]
pub enum OrchestrationError {
    #[error(transparent)]
    IndexedSpace(#[from] crate::search::indexed_space::IndexedSpaceError),
    #[error(transparent)]
    Mode(#[from] crate::reactors::modes::ModeError),
    #[error(transparent)]
    Feedstock(#[from] crate::reactors::feedstocks::FeedstockError),
    #[error(transparent)]
    Equilibrium(#[from] crate::reactors::equilibrium::EquilibriumError),
    #[error(transparent)]
    Tea(#[from] crate::economics::tea::TEAError),
    #[error(transparent)]
    Stack(#[from] crate::fuel_cell::stack::StackError),
    #[error(transparent)]
    Native(#[from] crate::electrochemistry::native_models::NativeModelError),
}

pub fn run_candidate_pipeline(
    cfg: &PipelineRunConfig,
) -> Result<PipelineStageSummary, OrchestrationError> {
    let genome = candidate_at(cfg.global_index)?;
    let material_class = genome
        .first()
        .map(|g| g.as_str_lossy())
        .unwrap_or_else(|| "unknown".to_owned());

    let mode_spec = resolve_pathway_mode(Some(&cfg.mode))?;
    let temps = reactor_temperatures_for_mode(Some(mode_spec.name.as_str()))?;
    let t_k = cfg.temperature_k.unwrap_or(temps[temps.len() / 2]);

    let scope = phase_stable_at_application_t(&genome, Some(t_k), APPLICATION_PYROLYSIS);

    let elem_strings: Vec<String> = genome.iter().skip(1).map(|g| g.as_str_lossy()).collect();
    let elem_refs: Vec<&str> = elem_strings.iter().map(String::as_str).collect();
    let ood_confidence = compute_model_confidence(&material_class, &elem_refs);
    let ood_penalty = confidence_penalty(ood_confidence);

    let feed_spec = resolve_feedstock(Some(&cfg.feedstock))?;
    let eq_conv = if feed_spec.formula.as_str() == "CH4" && (773.15..=1400.0).contains(&t_k) {
        equilibrium_ch4_conversion_tp(t_k, cfg.pressure_pa, 0.95)?
    } else {
        feedstock_equilibrium_conversion(t_k, cfg.pressure_pa, feed_spec, 0.95)
    };

    let conv = match mode_spec.name.as_str() {
        "ntec" => {
            let mut ntec_cond = CoupledNtecConditions::default();
            ntec_cond.temperature_k = t_k;
            ntec_cond.pressure_pa = cfg.pressure_pa;
            coupled_ntec_operating_point(ntec_cond)?.ch4_conversion
        }
        "electrochemical" => {
            let mut ec_cond = CoupledElectrochemicalConditions::default();
            ec_cond.temperature_k = t_k;
            ec_cond.pressure_pa = Some(cfg.pressure_pa);
            coupled_electrochemical_operating_point(ec_cond).ch4_conversion
        }
        _ => (eq_conv * 0.85).clamp(0.01, 0.99),
    };

    let tea_range = estimate_scenario_range(
        conv,
        TEAOptions {
            temperature_k: Some(t_k),
            feedstock: Some(feed_spec.formula.as_str()),
            ..Default::default()
        },
    )?;

    let coupled_pemfc = Some(couple_reactor_to_pemfc_stack(
        &CoupledReactorInput {
            feedstock: Some(feed_spec.formula.as_str().to_owned()),
            reactor_type: Some(mode_spec.reactor_types[0].as_str().to_owned()),
            champion_catalyst: Some(format!("{material_class}#{}", cfg.global_index)),
            catalyst_name: None,
            dft_calibrated_single_pass_ch4_conversion: None,
            single_pass_feedstock_conversion: Some(conv),
            single_pass_ch4_conversion: Some(conv),
            ch4_conversion: Some(conv),
            h2_selectivity: Some(0.98),
            c2_carbon_selectivity: Some(0.02),
            solid_c_selectivity: Some(0.98),
            exit_x_h2: None,
            exit_x_co: None,
            exit_x_c2h4: None,
            t_k: Some(t_k),
            specific_energy_kwh_kg_h2: None,
            dft_calibrated_energy_input_kwh_kg_h2_base: None,
            ergun_delta_p_bar: Some(0.5),
            dft_calibrated_tea_base_h2_usd_kg: None,
            dft_calibrated_tea_optimistic_h2_usd_kg: None,
        },
        CouplingOptions::default(),
    )?);

    Ok(PipelineStageSummary {
        global_index: cfg.global_index,
        mode: mode_spec.name.as_str().to_owned(),
        feedstock: feed_spec.formula.as_str().to_owned(),
        temperature_k: t_k,
        material_class,
        scope,
        ood_confidence,
        ood_penalty,
        equilibrium_conversion: eq_conv,
        tea_range,
        coupled_pemfc,
    })
}
