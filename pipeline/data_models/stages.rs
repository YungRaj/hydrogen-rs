//! Static shapes for values exchanged by the six orchestration stages.

use crate::data_models::discovery::{AdmissibilitySummary, EquilibriumSummary};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryState {
    pub pareto_size: usize,
    pub total_evaluated: u64,
    pub valid_count: u64,
    pub top_catalysts_count: usize,
    pub dft_resolution_count: usize,
    pub candidate_dispositions: BTreeMap<String, u64>,
    #[serde(default, rename = "best_E_act")]
    pub best_e_act: Option<f64>,
    #[serde(default)]
    pub search_strategy: Option<String>,
    #[serde(default)]
    pub admissibility: Option<AdmissibilitySummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorBatchState {
    #[serde(default)]
    pub n_simulations: usize,
    #[serde(default)]
    pub catalysts_attempted: usize,
    #[serde(default)]
    pub catalysts_simulated: usize,
    #[serde(default)]
    pub complete_sweeps: usize,
    #[serde(default)]
    pub partial_sweeps: usize,
    #[serde(default)]
    pub failed_sweeps: usize,
    #[serde(default)]
    pub equilibrium_check: Option<EquilibriumSummary>,
    #[serde(default)]
    pub best_conversion: Option<f64>,
    #[serde(default)]
    pub best_h2_cost_usd_kg: Option<f64>,
    #[serde(default)]
    pub skipped: bool,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DFTState {
    pub n_validated: usize,
    pub n_converged: usize,
    pub n_failed: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VQEState {
    pub n_vqe_runs: usize,
    #[serde(default)]
    pub candidates: Vec<String>,
    #[serde(default)]
    pub n_missing_hamiltonians: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FuelCellState {
    pub n_cathodes_screened: usize,
    pub n_valid: usize,
    #[serde(default)]
    pub n_pemfc_simulations: Option<usize>,
    #[serde(default, rename = "best_power_W_cm2")]
    pub best_power_w_cm2: Option<f64>,
    #[serde(default)]
    pub best_efficiency: Option<f64>,
    #[serde(default, rename = "best_overpotential_V")]
    pub best_overpotential_v: Option<f64>,
    #[serde(default, rename = "stack_net_kW")]
    pub stack_net_kw: Option<f64>,
    #[serde(default)]
    pub stack_efficiency: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportState {
    pub report_path: String,
}
