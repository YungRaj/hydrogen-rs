//! Static shapes for values exchanged by the six orchestration stages.

use crate::data_models::discovery::{AdmissibilitySummary, EquilibriumSummary};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Summary state emitted by the catalyst discovery stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryState {
    /// Number of candidates retained on the Pareto frontier.
    pub pareto_size: usize,
    /// Total number of candidate evaluations performed.
    pub total_evaluated: u64,
    /// Number of evaluated candidates passing admissibility constraints.
    pub valid_count: u64,
    /// Number of top-ranked catalysts selected for downstream stages.
    pub top_catalysts_count: usize,
    /// Number of candidates selected for DFT resolution.
    pub dft_resolution_count: usize,
    /// Counts of candidate disposition outcomes keyed by disposition label.
    pub candidate_dispositions: BTreeMap<String, u64>,
    /// Lowest activation barrier discovered, in `[eV]`.
    #[serde(default, rename = "best_E_act")]
    pub best_e_act: Option<f64>,
    /// Search strategy identifier used during discovery.
    #[serde(default)]
    pub search_strategy: Option<String>,
    /// Aggregate admissibility statistics across evaluated candidates.
    #[serde(default)]
    pub admissibility: Option<AdmissibilitySummary>,
}

/// Summary state emitted by the reactor batch simulation stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorBatchState {
    /// Total number of individual reactor simulations executed.
    #[serde(default)]
    pub n_simulations: usize,
    /// Number of catalysts attempted in reactor sweeps.
    #[serde(default)]
    pub catalysts_attempted: usize,
    /// Number of catalysts with completed simulations.
    #[serde(default)]
    pub catalysts_simulated: usize,
    /// Number of parameter sweeps that completed all points.
    #[serde(default)]
    pub complete_sweeps: usize,
    /// Number of parameter sweeps that completed partially.
    #[serde(default)]
    pub partial_sweeps: usize,
    /// Number of parameter sweeps that failed.
    #[serde(default)]
    pub failed_sweeps: usize,
    /// Optional thermodynamic equilibrium verification summary.
    #[serde(default)]
    pub equilibrium_check: Option<EquilibriumSummary>,
    /// Highest reactant conversion achieved in the batch.
    #[serde(default)]
    pub best_conversion: Option<f64>,
    /// Lowest levelized hydrogen cost achieved in `[USD/kg]`.
    #[serde(default)]
    pub best_h2_cost_usd_kg: Option<f64>,
    /// Whether the reactor batch stage was skipped.
    #[serde(default)]
    pub skipped: bool,
    /// Optional reason explaining why the stage was skipped or degraded.
    #[serde(default)]
    pub reason: Option<String>,
}

/// Summary state emitted by the DFT validation stage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DFTState {
    /// Number of candidates submitted for DFT validation.
    pub n_validated: usize,
    /// Number of DFT runs that converged.
    pub n_converged: usize,
    /// Number of DFT runs that failed or did not converge.
    pub n_failed: usize,
}

/// Summary state emitted by the VQE quantum validation stage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VQEState {
    /// Number of VQE runs executed.
    pub n_vqe_runs: usize,
    /// Candidate identifiers evaluated with VQE.
    #[serde(default)]
    pub candidates: Vec<String>,
    /// Number of candidates missing a specific Hamiltonian specification.
    #[serde(default)]
    pub n_missing_hamiltonians: usize,
}

/// Summary state emitted by the fuel-cell cathode screening and stack stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FuelCellState {
    /// Number of cathode catalysts screened.
    pub n_cathodes_screened: usize,
    /// Number of cathode candidates passing validation constraints.
    pub n_valid: usize,
    /// Optional count of PEMFC polarization simulations executed.
    #[serde(default)]
    pub n_pemfc_simulations: Option<usize>,
    /// Optional best peak power density in `[W/cm^2]`.
    #[serde(default, rename = "best_power_W_cm2")]
    pub best_power_w_cm2: Option<f64>,
    /// Optional best electrochemical efficiency achieved.
    #[serde(default)]
    pub best_efficiency: Option<f64>,
    /// Optional lowest ORR overpotential achieved in `[V]`.
    #[serde(default, rename = "best_overpotential_V")]
    pub best_overpotential_v: Option<f64>,
    /// Optional net fuel-cell stack power output in `[kW]`.
    #[serde(default, rename = "stack_net_kW")]
    pub stack_net_kw: Option<f64>,
    /// Optional overall fuel-cell stack efficiency.
    #[serde(default)]
    pub stack_efficiency: Option<f64>,
}

/// Summary state emitted by the final reporting stage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportState {
    /// Filesystem path to the generated pipeline report artifact.
    pub report_path: String,
}
