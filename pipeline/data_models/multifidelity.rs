//! Typed plans, queries, decisions, and summaries for multi-fidelity campaigns.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Campaign dataset partition for a designed case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CasePartition {
    /// Case assigned to surrogate model training.
    Training,
    /// Case held out for surrogate validation.
    Validation,
}

/// Representative operating point characterizing a pathway and reactor mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepresentativeCase {
    /// Unique identifier for the representative case.
    pub case_id: String,
    /// Reaction pathway mode name.
    pub pathway_mode: String,
    /// Reactor type identifier.
    pub reactor_type: String,
    /// Input feature values keyed by feature name.
    pub features: BTreeMap<String, f64>,
    /// Role of this case in the experimental design.
    pub design_role: String,
}

/// Planned full-physics or surrogate-training simulation case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignedCase {
    /// Unique identifier for the designed case.
    pub case_id: String,
    /// Dataset partition assigned to this case.
    pub partition: CasePartition,
    /// Optional reaction pathway mode name.
    #[serde(default)]
    pub pathway_mode: Option<String>,
    /// Optional reactor type identifier.
    #[serde(default)]
    pub reactor_type: Option<String>,
    /// Optional operating temperature in `[K]`.
    #[serde(default, rename = "temperature_K")]
    pub temperature_k: Option<f64>,
    /// Optional working directory path for the simulation case.
    #[serde(default)]
    pub case_dir: Option<String>,
    /// Optional identifier or path of the model source.
    #[serde(default)]
    pub model_source: Option<String>,
    /// Optional MOOSE input file path.
    #[serde(default)]
    pub moose_input: Option<String>,
    /// Optional execution timeout in `[s]`.
    #[serde(default)]
    pub timeout_s: Option<u64>,
    /// Optional maximum multiphysics coupling iterations.
    #[serde(default)]
    pub max_coupling_iterations: Option<u32>,
}

/// Candidate query evaluated during multi-fidelity screening.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreeningQuery {
    /// Unique identifier for the screening query.
    pub query_id: String,
    /// Operating or parameter-space region label.
    pub region: String,
    /// Feature vector evaluated for this query.
    pub features: BTreeMap<String, f64>,
    /// Optional expected improvement acquisition score.
    #[serde(default)]
    pub expected_improvement: Option<f64>,
    /// Optional predictive uncertainty estimate.
    #[serde(default)]
    pub uncertainty: Option<f64>,
    /// Optional local calibration error metric.
    #[serde(default)]
    pub calibration_error: Option<f64>,
    /// Optional model-ensemble disagreement metric.
    #[serde(default)]
    pub disagreement: Option<f64>,
    /// Optional penalty reflecting prior unproductive evaluations.
    #[serde(default)]
    pub unproductive_history: Option<f64>,
}

/// Referral decision selecting a case for full-physics evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FullPhysicsSelection {
    /// Identifier of the selected case.
    pub case_id: String,
    /// Operating or parameter-space region label.
    pub region: String,
    /// Priority score used to rank full-physics referrals.
    pub priority: f64,
    /// Explanation or rule tag justifying selection.
    pub selection_reason: String,
    /// Whether this selection authorizes excluding candidates based on surrogate results.
    pub candidate_exclusion_authorized: bool,
}
