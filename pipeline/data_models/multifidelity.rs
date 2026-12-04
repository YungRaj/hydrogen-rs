//! Typed plans, queries, decisions, and summaries for multi-fidelity campaigns.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CasePartition {
    Training,
    Validation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepresentativeCase {
    pub case_id: String,
    pub pathway_mode: String,
    pub reactor_type: String,
    pub features: BTreeMap<String, f64>,
    pub design_role: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignedCase {
    pub case_id: String,
    pub partition: CasePartition,
    #[serde(default)]
    pub pathway_mode: Option<String>,
    #[serde(default)]
    pub reactor_type: Option<String>,
    #[serde(default, rename = "temperature_K")]
    pub temperature_k: Option<f64>,
    #[serde(default)]
    pub case_dir: Option<String>,
    #[serde(default)]
    pub model_source: Option<String>,
    #[serde(default)]
    pub moose_input: Option<String>,
    #[serde(default)]
    pub timeout_s: Option<u64>,
    #[serde(default)]
    pub max_coupling_iterations: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreeningQuery {
    pub query_id: String,
    pub region: String,
    pub features: BTreeMap<String, f64>,
    #[serde(default)]
    pub expected_improvement: Option<f64>,
    #[serde(default)]
    pub uncertainty: Option<f64>,
    #[serde(default)]
    pub calibration_error: Option<f64>,
    #[serde(default)]
    pub disagreement: Option<f64>,
    #[serde(default)]
    pub unproductive_history: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FullPhysicsSelection {
    pub case_id: String,
    pub region: String,
    pub priority: f64,
    pub selection_reason: String,
    pub candidate_exclusion_authorized: bool,
}
