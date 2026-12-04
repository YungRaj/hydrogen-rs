//! Typed representations of validated JSON artifacts and solver handoffs.

use crate::data_models::core::{PathwayModeName, ReactorTypeName};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedDocument {
    pub composition: BTreeMap<String, f64>,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KineticsDocument {
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationDocument {
    pub training_ids: Vec<String>,
    pub validation_ids: Vec<String>,
    pub source: String,
    pub metric: String,
    pub acceptance_threshold: f64,
    #[serde(default)]
    pub paired_control: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicalCaseDocument {
    pub schema_version: u32,
    pub template: bool,
    pub candidate_id: String,
    pub pathway_mode: PathwayModeName,
    pub reactor_type: ReactorTypeName,
    pub geometry: BTreeMap<String, f64>,
    pub operating: BTreeMap<String, f64>,
    pub properties: BTreeMap<String, f64>,
    pub models: BTreeMap<String, String>,
    pub feed: FeedDocument,
    pub kinetics: KineticsDocument,
    pub parameter_sources: BTreeMap<String, String>,
    pub calibration: CalibrationDocument,
    #[serde(default)]
    pub electrolyte_phase: Option<String>,
    #[serde(default)]
    pub electrolyte: Option<BTreeMap<String, String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalCaseSummary {
    pub schema_version: u32,
    pub kinetics_source: String,
    pub feed_source: String,
    pub calibration_source: String,
    pub calibration_count: usize,
    pub holdout_validation_count: usize,
    pub disjoint_holdout: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurrogateInputDocument {
    pub schema_version: u32,
    pub reactor_type: ReactorTypeName,
    pub units_in_field_names: bool,
    pub values: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverProvenanceDocument {
    pub input_sha256: String,
    pub model_source: String,
    pub moose_input_sha256: Option<String>,
    pub hydrodynamic_handoff: Option<BTreeMap<String, Value>>,
    pub observed_coupling_iterations: Vec<BTreeMap<String, Value>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalSolverArtifact {
    pub schema_version: u32,
    pub candidate_id: String,
    pub pathway_mode: PathwayModeName,
    pub reactor_type: ReactorTypeName,
    #[serde(rename = "temperature_K")]
    pub temperature_k: f64,
    pub complete: bool,
    pub backend_solvers: BTreeMap<String, String>,
    pub convergence: BTreeMap<String, Value>,
    pub outputs: BTreeMap<String, f64>,
    pub provenance: SolverProvenanceDocument,
    pub physical_case: PhysicalCaseSummary,
    pub surrogate_inputs: SurrogateInputDocument,
    #[serde(default)]
    pub calibration: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub mechanism: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub electrolyte_phase: Option<String>,
    #[serde(default)]
    pub solver_coupling: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub model_validation: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ArtifactValidationResult {
    Valid {
        valid: bool,
        artifact: ExternalSolverArtifact,
        path: String,
    },
    Invalid {
        valid: bool,
        reason: String,
        #[serde(default)]
        failed_checks: Vec<String>,
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        error: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConservationBalance {
    pub inlet: f64,
    pub outlet: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterfaceExchangeFeedback {
    pub schema_version: u32,
    pub iteration: u32,
    pub computed: BTreeMap<String, f64>,
    pub moose_values_used: BTreeMap<String, f64>,
    pub moose_parameters: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshRefinementPoint {
    pub cells: usize,
    pub observable: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CouplingConvergenceDocument {
    pub converged: bool,
    pub mesh_series: Vec<MeshRefinementPoint>,
    pub mesh_tolerance_relative: f64,
    pub conservation_budgets: BTreeMap<String, ConservationBalance>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedbackArtifactDigest {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CouplingStepState {
    pub schema_version: u32,
    pub candidate_id: String,
    pub reactor_type: String,
    #[serde(rename = "temperature_K")]
    pub temperature_k: f64,
    pub iteration: u32,
    pub residual_relative: f64,
    pub tolerance_relative: f64,
    pub converged: bool,
    pub feedback_artifact: FeedbackArtifactDigest,
}
