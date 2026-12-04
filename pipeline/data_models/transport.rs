//! Typed data exchanged by full-physics and transport-surrogate components.

use crate::transport::surrogate::TransportPrediction;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurrogateDecision {
    SurrogateClosure,
    FullPhysicsRequired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClosureSource {
    ValidatedFullPhysics,
    CalibratedTransportSurrogate,
    FullPhysicsRequired,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorClosure {
    pub available: bool,
    pub source: ClosureSource,
    pub candidate_exclusion_authorized: bool,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub outputs: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    pub uncertainty_1sigma: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    pub validation_rmse: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    pub model_sha256: Option<String>,
    #[serde(default)]
    pub training_case_ids: Option<Vec<String>>,
    #[serde(default)]
    pub validation_case_ids: Option<Vec<String>>,
    #[serde(default)]
    pub surrogate_prediction: Option<TransportPrediction>,
    #[serde(default)]
    pub full_physics: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub evidence: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransportTrainingResult {
    pub status: String,
    pub pathway_mode: String,
    pub reactor_type: String,
    pub model_sha256: String,
    pub manifest_path: String,
    pub training_case_ids: Vec<String>,
    pub validation_case_ids: Vec<String>,
    pub validation_rmse: BTreeMap<String, f64>,
    pub candidate_exclusion_authorized: bool,
}
