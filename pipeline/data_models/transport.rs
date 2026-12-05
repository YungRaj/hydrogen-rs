//! Typed data exchanged by full-physics and transport-surrogate components.

use crate::transport::surrogate::TransportPrediction;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Decision on whether transport closure can use a surrogate or requires full physics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurrogateDecision {
    /// Surrogate prediction is sufficiently calibrated to supply transport closure.
    SurrogateClosure,
    /// Surrogate is inapplicable or uncertain; full-physics simulation is required.
    FullPhysicsRequired,
}

/// Provenance source backing a resolved reactor transport closure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClosureSource {
    /// Closure obtained from a validated full-physics CFD/reactor simulation.
    ValidatedFullPhysics,
    /// Closure obtained from a calibrated transport surrogate model.
    CalibratedTransportSurrogate,
    /// No valid closure is available; full-physics simulation is required.
    FullPhysicsRequired,
}

/// Transport closure payload and provenance returned for a reactor operating point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorClosure {
    /// Whether a usable closure was resolved for this operating point.
    pub available: bool,
    /// Provenance source of the closure decision or values.
    pub source: ClosureSource,
    /// Whether this closure authorizes excluding candidates from downstream evaluation.
    pub candidate_exclusion_authorized: bool,
    /// Optional explanation when closure is unavailable or deferred to full physics.
    #[serde(default)]
    pub reason: Option<String>,
    /// Optional predicted transport closure outputs keyed by metric name.
    #[serde(default)]
    pub outputs: Option<BTreeMap<String, f64>>,
    /// Optional 1-sigma predictive uncertainties keyed by metric name.
    #[serde(default)]
    pub uncertainty_1sigma: Option<BTreeMap<String, f64>>,
    /// Optional validation RMSE values from surrogate training keyed by metric name.
    #[serde(default)]
    pub validation_rmse: Option<BTreeMap<String, f64>>,
    /// Optional SHA-256 digest of the surrogate model artifact.
    #[serde(default)]
    pub model_sha256: Option<String>,
    /// Optional case IDs used to train the surrogate.
    #[serde(default)]
    pub training_case_ids: Option<Vec<String>>,
    /// Optional case IDs used to validate the surrogate.
    #[serde(default)]
    pub validation_case_ids: Option<Vec<String>>,
    /// Optional raw surrogate prediction record.
    #[serde(default)]
    pub surrogate_prediction: Option<TransportPrediction>,
    /// Optional full-physics simulation summary map.
    #[serde(default)]
    pub full_physics: Option<BTreeMap<String, Value>>,
    /// Optional supporting evidence metadata.
    #[serde(default)]
    pub evidence: Option<BTreeMap<String, Value>>,
}

/// Summary of a transport-surrogate training and validation run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransportTrainingResult {
    /// Training job status label.
    pub status: String,
    /// Reaction pathway mode covered by the surrogate.
    pub pathway_mode: String,
    /// Reactor type covered by the surrogate.
    pub reactor_type: String,
    /// SHA-256 digest of the trained surrogate model artifact.
    pub model_sha256: String,
    /// Filesystem path to the training manifest artifact.
    pub manifest_path: String,
    /// Case IDs included in the training split.
    pub training_case_ids: Vec<String>,
    /// Case IDs included in the validation split.
    pub validation_case_ids: Vec<String>,
    /// Validation root-mean-square error keyed by output metric name.
    pub validation_rmse: BTreeMap<String, f64>,
    /// Whether the resulting surrogate is authorized to exclude candidates.
    pub candidate_exclusion_authorized: bool,
}
