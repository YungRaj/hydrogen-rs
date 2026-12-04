//! Typed records for comparing solver outputs with published references.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverFamily {
    QuantumEspresso,
    CudaqVqe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    Experiment,
    PublishedComputation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceObservation {
    pub reference_id: String,
    pub material_id: String,
    pub observable: String,
    pub value: f64,
    pub unit: String,
    pub tolerance: f64,
    pub reference_kind: ReferenceKind,
    pub solver_family: SolverFamily,
    pub citation: String,
    pub source_url: String,
    pub conditions: BTreeMap<String, Value>,
    pub protocol: String,
    pub tolerance_basis: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputedObservation {
    pub reference_id: String,
    pub material_id: String,
    pub observable: String,
    pub value: f64,
    pub unit: String,
    pub solver_family: SolverFamily,
    pub protocol: String,
    pub conditions: BTreeMap<String, Value>,
    pub calculation_conditions: BTreeMap<String, Value>,
    pub converged: bool,
    pub mock: bool,
    pub candidate_specific: bool,
    pub benchmarked: bool,
    pub artifact_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceComparison {
    pub reference_id: String,
    pub absolute_error: f64,
    pub tolerance: f64,
    pub passed: bool,
}
