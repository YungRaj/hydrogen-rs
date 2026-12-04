//! Persisted top-level pipeline state and phase-record shapes.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use thiserror::Error;

pub const PIPELINE_STATE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SixPointCriteriaStatus {
    pub complete_search: bool,
    pub validated_champions: bool,
    pub validated_reactor: bool,
    pub validated_pemfc: bool,
    pub defensible_novelty: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SixPointReadinessStatus {
    pub ready: bool,
    pub criteria: SixPointCriteriaStatus,
    pub missing: Vec<String>,
    pub evidence_manifest_valid: bool,
    pub evidence_errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApplicationReadinessReport {
    pub ready: bool,
    #[serde(default)]
    pub failures: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub prior_art_records: usize,
    #[serde(default)]
    pub coverage: BTreeMap<String, Value>,
    #[serde(default)]
    pub evidence: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignReadinessReport {
    pub turquoise_hydrogen: ApplicationReadinessReport,
    pub fuel_cell: ApplicationReadinessReport,
    pub ready: bool,
    pub six_point_status: SixPointReadinessStatus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineStateDocument {
    pub schema_version: u32,
    #[serde(default)]
    pub phase1: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub phase2: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub phase3: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub phase4: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub phase5: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub phase5_branch: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub phase5_stack: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub phase6: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub provenance: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub total_elapsed_s: Option<f64>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PipelineStateError {
    #[error("pipeline state schema {0} is newer than supported version {1}")]
    UnsupportedSchemaVersion(u32, u32),
    #[error("pipeline total_elapsed_s must be finite and nonnegative")]
    InvalidTotalElapsed,
}

pub fn validate_pipeline_state(mut state: PipelineStateDocument) -> Result<PipelineStateDocument, PipelineStateError> {
    if state.schema_version > PIPELINE_STATE_SCHEMA_VERSION {
        return Err(PipelineStateError::UnsupportedSchemaVersion(
            state.schema_version,
            PIPELINE_STATE_SCHEMA_VERSION,
        ));
    }
    state.schema_version = PIPELINE_STATE_SCHEMA_VERSION;
    if let Some(elapsed) = state.total_elapsed_s {
        if !elapsed.is_finite() || elapsed < 0.0 {
            return Err(PipelineStateError::InvalidTotalElapsed);
        }
    }
    Ok(state)
}
