//! Persisted top-level pipeline state and phase-record shapes.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use thiserror::Error;

/// Current supported schema version for [`PipelineStateDocument`].
pub const PIPELINE_STATE_SCHEMA_VERSION: u32 = 1;

/// Boolean checklist of the campaign's core scientific and novelty criteria.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SixPointCriteriaStatus {
    /// Whether the candidate search space was completely evaluated.
    pub complete_search: bool,
    /// Whether top catalyst champions passed validation checks.
    pub validated_champions: bool,
    /// Whether reactor-scale multiphysics validation passed.
    pub validated_reactor: bool,
    /// Whether PEMFC cathode and stack validation passed.
    pub validated_pemfc: bool,
    /// Whether prior-art novelty analysis supports defensible claims.
    pub defensible_novelty: bool,
}

/// Overall six-point readiness assessment including evidence manifest checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SixPointReadinessStatus {
    /// Whether all criteria are satisfied and the evidence manifest is valid.
    pub ready: bool,
    /// Individual criterion completion flags.
    pub criteria: SixPointCriteriaStatus,
    /// Names of criteria that have not yet passed.
    pub missing: Vec<String>,
    /// Whether the evidence manifest passed validation with no errors.
    pub evidence_manifest_valid: bool,
    /// Validation errors detected in the evidence manifest.
    pub evidence_errors: Vec<String>,
}

/// Readiness assessment report for a single target application domain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApplicationReadinessReport {
    /// Whether the application meets all deployment readiness checks.
    pub ready: bool,
    /// Blocking readiness failures.
    #[serde(default)]
    pub failures: Vec<String>,
    /// Non-blocking readiness warnings.
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Number of prior-art records checked for the application.
    #[serde(default)]
    pub prior_art_records: usize,
    /// Coverage metrics keyed by domain or pathway category.
    #[serde(default)]
    pub coverage: BTreeMap<String, Value>,
    /// Supporting evidence summaries keyed by evidence category.
    #[serde(default)]
    pub evidence: BTreeMap<String, Value>,
}

/// Combined readiness report across turquoise hydrogen, fuel cell, and six-point gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignReadinessReport {
    /// Readiness report for the turquoise hydrogen production application.
    pub turquoise_hydrogen: ApplicationReadinessReport,
    /// Readiness report for the PEM fuel cell application.
    pub fuel_cell: ApplicationReadinessReport,
    /// Aggregate readiness flag requiring both applications and six-point checks to pass.
    pub ready: bool,
    /// Detailed six-point criteria and evidence manifest status.
    pub six_point_status: SixPointReadinessStatus,
}

/// Persisted top-level state across all six pipeline orchestration phases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineStateDocument {
    /// Schema version of the persisted pipeline state.
    pub schema_version: u32,
    /// Optional persisted state map for phase 1.
    #[serde(default)]
    pub phase1: Option<BTreeMap<String, Value>>,
    /// Optional persisted state map for phase 2.
    #[serde(default)]
    pub phase2: Option<BTreeMap<String, Value>>,
    /// Optional persisted state map for phase 3.
    #[serde(default)]
    pub phase3: Option<BTreeMap<String, Value>>,
    /// Optional persisted state map for phase 4.
    #[serde(default)]
    pub phase4: Option<BTreeMap<String, Value>>,
    /// Optional persisted state map for phase 5.
    #[serde(default)]
    pub phase5: Option<BTreeMap<String, Value>>,
    /// Optional persisted state map for the phase 5 branch evaluation.
    #[serde(default)]
    pub phase5_branch: Option<BTreeMap<String, Value>>,
    /// Optional persisted state map for the phase 5 stack evaluation.
    #[serde(default)]
    pub phase5_stack: Option<BTreeMap<String, Value>>,
    /// Optional persisted state map for phase 6.
    #[serde(default)]
    pub phase6: Option<BTreeMap<String, Value>>,
    /// Optional provenance metadata for the pipeline run.
    #[serde(default)]
    pub provenance: Option<BTreeMap<String, Value>>,
    /// Optional total wall-clock elapsed time in seconds (`[s]`).
    #[serde(default)]
    pub total_elapsed_s: Option<f64>,
}

/// Errors returned when validating a [`PipelineStateDocument`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PipelineStateError {
    /// Persisted state schema version exceeds [`PIPELINE_STATE_SCHEMA_VERSION`].
    #[error("pipeline state schema {0} is newer than supported version {1}")]
    UnsupportedSchemaVersion(u32, u32),
    /// `total_elapsed_s` is non-finite or negative.
    #[error("pipeline total_elapsed_s must be finite and nonnegative")]
    InvalidTotalElapsed,
}

/// Validates and normalizes the schema version and elapsed time of a [`PipelineStateDocument`].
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
