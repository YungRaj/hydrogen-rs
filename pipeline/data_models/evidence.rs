//! Typed evidence, ledger, calibration, and scorecard records.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Campaign readiness summary derived from criteria and evidence manifest checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignStatus {
    /// Whether all required campaign criteria and evidence checks passed.
    pub ready: bool,
    /// Names of missing or incomplete campaign milestones.
    pub missing: Vec<String>,
    /// Whether the evidence manifest validated without errors.
    pub evidence_manifest_valid: bool,
    /// Validation error messages from the evidence manifest.
    pub evidence_errors: Vec<String>,
}

/// Single content-addressed event recorded in an append-only campaign ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerEvent {
    /// Event category or action identifier.
    pub event_type: String,
    /// ISO-8601 or UTC timestamp when the event was recorded.
    pub timestamp: String,
    /// Structured event payload map.
    pub payload: BTreeMap<String, Value>,
    /// Canonical JSON SHA-256 hex digest of `payload`.
    pub sha256: String,
}

/// Persisted append-only campaign ledger document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerDocument {
    /// Schema version of the ledger document.
    pub schema_version: u32,
    /// Ordered list of recorded ledger events.
    pub events: Vec<LedgerEvent>,
}

/// Aggregate error statistics for a calibration bucket or material class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBucketStats {
    /// Number of observations included in this bucket.
    pub count: usize,
    /// Mean absolute error across observations in the bucket.
    pub mae: f64,
    /// Root mean squared error across observations in the bucket.
    pub rmse: f64,
}

/// Single predicted-vs-reference observation used in calibration scorecards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationObservation {
    /// Identifier of the evaluated candidate.
    pub candidate_id: String,
    /// Material class label used for bucketed error aggregation.
    pub material_class: String,
    /// Model-predicted observable value.
    pub predicted: f64,
    /// Ground-truth or high-fidelity reference value.
    pub reference: f64,
    /// Signed residual (`predicted - reference`).
    pub residual: f64,
}
