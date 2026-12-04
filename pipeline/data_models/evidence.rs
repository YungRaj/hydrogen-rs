//! Typed evidence, ledger, calibration, and scorecard records.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignStatus {
    pub ready: bool,
    pub missing: Vec<String>,
    pub evidence_manifest_valid: bool,
    pub evidence_errors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerEvent {
    pub event_type: String,
    pub timestamp: String,
    pub payload: BTreeMap<String, Value>,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerDocument {
    pub schema_version: u32,
    pub events: Vec<LedgerEvent>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBucketStats {
    pub count: usize,
    pub mae: f64,
    pub rmse: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationObservation {
    pub candidate_id: String,
    pub material_class: String,
    pub predicted: f64,
    pub reference: f64,
    pub residual: f64,
}
