//! Shared baseline for a reactor result that may be ranked or costed.

use serde::{Deserialize, Serialize};

/// Normalized reactor outcome record used for usability and ranking eligibility checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorEligibilityRecord {
    /// Execution status string (must be `"complete"` to be usable).
    #[serde(default = "default_status")]
    pub status: String,
    /// Whether this record came from a mock/placeholder run.
    #[serde(default)]
    pub mock: bool,
    /// Whether reported conversion exceeded the thermodynamic equilibrium bound.
    #[serde(default)]
    pub exceeds_equilibrium: bool,
    /// Optional fractional conversion for generic hydrocarbon feedstocks.
    #[serde(default)]
    pub feedstock_conversion: Option<f64>,
    /// Optional fractional methane conversion (serialized as `CH4_conversion`).
    #[serde(default, rename = "CH4_conversion")]
    pub ch4_conversion: Option<f64>,
    /// Optional flag indicating whether carbon balance closure passed.
    #[serde(default)]
    pub carbon_balance_ok: Option<bool>,
}

fn default_status() -> String {
    "complete".to_owned()
}

/// Return `value` only if it contains a finite floating-point number.
pub fn finite_number(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite())
}

/// Return `true` if `record` is complete, non-mock, equilibrium-valid, and carbon-balanced.
pub fn is_usable_result(record: &ReactorEligibilityRecord) -> bool {
    if record.status != "complete" || record.mock || record.exceeds_equilibrium {
        return false;
    }
    if record.feedstock_conversion.is_some() && finite_number(record.feedstock_conversion).is_none() {
        return false;
    }
    if record.ch4_conversion.is_some() && finite_number(record.ch4_conversion).is_none() {
        return false;
    }
    if record.carbon_balance_ok == Some(false) {
        return false;
    }
    true
}

/// Return `true` if `record` is usable and reports a finite conversion metric.
pub fn is_rankable_result(record: &ReactorEligibilityRecord) -> bool {
    is_usable_result(record)
        && (finite_number(record.feedstock_conversion).is_some()
            || finite_number(record.ch4_conversion).is_some())
}

/// Filter `records` to those that pass [`is_usable_result`].
pub fn usable_results(records: &[ReactorEligibilityRecord]) -> Vec<&ReactorEligibilityRecord> {
    records.iter().filter(|r| is_usable_result(r)).collect()
}

/// Filter `records` to those that pass [`is_rankable_result`].
pub fn rankable_results(records: &[ReactorEligibilityRecord]) -> Vec<&ReactorEligibilityRecord> {
    records.iter().filter(|r| is_rankable_result(r)).collect()
}
