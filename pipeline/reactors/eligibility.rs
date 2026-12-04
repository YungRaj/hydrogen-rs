//! Shared baseline for a reactor result that may be ranked or costed.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorEligibilityRecord {
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default)]
    pub mock: bool,
    #[serde(default)]
    pub exceeds_equilibrium: bool,
    #[serde(default)]
    pub feedstock_conversion: Option<f64>,
    #[serde(default, rename = "CH4_conversion")]
    pub ch4_conversion: Option<f64>,
    #[serde(default)]
    pub carbon_balance_ok: Option<bool>,
}

fn default_status() -> String {
    "complete".to_owned()
}

pub fn finite_number(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite())
}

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

pub fn is_rankable_result(record: &ReactorEligibilityRecord) -> bool {
    is_usable_result(record)
        && (finite_number(record.feedstock_conversion).is_some()
            || finite_number(record.ch4_conversion).is_some())
}

pub fn usable_results(records: &[ReactorEligibilityRecord]) -> Vec<&ReactorEligibilityRecord> {
    records.iter().filter(|r| is_usable_result(r)).collect()
}

pub fn rankable_results(records: &[ReactorEligibilityRecord]) -> Vec<&ReactorEligibilityRecord> {
    records.iter().filter(|r| is_rankable_result(r)).collect()
}
