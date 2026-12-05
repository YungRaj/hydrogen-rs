//! Small deterministic low/nominal/high sensitivity helper.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Errors produced when evaluating sensitivity bands.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SensitivityError {
    /// No sensitivity parameter cases were supplied.
    #[error("sensitivity cases cannot be empty")]
    EmptyCases,
}

/// Aggregated deterministic sensitivity outcomes across named parameter cases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensitivityBand {
    /// Evaluated scalar output keyed by case name.
    pub values: BTreeMap<String, f64>,
    /// Minimum evaluated output across all cases.
    pub minimum: f64,
    /// Maximum evaluated output across all cases.
    pub maximum: f64,
    /// Evaluated output for the `"nominal"` case, if present.
    pub nominal: Option<f64>,
}

/// Evaluate `evaluate` over each named case and summarize min, max, and nominal values.
pub fn sensitivity_band<F>(
    evaluate: F,
    cases: &BTreeMap<String, BTreeMap<String, f64>>,
) -> Result<SensitivityBand, SensitivityError>
where
    F: Fn(&BTreeMap<String, f64>) -> f64,
{
    if cases.is_empty() {
        return Err(SensitivityError::EmptyCases);
    }
    let mut values = BTreeMap::new();
    for (name, params) in cases {
        values.insert(name.clone(), evaluate(params));
    }
    let minimum = values.values().copied().fold(f64::INFINITY, f64::min);
    let maximum = values.values().copied().fold(f64::NEG_INFINITY, f64::max);
    let nominal = values.get("nominal").copied();
    Ok(SensitivityBand {
        values,
        minimum,
        maximum,
        nominal,
    })
}
