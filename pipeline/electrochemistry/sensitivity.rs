//! Small deterministic low/nominal/high sensitivity helper.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SensitivityError {
    #[error("sensitivity cases cannot be empty")]
    EmptyCases,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensitivityBand {
    pub values: BTreeMap<String, f64>,
    pub minimum: f64,
    pub maximum: f64,
    pub nominal: Option<f64>,
}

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
