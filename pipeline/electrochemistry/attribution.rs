//! Mechanism-on/off attribution for native screening results.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AttributionError {
    #[error("attribution results missing fields: {0:?}")]
    MissingFields(Vec<String>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributionResult {
    pub baseline: BTreeMap<String, f64>,
    pub regeneration: BTreeMap<String, f64>,
    pub delta: BTreeMap<String, f64>,
    pub mechanism: String,
}

pub fn compare_regeneration(
    baseline: &BTreeMap<String, f64>,
    regeneration: &BTreeMap<String, f64>,
) -> Result<AttributionResult, AttributionError> {
    const FIELDS: &[&str] = &[
        "CH4_conversion",
        "H2_selectivity",
        "solid_C_selectivity",
        "specific_energy_kWh_kg_H2",
    ];
    let missing: Vec<String> = FIELDS
        .iter()
        .filter(|&&f| !baseline.contains_key(f) || !regeneration.contains_key(f))
        .map(|&f| f.to_owned())
        .collect();
    if !missing.is_empty() {
        return Err(AttributionError::MissingFields(missing));
    }
    let mut delta = BTreeMap::new();
    for &f in FIELDS {
        delta.insert(f.to_owned(), regeneration[f] - baseline[f]);
    }
    Ok(AttributionResult {
        baseline: baseline.clone(),
        regeneration: regeneration.clone(),
        delta,
        mechanism: "carbon_regeneration".to_owned(),
    })
}
