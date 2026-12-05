//! Mechanism-on/off attribution for native screening results.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

/// Errors produced when computing mechanism attribution deltas.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AttributionError {
    /// Required summary metrics were missing from baseline or regeneration maps.
    #[error("attribution results missing fields: {0:?}")]
    MissingFields(Vec<String>),
}

/// Comparison between baseline and regeneration screening metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributionResult {
    /// Baseline metric map without the attributed mechanism.
    pub baseline: BTreeMap<String, f64>,
    /// Metric map with carbon regeneration enabled.
    pub regeneration: BTreeMap<String, f64>,
    /// Element-wise difference (`regeneration - baseline`) for tracked fields.
    pub delta: BTreeMap<String, f64>,
    /// Identifier of the attributed mechanism.
    pub mechanism: String,
}

/// Compute element-wise metric deltas attributable to carbon regeneration.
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
