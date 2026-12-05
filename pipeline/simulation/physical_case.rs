//! Validated physical-case loading, summarization, and surrogate input extraction.

use crate::data_models::artifacts::{
    PhysicalCaseDocument, PhysicalCaseSummary, SurrogateInputDocument,
};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

/// Load and deserialize a [`PhysicalCaseDocument`] from a JSON file at `path`.
pub fn load_physical_case(path: &Path) -> Result<PhysicalCaseDocument, Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(path)?;
    let doc: PhysicalCaseDocument = serde_json::from_str(&raw)?;
    Ok(doc)
}

/// Summarize provenance sources and calibration/holdout split integrity for a [`PhysicalCaseDocument`].
pub fn case_summary(doc: &PhysicalCaseDocument) -> PhysicalCaseSummary {
    let train: HashSet<&str> = doc.calibration.training_ids.iter().map(String::as_str).collect();
    let val: HashSet<&str> = doc.calibration.validation_ids.iter().map(String::as_str).collect();
    PhysicalCaseSummary {
        schema_version: doc.schema_version,
        kinetics_source: doc.kinetics.source.clone(),
        feed_source: doc.feed.source.clone(),
        calibration_source: doc.calibration.source.clone(),
        calibration_count: train.len(),
        holdout_validation_count: val.len(),
        disjoint_holdout: !train.is_empty() && !val.is_empty() && train.intersection(&val).next().is_none(),
    }
}

/// Flatten geometry, operating, and property maps from `doc` into a [`SurrogateInputDocument`].
pub fn surrogate_inputs(doc: &PhysicalCaseDocument) -> SurrogateInputDocument {
    let mut values = BTreeMap::new();
    for (k, &v) in &doc.geometry {
        values.insert(format!("geometry.{k}"), v);
    }
    for (k, &v) in &doc.operating {
        values.insert(format!("operating.{k}"), v);
    }
    for (k, &v) in &doc.properties {
        values.insert(format!("properties.{k}"), v);
    }
    SurrogateInputDocument {
        schema_version: 1,
        reactor_type: doc.reactor_type,
        units_in_field_names: true,
        values,
    }
}
