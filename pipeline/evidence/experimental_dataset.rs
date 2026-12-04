//! Experimental literature dataset contract (never mixed with synthetic de novo predictions).

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentalBenchmarkRow {
    pub catalyst: String,
    pub reactor_type: String,
    pub temperature_k: f64,
    pub conversion: f64,
    pub source_doi: String,
    #[serde(default)]
    pub synthetic_de_novo: bool,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ExperimentalDatasetError {
    #[error("synthetic de novo prediction detected in experimental dataset: {0}")]
    SyntheticContamination(String),
    #[error("experimental row {0} missing provenance source_doi")]
    MissingProvenance(String),
}

pub fn validate_experimental_dataset(
    rows: &[ExperimentalBenchmarkRow],
) -> Result<(), ExperimentalDatasetError> {
    for row in rows {
        if row.synthetic_de_novo || row.source_doi.contains("de_novo") {
            return Err(ExperimentalDatasetError::SyntheticContamination(
                row.catalyst.clone(),
            ));
        }
        if row.source_doi.trim().is_empty() {
            return Err(ExperimentalDatasetError::MissingProvenance(
                row.catalyst.clone(),
            ));
        }
    }
    Ok(())
}
