//! Experimental literature dataset contract (never mixed with synthetic de novo predictions).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Single experimental benchmark measurement sourced from peer-reviewed literature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentalBenchmarkRow {
    /// Catalyst composition or identifier reported in literature.
    pub catalyst: String,
    /// Reactor configuration label (e.g., `PFR`, `PBR`, `Fluidized`).
    pub reactor_type: String,
    /// Operating temperature in Kelvin (`[K]`).
    pub temperature_k: f64,
    /// Measured reactant conversion fraction in `[0, 1]`.
    pub conversion: f64,
    /// Literature provenance DOI string.
    pub source_doi: String,
    /// Guard flag rejecting synthetic de novo entries from experimental sets.
    #[serde(default)]
    pub synthetic_de_novo: bool,
}

/// Validation errors for experimental benchmark datasets.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ExperimentalDatasetError {
    /// Raised when a synthetic de novo entry contaminates the experimental dataset.
    #[error("synthetic de novo prediction detected in experimental dataset: {0}")]
    SyntheticContamination(String),
    /// Raised when an experimental row lacks a non-empty provenance DOI.
    #[error("experimental row {0} missing provenance source_doi")]
    MissingProvenance(String),
}

/// Validate that all `rows` have literature provenance DOIs and no synthetic de novo entries.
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
