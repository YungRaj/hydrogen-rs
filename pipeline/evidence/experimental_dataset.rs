//! Experimental literature dataset contract (never mixed with synthetic de novo predictions).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentalBenchmarkRow {
    pub catalyst: String,
    pub reactor_type: String,
    pub temperature_k: f64,
    pub conversion: f64,
    pub source_doi: String,
}
