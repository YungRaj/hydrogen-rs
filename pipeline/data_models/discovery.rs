//! Named records exchanged by discovery selection and reactor evaluation.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissibilitySummary {
    pub filter: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub admissible_count: Option<usize>,
    #[serde(default)]
    pub dropped_count: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EquilibriumSummary {
    pub within_tolerance: Option<bool>,
    pub worst_abs_error: Option<f64>,
}
