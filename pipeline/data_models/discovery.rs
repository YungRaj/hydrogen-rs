//! Named records exchanged by discovery selection and reactor evaluation.

use serde::{Deserialize, Serialize};

/// Summary of candidate admissibility filtering during discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissibilitySummary {
    /// Name of the admissibility filter applied, if any.
    pub filter: Option<String>,
    /// Reason for filtering or dropping candidates, if any.
    #[serde(default)]
    pub reason: Option<String>,
    /// Count of candidates that passed admissibility checks.
    #[serde(default)]
    pub admissible_count: Option<usize>,
    /// Count of candidates excluded by admissibility checks.
    #[serde(default)]
    pub dropped_count: Option<usize>,
}

/// Summary of thermodynamic equilibrium cross-check tolerances.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EquilibriumSummary {
    /// Whether equilibrium residuals stayed within the target tolerance.
    pub within_tolerance: Option<bool>,
    /// Maximum absolute equilibrium conversion error observed.
    pub worst_abs_error: Option<f64>,
}
