//! Uncalibrated multiphysics screening case definitions for NTEC and Electrochemical modes.

use serde::{Deserialize, Serialize};

/// Specification for an uncalibrated multiphysics screening case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreeningCaseSpec {
    /// Unique identifier of the candidate being screened.
    pub candidate_id: String,
    /// Target reactor architecture name.
    pub reactor_type: String,
    /// Operating temperature in kelvin (`[K]`).
    pub temperature_k: f64,
    /// Screening tier label recorded in output artifacts.
    pub tier: String,
}

/// Return the default NTEC and Electrochemical screening cases for `candidate_id`.
pub fn default_screening_cases(candidate_id: &str) -> Vec<ScreeningCaseSpec> {
    vec![
        ScreeningCaseSpec {
            candidate_id: candidate_id.to_owned(),
            reactor_type: "NTEC".to_owned(),
            temperature_k: 473.15,
            tier: "uncalibrated_multiphysics_screening".to_owned(),
        },
        ScreeningCaseSpec {
            candidate_id: candidate_id.to_owned(),
            reactor_type: "Electrochemical".to_owned(),
            temperature_k: 823.15,
            tier: "uncalibrated_multiphysics_screening".to_owned(),
        },
    ]
}
