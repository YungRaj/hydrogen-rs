//! Uncalibrated multiphysics screening case definitions for NTEC and Electrochemical modes.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreeningCaseSpec {
    pub candidate_id: String,
    pub reactor_type: String,
    pub temperature_k: f64,
    pub tier: String,
}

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
