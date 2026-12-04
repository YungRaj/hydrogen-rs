//! Baker-Helveg-Ermakova-Takenaka carbon encapsulation and lifetime criteria.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CarbonCriteriaSummary {
    pub flat_pass: bool,
    pub linearity_pass: bool,
    pub encapsulation_onset_pass: bool,
    pub lifetime_pass: bool,
    pub yield_pass: bool,
    pub all_pass: bool,
}

pub fn evaluate_carbon_criteria(
    encapsulation_coverage: f64,
    carbon_yield_g_g: f64,
    lifetime_h: f64,
) -> CarbonCriteriaSummary {
    let flat_pass = encapsulation_coverage >= 0.30;
    let linearity_pass = carbon_yield_g_g >= 5.0;
    let encapsulation_onset_pass = encapsulation_coverage <= 0.85;
    let lifetime_pass = lifetime_h >= 2.0;
    let yield_pass = carbon_yield_g_g >= 10.0;
    CarbonCriteriaSummary {
        flat_pass,
        linearity_pass,
        encapsulation_onset_pass,
        lifetime_pass,
        yield_pass,
        all_pass: flat_pass && linearity_pass && encapsulation_onset_pass && lifetime_pass && yield_pass,
    }
}
