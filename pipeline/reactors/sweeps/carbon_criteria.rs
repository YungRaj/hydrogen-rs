//! Baker-Helveg-Ermakova-Takenaka carbon encapsulation and lifetime criteria.

use serde::{Deserialize, Serialize};

/// Pass/fail breakdown for carbon encapsulation, yield, and catalyst lifetime criteria.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CarbonCriteriaSummary {
    /// Whether encapsulation coverage meets the lower threshold (`>= 0.30`).
    pub flat_pass: bool,
    /// Whether carbon yield meets the linear growth regime threshold (`>= 5.0` g/g).
    pub linearity_pass: bool,
    /// Whether encapsulation coverage remains below the deactivation onset limit (`<= 0.85`).
    pub encapsulation_onset_pass: bool,
    /// Whether catalyst lifetime meets the minimum duration (`>= 2.0` h).
    pub lifetime_pass: bool,
    /// Whether carbon yield meets the target yield threshold (`>= 10.0` g/g).
    pub yield_pass: bool,
    /// Whether all five individual carbon criteria passed.
    pub all_pass: bool,
}

/// Evaluate carbon encapsulation, yield, and lifetime criteria against threshold bounds.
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
