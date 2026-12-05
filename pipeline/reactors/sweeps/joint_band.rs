//! Ermakova-Takenaka joint yield-lifetime ROI band evaluation.

use serde::{Deserialize, Serialize};

/// Summary of points falling inside the joint yield-lifetime ROI band.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JointBandSummary {
    /// Outcome label (`"simultaneous_hit"` if at least one point meets both thresholds, else `"miss"`).
    pub declaration: String,
    /// Number of `(yield_g_g, lifetime_h)` points satisfying both ROI minimums.
    pub n_both_roi: usize,
}

/// Count `(yield_g_g, lifetime_h)` points meeting both `min_yield_g_g` and `min_lifetime_h`.
pub fn evaluate_joint_band(points: &[(f64, f64)], min_yield_g_g: f64, min_lifetime_h: f64) -> JointBandSummary {
    let n_both_roi = points
        .iter()
        .filter(|&&(y, t)| y >= min_yield_g_g && t >= min_lifetime_h)
        .count();
    JointBandSummary {
        declaration: if n_both_roi > 0 {
            "simultaneous_hit"
        } else {
            "miss"
        }
        .to_owned(),
        n_both_roi,
    }
}
