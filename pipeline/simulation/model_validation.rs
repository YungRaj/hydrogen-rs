//! Holdout model validation scoring for multiphysics artifacts.

use serde::{Deserialize, Serialize};

/// Summary of a holdout validation metric comparison against an acceptance threshold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoldoutScore {
    /// Name of the evaluation metric (e.g., `"rmse"`).
    pub metric: String,
    /// Computed metric value over the holdout set.
    pub value: f64,
    /// Maximum acceptable value for the metric to pass.
    pub threshold: f64,
    /// Whether `value` is finite and within `threshold`.
    pub passed: bool,
}

/// Compute the root-mean-square error (RMSE) between `predicted` and `observed` and check against `threshold`.
pub fn score_holdout(predicted: &[f64], observed: &[f64], threshold: f64) -> HoldoutScore {
    let n = predicted.len().min(observed.len()).max(1) as f64;
    let mse: f64 = predicted
        .iter()
        .zip(observed)
        .map(|(&p, &o)| (p - o).powi(2))
        .sum::<f64>()
        / n;
    let rmse = mse.sqrt();
    HoldoutScore {
        metric: "rmse".to_owned(),
        value: rmse,
        threshold,
        passed: rmse.is_finite() && rmse <= threshold,
    }
}
