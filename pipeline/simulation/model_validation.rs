//! Holdout model validation scoring for multiphysics artifacts.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoldoutScore {
    pub metric: String,
    pub value: f64,
    pub threshold: f64,
    pub passed: bool,
}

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
