//! Round-2 active-learning delta-ML calibration diagnostics.

use crate::data_models::evidence::CalibrationBucketStats;

/// Compute count, MAE, and RMSE calibration statistics from prediction `residuals`.
pub fn compute_calibration_stats(residuals: &[f64]) -> CalibrationBucketStats {
    if residuals.is_empty() {
        return CalibrationBucketStats {
            count: 0,
            mae: 0.0,
            rmse: 0.0,
        };
    }
    let n = residuals.len() as f64;
    let mae = residuals.iter().map(|r| r.abs()).sum::<f64>() / n;
    let rmse = (residuals.iter().map(|r| r * r).sum::<f64>() / n).sqrt();
    CalibrationBucketStats {
        count: residuals.len(),
        mae,
        rmse,
    }
}
