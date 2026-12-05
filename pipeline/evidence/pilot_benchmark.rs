//! Pilot benchmark verification helpers.

/// Compute the fraction `passed / total`, returning `0.0` when `total == 0`.
pub fn pilot_pass_rate(passed: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        (passed as f64) / (total as f64)
    }
}
