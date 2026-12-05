//! Active-learning policy pilot diagnostics.

/// Compute the enrichment factor `hit_rate_policy / hit_rate_random`, returning `0.0` if `hit_rate_random <= 0.0`.
pub fn policy_enrichment_ratio(hit_rate_policy: f64, hit_rate_random: f64) -> f64 {
    if hit_rate_random <= 0.0 {
        0.0
    } else {
        hit_rate_policy / hit_rate_random
    }
}
