//! Active-learning policy pilot diagnostics.

pub fn policy_enrichment_ratio(hit_rate_policy: f64, hit_rate_random: f64) -> f64 {
    if hit_rate_random <= 0.0 {
        0.0
    } else {
        hit_rate_policy / hit_rate_random
    }
}
