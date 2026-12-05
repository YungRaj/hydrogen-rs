//! Multi-fidelity active-learning campaign referral scheduler.

use crate::data_models::multifidelity::{FullPhysicsSelection, ScreeningQuery};

/// Select up to `budget` screening queries ranked by `uncertainty + expected_improvement`.
pub fn select_referrals(queries: &[ScreeningQuery], budget: usize) -> Vec<FullPhysicsSelection> {
    let mut sorted: Vec<&ScreeningQuery> = queries.iter().collect();
    sorted.sort_by(|a, b| {
        let pa = a.uncertainty.unwrap_or(0.0) + a.expected_improvement.unwrap_or(0.0);
        let pb = b.uncertainty.unwrap_or(0.0) + b.expected_improvement.unwrap_or(0.0);
        pb.total_cmp(&pa)
    });
    sorted
        .into_iter()
        .take(budget)
        .map(|q| FullPhysicsSelection {
            case_id: q.query_id.clone(),
            region: q.region.clone(),
            priority: q.uncertainty.unwrap_or(0.0) + q.expected_improvement.unwrap_or(0.0),
            selection_reason: "adaptive_priority".to_owned(),
            candidate_exclusion_authorized: false,
        })
        .collect()
}
