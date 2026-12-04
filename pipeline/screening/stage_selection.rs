//! Stage selection helpers routing screening winners into DFT/reactor stages.

use crate::search::exhaustive_search::ScoredCandidate;

pub fn select_top_for_dft(candidates: &[ScoredCandidate], max_count: usize) -> Vec<ScoredCandidate> {
    let mut sorted = candidates.to_vec();
    sorted.sort_by(|a, b| {
        a.pareto_rank
            .cmp(&b.pareto_rank)
            .then_with(|| a.objectives[0].total_cmp(&b.objectives[0]))
    });
    sorted.truncate(max_count);
    sorted
}
