//! Discovery stage running parallel branch search across the 14-class space.

use crate::data_models::stages::DiscoveryState;
use crate::search::branch_search::run_branch_search;
use crate::search::exhaustive_search::ScoredCandidate;
use crate::search::indexed_space::IndexedSpaceError;
use std::collections::BTreeMap;

/// Run parallel branch search across all 14 material classes, returning discovery state and top `top_k` candidates.
pub fn run_discovery_stage(
    samples_per_class: u64,
    top_k: usize,
) -> Result<(DiscoveryState, Vec<ScoredCandidate>), IndexedSpaceError> {
    let winners = run_branch_search(samples_per_class, top_k)?;
    let best_e_act = winners.first().map(|w| w.objectives[0]);
    let state = DiscoveryState {
        pareto_size: winners.len(),
        total_evaluated: samples_per_class * 14,
        valid_count: winners.len() as u64,
        top_catalysts_count: winners.len(),
        dft_resolution_count: winners.len().min(10),
        candidate_dispositions: BTreeMap::new(),
        best_e_act,
        search_strategy: Some("rayon_branch_search".to_owned()),
        admissibility: None,
    };
    Ok((state, winners))
}
