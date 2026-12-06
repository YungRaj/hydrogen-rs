//! Multi-objective Pareto selection, surrogate ridge ranking, branch discovery, and parallel execution.

use crate::search::branch_search::run_branch_search;
use crate::search::discovery::fast_non_dominated_sort;
use crate::search::exhaustive_search::ScoredCandidate;
use crate::search::indexed_space::IndexedSpaceError;
use rayon::prelude::*;

/// Evaluate a linear ridge regression surrogate `bias + dot(weights, features)`.
pub fn ridge_predict_linear(weights: &[f64], bias: f64, features: &[f64]) -> f64 {
    let dot: f64 = weights.iter().zip(features).map(|(&w, &x)| w * x).sum();
    bias + dot
}

/// Return indices of the top `top_k` turquoise pyrolysis candidates ordered by Pareto non-dominated rank.
pub fn select_pareto_pyrolysis(objectives: &[Vec<f64>], top_k: usize) -> Vec<usize> {
    let fronts = fast_non_dominated_sort(objectives);
    fronts.into_iter().flatten().take(top_k).collect()
}

/// Return indices of the top `top_k` PEMFC cathode candidates ordered by Pareto non-dominated rank.
pub fn select_pareto_cathodes(objectives: &[Vec<f64>], top_k: usize) -> Vec<usize> {
    let fronts = fast_non_dominated_sort(objectives);
    fronts.into_iter().flatten().take(top_k).collect()
}

/// Discover top `top_k` Pareto-ranked catalysts by sampling `samples_per_class` entries per class.
pub fn discover_branch_champions(
    samples_per_class: u64,
    top_k: usize,
) -> Result<Vec<ScoredCandidate>, IndexedSpaceError> {
    run_branch_search(samples_per_class, top_k)
}

/// Select up to `max_count` candidates sorted by Pareto rank and primary objective for DFT validation.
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

/// Execute `f` in parallel across `items` using `rayon` and collect the results in order.
pub fn execute_parallel<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync + Send,
{
    items.par_iter().map(f).collect()
}
