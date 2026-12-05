//! Genetic optimizer for PEMFC ORR cathode discovery.

use crate::search::discovery::fast_non_dominated_sort;

/// Return indices of the top `top_k` PEMFC cathode candidates ordered by Pareto non-dominated rank.
pub fn select_pareto_cathodes(objectives: &[Vec<f64>], top_k: usize) -> Vec<usize> {
    let fronts = fast_non_dominated_sort(objectives);
    fronts.into_iter().flatten().take(top_k).collect()
}
