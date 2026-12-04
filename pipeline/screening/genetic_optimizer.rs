//! Multi-objective NSGA-II genetic optimizer helpers for turquoise pyrolysis.

use crate::search::discovery::fast_non_dominated_sort;

pub fn select_pareto_pyrolysis(objectives: &[Vec<f64>], top_k: usize) -> Vec<usize> {
    let fronts = fast_non_dominated_sort(objectives);
    fronts.into_iter().flatten().take(top_k).collect()
}
