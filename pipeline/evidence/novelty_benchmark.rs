//! Novelty benchmark & ROC-AUC evaluation.

use crate::evidence::pyrolysis_benchmark::roc_auc;

/// Compute ROC-AUC for novelty classification `labels` and `scores`, returning `None` if degenerate.
pub fn novelty_auc(labels: &[bool], scores: &[f64]) -> Option<f64> {
    roc_auc(labels, scores).ok()
}
