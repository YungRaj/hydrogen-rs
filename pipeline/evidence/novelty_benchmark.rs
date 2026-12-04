//! Novelty benchmark & ROC-AUC evaluation.

use crate::evidence::pyrolysis_benchmark::roc_auc;

pub fn novelty_auc(labels: &[bool], scores: &[f64]) -> Option<f64> {
    roc_auc(labels, scores).ok()
}
