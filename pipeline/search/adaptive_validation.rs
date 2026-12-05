//! Adaptive DFT/MLIP validation budget allocator with per-class quotas.

use crate::search::scope::is_validation_quota_class;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Candidate metadata used to prioritize and quota-balance DFT/MLIP validation batches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationCandidate {
    /// Unique identifier for the candidate genome.
    pub candidate_id: String,
    /// Catalyst material class name (e.g., `"SolidCatalyst"`, `"HEA"`).
    pub material_class: String,
    /// Priority score used to rank candidates within remaining validation budget.
    pub priority_score: f64,
}

/// Select up to `total_budget` candidates, reserving `min_per_class` slots for eligible quota classes before filling by descending `priority_score`.
pub fn allocate_validation_batch(
    candidates: &[ValidationCandidate],
    total_budget: usize,
    min_per_class: usize,
    application: Option<&str>,
) -> Vec<ValidationCandidate> {
    let mut selected = Vec::new();
    let mut class_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut used = vec![false; candidates.len()];

    // Pass 1: reserve min_per_class for eligible quota classes
    for (i, c) in candidates.iter().enumerate() {
        if selected.len() >= total_budget {
            break;
        }
        if !is_validation_quota_class(&c.material_class, application) {
            continue;
        }
        let count = class_counts.entry(c.material_class.clone()).or_insert(0);
        if *count < min_per_class {
            *count += 1;
            used[i] = true;
            selected.push(c.clone());
        }
    }

    // Pass 2: fill remaining budget by descending priority_score
    let mut remaining: Vec<(usize, &ValidationCandidate)> = candidates
        .iter()
        .enumerate()
        .filter(|&(i, _)| !used[i])
        .collect();
    remaining.sort_by(|a, b| b.1.priority_score.total_cmp(&a.1.priority_score));
    for (_, c) in remaining {
        if selected.len() >= total_budget {
            break;
        }
        selected.push(c.clone());
    }
    selected
}
