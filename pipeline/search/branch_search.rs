//! Branch-and-bound hierarchical catalyst search across material classes.

use crate::search::design_space::ALL_MATERIAL_CLASSES;
use crate::search::exhaustive_search::{sweep_shard_parallel, ScoredCandidate};
use crate::search::indexed_space::{candidate_at, class_size, IndexedSpaceError};
use crate::stages::orchestration::extract_genome_elements;
use std::collections::HashSet;

/// Sweep up to `samples_per_class` candidates per material class and return `top_k`
/// Pareto-ranked results with cross-class and composition diversity.
pub fn run_branch_search(
    samples_per_class: u64,
    top_k: usize,
) -> Result<Vec<ScoredCandidate>, IndexedSpaceError> {
    let mut per_class: Vec<Vec<ScoredCandidate>> = Vec::new();
    let mut offset = 0u64;
    for &cls in ALL_MATERIAL_CLASSES {
        let size = class_size(cls).unwrap();
        let stop = offset + size.min(samples_per_class);
        let summary = sweep_shard_parallel(offset, stop, (top_k * 4).max(32))?;
        if !summary.top_candidates.is_empty() {
            let mut rows = summary.top_candidates;
            rows.sort_by(|a, b| {
                a.pareto_rank
                    .cmp(&b.pareto_rank)
                    .then_with(|| a.objectives[0].total_cmp(&b.objectives[0]))
            });
            per_class.push(rows);
        }
        offset += size;
    }

    // Order classes by their best representative's (pareto_rank, objectives[0])
    per_class.sort_by(|a, b| {
        a[0].pareto_rank
            .cmp(&b[0].pareto_rank)
            .then_with(|| a[0].objectives[0].total_cmp(&b[0].objectives[0]))
    });

    let mut selected = Vec::with_capacity(top_k);
    let mut seen_indices: HashSet<u64> = HashSet::new();
    let mut seen_compositions: HashSet<(String, Vec<String>)> = HashSet::new();

    // Pass 1: pick the best distinct-composition representative from each eligible class
    for rows in &per_class {
        if selected.len() >= top_k {
            break;
        }
        for c in rows {
            let elems = candidate_at(c.global_index)
                .map(|g| extract_genome_elements(&g))
                .unwrap_or_default();
            let comp_key = (c.material_class.clone(), elems);
            if seen_compositions.insert(comp_key) && seen_indices.insert(c.global_index) {
                selected.push(c.clone());
                break;
            }
        }
    }

    // Pass 2: fill any remaining slots up to top_k with distinct (class, composition) pairs
    if selected.len() < top_k {
        let mut pool: Vec<ScoredCandidate> = per_class.into_iter().flatten().collect();
        pool.sort_by(|a, b| {
            a.pareto_rank
                .cmp(&b.pareto_rank)
                .then_with(|| a.objectives[0].total_cmp(&b.objectives[0]))
        });
        for c in &pool {
            if selected.len() >= top_k {
                break;
            }
            let elems = candidate_at(c.global_index)
                .map(|g| extract_genome_elements(&g))
                .unwrap_or_default();
            let comp_key = (c.material_class.clone(), elems);
            if seen_compositions.insert(comp_key) && seen_indices.insert(c.global_index) {
                selected.push(c.clone());
            }
        }
        // Fallback only if fewer than top_k distinct compositions exist (e.g. tiny unit-test sweeps)
        for c in pool {
            if selected.len() >= top_k {
                break;
            }
            if seen_indices.insert(c.global_index) {
                selected.push(c);
            }
        }
    }

    Ok(selected)
}
