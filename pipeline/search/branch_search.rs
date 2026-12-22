//! Branch-and-bound hierarchical catalyst search across material classes.

use crate::search::design_space::ALL_MATERIAL_CLASSES;
use crate::search::exhaustive_search::{sweep_strided_parallel, ScoredCandidate};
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
    let per_cls_fetch = (top_k * 2).max(32);
    for &cls in ALL_MATERIAL_CLASSES {
        let size = class_size(cls).unwrap();
        let summary =
            sweep_strided_parallel(offset, offset + size, samples_per_class, per_cls_fetch)?;
        if !summary.top_candidates.is_empty() {
            // Interleave the exploit and unbiased-explore halves returned by sweep_strided_parallel
            // without re-sorting solely by pre-MLIP d-band proxy.
            let rows = summary.top_candidates;
            let mid = rows.len() / 2;
            let (left, right) = rows.split_at(mid);
            let mut interleaved = Vec::with_capacity(rows.len());
            for i in 0..left.len().max(right.len()) {
                if let Some(c) = left.get(i) {
                    interleaved.push(c.clone());
                }
                if let Some(c) = right.get(i) {
                    interleaved.push(c.clone());
                }
            }
            per_class.push(interleaved);
        }
        offset += size;
    }

    let mut selected = Vec::with_capacity(top_k);
    let mut seen_indices: HashSet<u64> = HashSet::new();
    let mut seen_compositions: HashSet<(String, Vec<String>)> = HashSet::new();

    // True equal round-robin across ALL eligible material classes so giant classes (SolidCatalyst,
    // HEA) cannot starve smaller/unconventional classes (SAC, DAC, MoltenMetal, MAXPhase, Spinel,
    // MetalFreeCarbon, SAA) before eSEN evaluates their raw physics.
    let mut cursors = vec![0usize; per_class.len()];
    while selected.len() < top_k {
        let mut added_any = false;
        for (ci, rows) in per_class.iter().enumerate() {
            if selected.len() >= top_k {
                break;
            }
            while cursors[ci] < rows.len() {
                let c = &rows[cursors[ci]];
                cursors[ci] += 1;
                let mut sorted_elems = candidate_at(c.global_index)
                    .map(|g| extract_genome_elements(&g))
                    .unwrap_or_default();
                sorted_elems.sort();
                let comp_key = (c.material_class.clone(), sorted_elems);
                if seen_compositions.insert(comp_key) && seen_indices.insert(c.global_index) {
                    selected.push(c.clone());
                    added_any = true;
                    break;
                }
            }
        }
        if !added_any {
            break;
        }
    }

    // Fallback only if fewer than top_k distinct compositions exist (e.g. tiny unit-test sweeps)
    if selected.len() < top_k {
        for rows in &per_class {
            for c in rows {
                if selected.len() >= top_k {
                    break;
                }
                if seen_indices.insert(c.global_index) {
                    selected.push(c.clone());
                }
            }
        }
    }

    Ok(selected)
}
