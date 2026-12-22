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
    // Optional cross-chunk deduplication: pre-seed `seen_compositions` with previously scored
    // `material_class::sorted-comp` keys so multi-seed mega-sweeps never waste GPU time
    // re-scoring exhausted classes (SAA, SAC, MoltenMetal, MetalFreeCarbon, etc.).
    let mut preseeded_seen: HashSet<(String, Vec<String>)> = HashSet::new();
    if let Ok(path) = std::env::var("HYDROGEN_SEEN_KEYS_FILE") {
        if let Ok(text) = std::fs::read_to_string(&path) {
            for line in text.lines() {
                if let Some((cls, comp)) = line.trim().split_once("::") {
                    let mut parts: Vec<String> = comp
                        .split('-')
                        .filter(|p| !p.is_empty())
                        .map(str::to_owned)
                        .collect();
                    parts.sort();
                    preseeded_seen.insert((cls.to_owned(), parts));
                }
            }
        }
    }
    let mut per_class: Vec<Vec<ScoredCandidate>> = Vec::new();
    let mut offset = 0u64;
    let fetch_mult = if preseeded_seen.is_empty() { 2 } else { 4 };
    let per_cls_fetch = (top_k * fetch_mult).max(32);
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

    let has_preseeded = !preseeded_seen.is_empty();
    let mut selected = Vec::with_capacity(top_k);
    let mut seen_indices: HashSet<u64> = HashSet::new();
    let mut seen_compositions: HashSet<(String, Vec<String>)> = preseeded_seen;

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
                if sorted_elems.is_empty() && c.material_class == "MetalFreeCarbon" {
                    // Match orchestration.rs fallback label "C-N" so MetalFreeCarbon deduplicates cleanly.
                    sorted_elems = vec!["C".to_owned(), "N".to_owned()];
                }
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
    // and cross-chunk deduplication is not active (never waste GPU cycles re-scoring seen keys).
    if selected.len() < top_k && !has_preseeded {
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
