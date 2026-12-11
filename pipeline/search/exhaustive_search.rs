//! Parallel sharded exhaustive search over the 25.3B indexed catalyst space.

use crate::screening::esen_ort::atomic_number;
use crate::screening::objectives::element_descriptors;
use crate::screening::ood::{compute_model_confidence, confidence_penalty};
use crate::search::discovery::fast_non_dominated_sort;
use crate::search::indexed_space::{candidate_at, total_size, IndexedSpaceError};
use crate::search::scope::{
    phase_stable_at_application_t, GenomeElement, ScopeStatus, APPLICATION_PYROLYSIS,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Evaluated catalyst candidate with OOD confidence, multi-objective scores, and Pareto rank.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredCandidate {
    /// Deterministic global index in the full catalyst design space.
    pub global_index: u64,
    /// Catalyst material class name.
    pub material_class: String,
    /// Out-of-distribution model confidence score in `[0.0, 1.0]`.
    pub ood_confidence: f64,
    /// Four-element minimization objective vector matching `TURQUOISE_OBJECTIVES`.
    pub objectives: [f64; 4],
    /// Zero-based non-dominated Pareto front rank.
    pub pareto_rank: usize,
}

/// Summary statistics and top ranked candidates from a parallel shard sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardSweepSummary {
    /// Inclusive lower global index bound of the swept shard.
    pub start: u64,
    /// Exclusive upper global index bound of the swept shard.
    pub stop: u64,
    /// Total number of global indices evaluated in `[start, stop)`.
    pub evaluated: u64,
    /// Number of candidates passing ADR 0001 scope gating.
    pub admissible: u64,
    /// Top Pareto-ranked admissible candidates up to `top_k`.
    pub top_candidates: Vec<ScoredCandidate>,
}

fn score_candidate(global_index: u64) -> Option<(u64, String, f64, [f64; 4])> {
    let genome = candidate_at(global_index).ok()?;
    let scope = phase_stable_at_application_t(&genome, Some(1073.15), APPLICATION_PYROLYSIS);
    if scope.status != ScopeStatus::Candidate {
        return None;
    }
    let material_class = genome.first().map(|g| g.as_str_lossy()).unwrap_or_default();
    let mut elem_strings: Vec<String> = Vec::new();
    fn collect_elems(el: &GenomeElement, out: &mut Vec<String>) {
        match el {
            GenomeElement::Str(s) if atomic_number(s) > 0 => out.push(s.clone()),
            GenomeElement::List(items) => {
                for item in items {
                    collect_elems(item, out);
                }
            }
            _ => {}
        }
    }
    for el in genome.iter().skip(1) {
        collect_elems(el, &mut elem_strings);
    }
    let elem_refs: Vec<&str> = elem_strings.iter().map(String::as_str).collect();
    let conf = compute_model_confidence(&material_class, &elem_refs);
    let penalty = confidence_penalty(conf);

    // Compute d-band center / electronegativity proxy from element descriptors
    let mut d_sum = 0.0_f64;
    let mut en_sum = 0.0_f64;
    let mut count = 0usize;
    for &sym in &elem_refs {
        if let Some((d_band, en, _)) = element_descriptors(sym) {
            d_sum += d_band;
            en_sum += en;
            count += 1;
        }
    }
    let (d_avg, en_avg) = if count > 0 {
        (d_sum / (count as f64), en_sum / (count as f64))
    } else {
        (-2.0, 1.8)
    };

    // 4-objective minimization vector matching TURQUOISE_OBJECTIVES
    let e_act_proxy = (0.75 + 0.15 * (d_avg + 1.85).abs() + 0.5 * penalty).clamp(0.25, 2.5);
    let coking_susceptibility = (-0.3 + 0.2 * (en_avg - 1.9) + 0.4 * penalty).clamp(-1.5, 2.0);
    let desorption_penalty = ((d_avg + 2.2).abs() * 0.25).clamp(0.0, 1.5);
    let abundance_penalty = penalty;

    Some((
        global_index,
        material_class,
        conf,
        [
            e_act_proxy,
            coking_susceptibility,
            desorption_penalty,
            abundance_penalty,
        ],
    ))
}

/// Evaluate `[start, stop)` in parallel via `rayon`, apply ADR 0001 scope gating,
/// and return the Pareto-sorted top `top_k` admissible candidates.
pub fn sweep_shard_parallel(
    start: u64,
    stop: u64,
    top_k: usize,
) -> Result<ShardSweepSummary, IndexedSpaceError> {
    let total = total_size();
    if start > stop || stop > total {
        return Err(IndexedSpaceError::InvalidShardBounds);
    }

    let admissible_rows: Vec<(u64, String, f64, [f64; 4])> = (start..stop)
        .into_par_iter()
        .filter_map(score_candidate)
        .collect();

    let admissible = admissible_rows.len() as u64;
    let obj_vecs: Vec<Vec<f64>> = admissible_rows
        .iter()
        .map(|row| row.3.to_vec())
        .collect();
    let fronts = fast_non_dominated_sort(&obj_vecs);

    let mut ranked = Vec::new();
    for (rank, front) in fronts.into_iter().enumerate() {
        for idx in front {
            let (global_index, material_class, ood_confidence, objectives) =
                admissible_rows[idx].clone();
            ranked.push(ScoredCandidate {
                global_index,
                material_class,
                ood_confidence,
                objectives,
                pareto_rank: rank,
            });
            if ranked.len() >= top_k {
                break;
            }
        }
        if ranked.len() >= top_k {
            break;
        }
    }

    Ok(ShardSweepSummary {
        start,
        stop,
        evaluated: stop - start,
        admissible,
        top_candidates: ranked,
    })
}

/// Uniformly stride up to `max_samples` candidates across the entire `[start, stop)`
/// class range in parallel, pre-filter Pareto extremes in `O(N)` time, and return
/// the top `top_k` Pareto-ranked admissible candidates.
pub fn sweep_strided_parallel(
    start: u64,
    stop: u64,
    max_samples: u64,
    top_k: usize,
) -> Result<ShardSweepSummary, IndexedSpaceError> {
    let total = total_size();
    if start > stop || stop > total {
        return Err(IndexedSpaceError::InvalidShardBounds);
    }
    let span = stop - start;
    if span == 0 || max_samples == 0 {
        return Ok(ShardSweepSummary {
            start,
            stop,
            evaluated: 0,
            admissible: 0,
            top_candidates: Vec::new(),
        });
    }
    let n_samples = span.min(max_samples);

    let admissible_rows: Vec<(u64, String, f64, [f64; 4])> = if n_samples == span {
        (start..stop)
            .into_par_iter()
            .filter_map(score_candidate)
            .collect()
    } else {
        (0..n_samples)
            .into_par_iter()
            .filter_map(|i| {
                let idx = start + ((i as u128 * span as u128) / (n_samples as u128)) as u64;
                score_candidate(idx)
            })
            .collect()
    };

    let admissible = admissible_rows.len() as u64;
    let pool: Vec<(u64, String, f64, [f64; 4])> = if admissible_rows.len() > 2048 {
        let mut by_eact: Vec<usize> = (0..admissible_rows.len()).collect();
        by_eact.select_nth_unstable_by(1024, |&a, &b| {
            admissible_rows[a].3[0].total_cmp(&admissible_rows[b].3[0])
        });
        let mut by_coke: Vec<usize> = (0..admissible_rows.len()).collect();
        by_coke.select_nth_unstable_by(512, |&a, &b| {
            admissible_rows[a].3[1].total_cmp(&admissible_rows[b].3[1])
        });
        let mut by_comp: Vec<usize> = (0..admissible_rows.len()).collect();
        let composite = |r: &(u64, String, f64, [f64; 4])| {
            r.3[0] + 0.5 * r.3[1] + 0.5 * r.3[2] + 0.5 * r.3[3]
        };
        by_comp.select_nth_unstable_by(512, |&a, &b| {
            composite(&admissible_rows[a]).total_cmp(&composite(&admissible_rows[b]))
        });
        let mut keep = std::collections::HashSet::with_capacity(2048);
        let mut out = Vec::with_capacity(2048);
        for idx in by_eact
            .into_iter()
            .take(1024)
            .chain(by_coke.into_iter().take(512))
            .chain(by_comp.into_iter().take(512))
        {
            if keep.insert(idx) {
                out.push(admissible_rows[idx].clone());
            }
        }
        out
    } else {
        admissible_rows
    };

    let obj_vecs: Vec<Vec<f64>> = pool.iter().map(|row| row.3.to_vec()).collect();
    let fronts = fast_non_dominated_sort(&obj_vecs);

    let mut ranked = Vec::new();
    for (rank, front) in fronts.into_iter().enumerate() {
        for idx in front {
            let (global_index, material_class, ood_confidence, objectives) = pool[idx].clone();
            ranked.push(ScoredCandidate {
                global_index,
                material_class,
                ood_confidence,
                objectives,
                pareto_rank: rank,
            });
            if ranked.len() >= top_k {
                break;
            }
        }
        if ranked.len() >= top_k {
            break;
        }
    }

    Ok(ShardSweepSummary {
        start,
        stop,
        evaluated: n_samples,
        admissible,
        top_candidates: ranked,
    })
}
