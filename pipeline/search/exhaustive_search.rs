//! Parallel sharded exhaustive search over the 25.3B indexed catalyst space.

use crate::screening::esen_ort::atomic_number;
use crate::screening::objectives::element_descriptors;
use crate::screening::ood::compute_model_confidence;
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
    if !crate::utils::check_element_safety(&elem_refs).0 {
        return None;
    }
    // Reject degenerate/duplicate-element compositions and unordered duplicate pairs
    // produced by raw Cartesian products in indexed_space.rs.
    let mut has_dup = false;
    for i in 0..elem_refs.len() {
        for j in (i + 1)..elem_refs.len() {
            if elem_refs[i] == elem_refs[j] {
                has_dup = true;
                break;
            }
        }
        if has_dup {
            break;
        }
    }
    if has_dup
        && matches!(
            material_class.as_str(),
            "SolidCatalyst" | "DAC" | "SAA" | "MoltenMetal" | "HEA" | "MAXPhase"
        )
    {
        return None;
    }
    // Canonicalize unordered dopant pairs in SolidCatalyst and homonuclear/swapped DAC pairs
    if material_class == "SolidCatalyst" {
        if let Some(GenomeElement::List(dops)) = genome.get(5) {
            if dops.len() == 2 && dops[0].as_str_lossy() > dops[1].as_str_lossy() {
                return None;
            }
        }
    } else if material_class == "DAC" && genome.len() > 2 {
        if genome[1].as_str_lossy() >= genome[2].as_str_lossy() {
            return None;
        }
    } else if material_class == "MoltenMetal" && genome.len() >= 4 {
        let prom = genome[2].as_str_lossy();
        let at_pct = genome[3].as_f64().unwrap_or(0.0);
        if (matches!(prom.as_str(), "None" | "none") && at_pct > 0.0)
            || (!matches!(prom.as_str(), "None" | "none") && at_pct == 0.0)
        {
            return None;
        }
    }

    let conf = compute_model_confidence(&material_class, &elem_refs);

    // Compute d-band center (mean & dispersion) and electronegativity proxy from element descriptors.
    // Note: ood_confidence is kept strictly informational (never added as a search penalty)
    // so unfamiliar/novel classes and elements are not suppressed in favor of Ni/Fe/Co baselines.
    let mut d_vals: Vec<f64> = Vec::with_capacity(elem_refs.len());
    let mut en_sum = 0.0_f64;
    let mut count = 0usize;
    for &sym in &elem_refs {
        if let Some((d_band, en, _)) = element_descriptors(sym) {
            d_vals.push(d_band);
            en_sum += en;
            count += 1;
        }
    }
    let (d_avg, d_std, en_avg) = if count > 0 {
        let dm = d_vals.iter().sum::<f64>() / (count as f64);
        let var = d_vals.iter().map(|v| (v - dm).powi(2)).sum::<f64>() / (count as f64);
        (dm, var.sqrt(), en_sum / (count as f64))
    } else {
        (-1.5, 0.0, 1.9)
    };

    // 4-objective minimization vector matching TURQUOISE_OBJECTIVES (Ruban/Hammer-Norskov).
    // Coking susceptibility: lower EN (more electropositive) binds C MORE strongly -> HIGHER susceptibility.
    let e_act_proxy = (0.78 + 0.18 * (d_avg + 1.55).abs() + 0.12 * d_std).clamp(0.30, 2.5);
    let coking_susceptibility =
        (0.10 - 0.35 * (en_avg - 1.95) + 0.10 * (d_avg + 1.80).max(0.0)).clamp(-1.5, 2.5);
    let desorption_penalty = ((d_avg + 1.85).abs() * 0.22 + 0.08 * d_std).clamp(0.0, 1.5);
    let abundance_penalty = crate::economics::tea::estimate_catalyst_replacement_ref_usd_kg_h2(
        &material_class,
        &elem_refs,
    )
    .clamp(0.0, 2.0);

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
    // Unbiased exploration fraction: defaults to 0.50 (50% surrogate-guided, 50% uniform random
    // across the entire admissible class via deterministic splitmix64). Set HYDROGEN_EXPLORE_FRACTION=1.0
    // for 100% raw unbiased discovery with zero d-band shortcut steering, and HYDROGEN_SEED to sweep
    // fresh regions of the 25.3B space.
    let explore_frac = std::env::var("HYDROGEN_EXPLORE_FRACTION")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|f| f.is_finite())
        .unwrap_or(0.50)
        .clamp(0.0, 1.0);
    let seed = std::env::var("HYDROGEN_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0x517c_c1b7_2722_0a95);
    let splitmix64 = |mut x: u64| -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };

    let n_explore_target = ((top_k as f64) * explore_frac).round() as usize;
    let n_exploit_target = top_k.saturating_sub(n_explore_target);

    let mut ranked = Vec::with_capacity(top_k);
    let mut picked = std::collections::HashSet::with_capacity(top_k * 2);

    if n_exploit_target > 0 && !admissible_rows.is_empty() {
        let pool: Vec<usize> = if admissible_rows.len() > 2048 {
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
                r.3[0] + 0.5 * r.3[1] + 0.5 * r.3[2]
            };
            by_comp.select_nth_unstable_by(512, |&a, &b| {
                composite(&admissible_rows[a]).total_cmp(&composite(&admissible_rows[b]))
            });
            let mut keep = std::collections::HashSet::with_capacity(2048);
            by_eact
                .into_iter()
                .take(1024)
                .chain(by_coke.into_iter().take(512))
                .chain(by_comp.into_iter().take(512))
                .filter(|&i| keep.insert(i))
                .collect()
        } else {
            (0..admissible_rows.len()).collect()
        };

        let obj_vecs: Vec<Vec<f64>> = pool
            .iter()
            .map(|&i| admissible_rows[i].3[..3].to_vec())
            .collect();
        let fronts = fast_non_dominated_sort(&obj_vecs);
        for (rank, front) in fronts.into_iter().enumerate() {
            for local_i in front {
                let idx = pool[local_i];
                if picked.insert(idx) {
                    let (global_index, material_class, ood_confidence, objectives) =
                        admissible_rows[idx].clone();
                    ranked.push(ScoredCandidate {
                        global_index,
                        material_class,
                        ood_confidence,
                        objectives,
                        pareto_rank: rank,
                    });
                    if ranked.len() >= n_exploit_target {
                        break;
                    }
                }
            }
            if ranked.len() >= n_exploit_target {
                break;
            }
        }
    }

    // Fill remaining slots (up to top_k) with completely unbiased, deterministic uniform-hash draws.
    if ranked.len() < top_k && !admissible_rows.is_empty() {
        let mut order: Vec<(u64, usize)> = (0..admissible_rows.len())
            .filter(|i| !picked.contains(i))
            .map(|i| (splitmix64(admissible_rows[i].0 ^ seed), i))
            .collect();
        let need = (top_k - ranked.len()).min(order.len());
        if need > 0 {
            if need < order.len() {
                order.select_nth_unstable_by_key(need - 1, |&(h, _)| h);
                order.truncate(need);
            }
            order.sort_by_key(|&(h, _)| h);
            for (_, idx) in order {
                let (global_index, material_class, ood_confidence, objectives) =
                    admissible_rows[idx].clone();
                ranked.push(ScoredCandidate {
                    global_index,
                    material_class,
                    ood_confidence,
                    objectives,
                    pareto_rank: 0,
                });
            }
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
