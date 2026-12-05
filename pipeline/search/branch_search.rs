//! Branch-and-bound hierarchical catalyst search across material classes.

use crate::search::design_space::ALL_MATERIAL_CLASSES;
use crate::search::exhaustive_search::{sweep_shard_parallel, ScoredCandidate};
use crate::search::indexed_space::{class_size, IndexedSpaceError};

/// Sweep up to `samples_per_class` candidates per material class and return the top `top_k` Pareto-ranked results.
pub fn run_branch_search(
    samples_per_class: u64,
    top_k: usize,
) -> Result<Vec<ScoredCandidate>, IndexedSpaceError> {
    let mut all = Vec::new();
    let mut offset = 0u64;
    for &cls in ALL_MATERIAL_CLASSES {
        let size = class_size(cls).unwrap();
        let stop = offset + size.min(samples_per_class);
        let summary = sweep_shard_parallel(offset, stop, top_k)?;
        all.extend(summary.top_candidates);
        offset += size;
    }
    all.sort_by(|a, b| {
        a.pareto_rank
            .cmp(&b.pareto_rank)
            .then_with(|| a.objectives[0].total_cmp(&b.objectives[0]))
    });
    all.truncate(top_k);
    Ok(all)
}
