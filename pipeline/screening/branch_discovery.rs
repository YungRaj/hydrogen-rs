//! Branch discovery integration bridging branch_search and stage selection.

use crate::search::branch_search::run_branch_search;
use crate::search::exhaustive_search::ScoredCandidate;
use crate::search::indexed_space::IndexedSpaceError;

pub fn discover_branch_champions(
    samples_per_class: u64,
    top_k: usize,
) -> Result<Vec<ScoredCandidate>, IndexedSpaceError> {
    run_branch_search(samples_per_class, top_k)
}
