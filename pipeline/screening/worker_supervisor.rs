//! Worker supervisor for distributed shard execution.

use crate::search::exhaustive_search::{sweep_shard_parallel, ShardSweepSummary};
use crate::search::indexed_space::IndexedSpaceError;

/// Partition `total_items` across `num_workers` and run `sweep_shard_parallel` for `worker_id`.
pub fn supervise_worker_shard(
    worker_id: u64,
    num_workers: u64,
    total_items: u64,
    top_k: usize,
) -> Result<ShardSweepSummary, IndexedSpaceError> {
    let chunk = total_items / num_workers.max(1);
    let start = worker_id * chunk;
    let stop = if worker_id + 1 >= num_workers {
        total_items
    } else {
        start + chunk
    };
    sweep_shard_parallel(start, stop, top_k)
}
