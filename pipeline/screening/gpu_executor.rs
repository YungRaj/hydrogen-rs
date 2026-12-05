//! Multi-worker parallel execution pool (replaces Python GPU/worker executor).

use rayon::prelude::*;

/// Execute `f` in parallel across `items` using `rayon` and collect the results in order.
pub fn execute_parallel<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync + Send,
{
    items.par_iter().map(f).collect()
}
