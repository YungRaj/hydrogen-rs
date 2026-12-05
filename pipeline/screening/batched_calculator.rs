//! Batched surface energy & adsorption evaluation over candidate structures.

use crate::screening::structure_builders::Structure;
use rayon::prelude::*;

/// Evaluate `eval_fn` in parallel over `structures` via `rayon` and return scalar energies or scores.
pub fn evaluate_batch<F>(structures: &[Structure], eval_fn: F) -> Vec<f64>
where
    F: Fn(&Structure) -> f64 + Sync + Send,
{
    structures.par_iter().map(eval_fn).collect()
}
