//! Molten alloy NEB replica averaging.

use crate::evidence::pyrolysis_benchmark::effective_barrier_ev;

/// Compute the Boltzmann-averaged effective barrier (`[eV]`) across NEB `replica_barriers` at `temperature_k` (`[K]`).
pub fn molten_neb_effective_barrier_ev(replica_barriers: &[f64], temperature_k: f64) -> Option<f64> {
    effective_barrier_ev(replica_barriers, temperature_k).ok()
}
