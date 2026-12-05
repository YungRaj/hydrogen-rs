//! MLIP / TorchScript / ONNX NEB barrier evaluation boundary (zero Python/PyO3).

use serde::{Deserialize, Serialize};

/// Summary of an elastic-band (NEB) transition-state barrier evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlipNebSummary {
    /// Whether the NEB barrier evaluation converged.
    pub converged: bool,
    /// Forward activation barrier relative to the initial state `[eV]`.
    pub forward_barrier_ev: f64,
    /// Reverse activation barrier relative to the final state `[eV]`.
    pub reverse_barrier_ev: f64,
    /// Identifier of the NEB evaluation backend.
    pub backend: String,
}

/// Compute forward and reverse NEB barriers `[eV]` from a discrete image energy profile (`len >= 3`).
pub fn interpolate_neb_barrier(energies_ev: &[f64]) -> Option<MlipNebSummary> {
    if energies_ev.len() < 3 || energies_ev.iter().any(|e| !e.is_finite()) {
        return None;
    }
    let e_init = energies_ev[0];
    let e_final = energies_ev[energies_ev.len() - 1];
    let e_ts = energies_ev.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some(MlipNebSummary {
        converged: true,
        forward_barrier_ev: (e_ts - e_init).max(0.0),
        reverse_barrier_ev: (e_ts - e_final).max(0.0),
        backend: "pure_rust_neb_interpolation".to_owned(),
    })
}
