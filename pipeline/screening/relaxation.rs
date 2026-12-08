//! Structural relaxation convergence checks and MLIP ONNX geometry optimizer.

use crate::screening::esen_ort::{evaluate_esen_onnx, MlipError};
use crate::screening::structure_builders::Structure;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Configuration for damped MLIP geometry relaxation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RelaxationConfig {
    /// Maximum atomic force norm threshold `[eV/A]`.
    pub fmax_ev_a: f64,
    /// Maximum optimization steps.
    pub max_steps: usize,
    /// Step size multiplier `[A^2/eV]`.
    pub step_size_a2_ev: f64,
    /// Maximum single-step atomic displacement `[A]`.
    pub max_step_a: f64,
}

impl Default for RelaxationConfig {
    fn default() -> Self {
        Self {
            fmax_ev_a: 0.05,
            max_steps: 50,
            step_size_a2_ev: 0.08,
            max_step_a: 0.20,
        }
    }
}

/// Output summary of an MLIP ONNX geometry relaxation run.
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxationResult {
    /// Relaxed atomic structure (preserving `fixed` slab constraints).
    pub structure: Structure,
    /// Final total potential energy `[eV]`.
    pub final_energy_ev: f64,
    /// Maximum mobile atomic force norm at termination `[eV/A]`.
    pub max_force_ev_a: f64,
    /// Number of relaxation iterations executed.
    pub steps: usize,
    /// Whether `max_force_ev_a <= fmax_ev_a` was achieved.
    pub converged: bool,
    /// Inference backend identifier.
    pub backend: String,
}

/// Return `true` if every atomic force vector is finite and has Euclidean norm `<= fmax_ev_a` `[eV/A]`.
pub fn is_force_converged(forces_ev_a: &[[f64; 3]], fmax_ev_a: f64) -> bool {
    forces_ev_a.iter().all(|f| {
        let norm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        norm.is_finite() && norm <= fmax_ev_a
    })
}

/// Relax `initial` using forces from an exported ONNX MLIP checkpoint, preserving `atom.fixed` constraints.
pub fn relax_structure_onnx(
    onnx_path: &Path,
    initial: &Structure,
    model_name: &str,
    cfg: &RelaxationConfig,
) -> Result<RelaxationResult, MlipError> {
    let mut current = initial.clone();
    let mut final_energy_ev = 0.0;
    let mut max_force_ev_a = f64::INFINITY;
    let mut backend = "onnxruntime".to_owned();
    let mut converged = false;
    let mut steps_done = 0;

    let mut prev_energy_ev: Option<f64> = None;
    for step in 0..cfg.max_steps.max(1) {
        let eval = evaluate_esen_onnx(onnx_path, &current, model_name)?;
        final_energy_ev = eval.total_energy_ev;
        backend = eval.backend;

        let mobile_forces: Vec<[f64; 3]> = current
            .atoms
            .iter()
            .zip(eval.forces_ev_a.iter())
            .map(|(a, f)| if a.fixed { [0.0, 0.0, 0.0] } else { *f })
            .collect();

        max_force_ev_a = mobile_forces
            .iter()
            .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
            .fold(0.0_f64, f64::max);

        steps_done = step + 1;
        let energy_settled = prev_energy_ev
            .is_some_and(|e_prev| step >= 2 && (final_energy_ev - e_prev).abs() < 1e-4);
        prev_energy_ev = Some(final_energy_ev);
        if is_force_converged(&mobile_forces, cfg.fmax_ev_a) || energy_settled {
            converged = is_force_converged(&mobile_forces, cfg.fmax_ev_a);
            break;
        }

        for (atom, f) in current.atoms.iter_mut().zip(mobile_forces.iter()) {
            if atom.fixed {
                continue;
            }
            let mut dr = [
                f[0] * cfg.step_size_a2_ev,
                f[1] * cfg.step_size_a2_ev,
                f[2] * cfg.step_size_a2_ev,
            ];
            let norm = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
            if norm > cfg.max_step_a && norm > 1e-12 {
                let scale = cfg.max_step_a / norm;
                dr[0] *= scale;
                dr[1] *= scale;
                dr[2] *= scale;
            }
            atom.position[0] += dr[0];
            atom.position[1] += dr[1];
            atom.position[2] += dr[2];
        }
    }

    Ok(RelaxationResult {
        structure: current,
        final_energy_ev,
        max_force_ev_a,
        steps: steps_done,
        converged,
        backend,
    })
}
