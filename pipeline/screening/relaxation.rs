//! Structural relaxation convergence checks and MLIP ONNX geometry optimizer.

use crate::screening::esen_ort::{evaluate_esen_onnx, evaluate_esen_onnx_batch, MlipError};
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
            step_size_a2_ev: 0.05,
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
    let max_steps = cfg.max_steps.max(1);
    for step in 0..max_steps {
        let eval = evaluate_esen_onnx(onnx_path, &current, model_name)?;
        if !eval.total_energy_ev.is_finite() {
            return Err(MlipError::Inference(format!(
                "non-finite energy ({}) during relaxation step {step}",
                eval.total_energy_ev
            )));
        }
        if eval.forces_ev_a.len() != current.atoms.len() {
            return Err(MlipError::Inference(format!(
                "force count mismatch: got {}, expected {}",
                eval.forces_ev_a.len(),
                current.atoms.len()
            )));
        }
        final_energy_ev = eval.total_energy_ev;
        backend = eval.backend;

        let mut mobile_forces = Vec::with_capacity(current.atoms.len());
        max_force_ev_a = 0.0_f64;
        for (a, f) in current.atoms.iter().zip(eval.forces_ev_a.iter()) {
            let mf = if a.fixed { [0.0, 0.0, 0.0] } else { *f };
            let fnorm = (mf[0] * mf[0] + mf[1] * mf[1] + mf[2] * mf[2]).sqrt();
            if !fnorm.is_finite() {
                return Err(MlipError::Inference(format!(
                    "non-finite force during relaxation step {step}"
                )));
            }
            if fnorm > max_force_ev_a {
                max_force_ev_a = fnorm;
            }
            mobile_forces.push(mf);
        }

        steps_done = step + 1;
        let energy_settled = prev_energy_ev.is_some_and(|e_prev| {
            step >= 2 && (final_energy_ev - e_prev).abs() < 1e-4 && max_force_ev_a <= 0.5
        });
        prev_energy_ev = Some(final_energy_ev);
        let f_conv = is_force_converged(&mobile_forces, cfg.fmax_ev_a);
        if f_conv || energy_settled || step + 1 >= max_steps {
            converged = f_conv;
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

/// Relax multiple `initials` in lock-step using batched ONNX MLIP inference, dropping
/// converged structures from subsequent steps so GPU batch sizes stay tight.
pub fn relax_structures_onnx_batch(
    onnx_path: &Path,
    initials: &[&Structure],
    model_name: &str,
    cfgs: &[RelaxationConfig],
) -> Vec<Result<RelaxationResult, MlipError>> {
    let k = initials.len();
    if k == 0 {
        return Vec::new();
    }
    let mut states: Vec<Structure> = initials.iter().map(|s| (*s).clone()).collect();
    let mut energies = vec![0.0_f64; k];
    let mut prev_energies: Vec<Option<f64>> = vec![None; k];
    let mut max_forces = vec![f64::INFINITY; k];
    let mut backends = vec!["onnxruntime".to_owned(); k];
    let mut converged = vec![false; k];
    let mut steps_done = vec![0usize; k];
    let mut done = vec![false; k];
    let mut errors: Vec<Option<String>> = vec![None; k];

    let max_global_steps = (0..k)
        .map(|i| cfgs.get(i).copied().unwrap_or_default().max_steps.max(1))
        .max()
        .unwrap_or(1);

    for step in 0..max_global_steps {
        let active: Vec<usize> = (0..k)
            .filter(|&i| {
                !done[i] && step < cfgs.get(i).copied().unwrap_or_default().max_steps.max(1)
            })
            .collect();
        if active.is_empty() {
            break;
        }
        let active_refs: Vec<&Structure> = active.iter().map(|&i| &states[i]).collect();
        let evals = match evaluate_esen_onnx_batch(onnx_path, &active_refs, model_name) {
            Ok(v) if v.len() == active.len() => v,
            Ok(v) => {
                let msg = format!(
                    "batched MLIP returned {} outputs for {} inputs",
                    v.len(),
                    active.len()
                );
                for i in active {
                    errors[i] = Some(msg.clone());
                    done[i] = true;
                }
                break;
            }
            Err(e) => {
                let msg = e.to_string();
                for i in active {
                    errors[i] = Some(msg.clone());
                    done[i] = true;
                }
                break;
            }
        };

        for (pos, eval) in active.into_iter().zip(evals.into_iter()) {
            let cfg = cfgs.get(pos).copied().unwrap_or_default();
            if !eval.total_energy_ev.is_finite()
                || eval.forces_ev_a.len() != states[pos].atoms.len()
            {
                errors[pos] = Some(format!(
                    "invalid batch relaxation output (E={}, forces={}, atoms={})",
                    eval.total_energy_ev,
                    eval.forces_ev_a.len(),
                    states[pos].atoms.len()
                ));
                done[pos] = true;
                continue;
            }
            energies[pos] = eval.total_energy_ev;
            backends[pos] = eval.backend;
            let mut mobile_forces = Vec::with_capacity(states[pos].atoms.len());
            let mut fmax_local = 0.0_f64;
            let mut non_finite = false;
            for (a, f) in states[pos].atoms.iter().zip(eval.forces_ev_a.iter()) {
                let mf = if a.fixed { [0.0, 0.0, 0.0] } else { *f };
                let fnorm = (mf[0] * mf[0] + mf[1] * mf[1] + mf[2] * mf[2]).sqrt();
                if !fnorm.is_finite() {
                    non_finite = true;
                    break;
                }
                if fnorm > fmax_local {
                    fmax_local = fnorm;
                }
                mobile_forces.push(mf);
            }
            if non_finite {
                errors[pos] = Some(format!("non-finite force during batch step {step}"));
                done[pos] = true;
                continue;
            }
            max_forces[pos] = fmax_local;
            steps_done[pos] = step + 1;
            let energy_settled = prev_energies[pos]
                .is_some_and(|ep| step >= 2 && (energies[pos] - ep).abs() < 1e-4 && fmax_local <= 0.5);
            prev_energies[pos] = Some(energies[pos]);
            let f_conv = is_force_converged(&mobile_forces, cfg.fmax_ev_a);
            if f_conv || energy_settled || step + 1 >= cfg.max_steps.max(1) {
                converged[pos] = f_conv;
                done[pos] = true;
                continue;
            }
            for (atom, f) in states[pos].atoms.iter_mut().zip(mobile_forces.iter()) {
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
    }

    (0..k)
        .map(|i| {
            if let Some(ref msg) = errors[i] {
                Err(MlipError::Inference(msg.clone()))
            } else {
                Ok(RelaxationResult {
                    structure: states[i].clone(),
                    final_energy_ev: energies[i],
                    max_force_ev_a: max_forces[i],
                    steps: steps_done[i],
                    converged: converged[i],
                    backend: backends[i].clone(),
                })
            }
        })
        .collect()
}
