//! MLIP / TorchScript / ONNX NEB barrier evaluation boundary (zero Python/PyO3).

use crate::screening::esen_ort::{evaluate_esen_onnx, MlipError};
use crate::screening::structure_builders::Structure;
use crate::validation::neb_path::interpolate_linear_neb_path;
use serde::{Deserialize, Serialize};
use std::path::Path;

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

/// Optimize a nudged elastic band (NEB) path between `initial` and `final_st` using ONNX MLIP forces.
#[allow(clippy::too_many_arguments)]
pub fn run_mlip_neb_onnx(
    onnx_path: &Path,
    initial: &Structure,
    final_st: &Structure,
    n_images: usize,
    spring_k_ev_a2: f64,
    max_steps: usize,
    fmax_ev_a: f64,
    model_name: &str,
) -> Result<MlipNebSummary, MlipError> {
    let mut images = interpolate_linear_neb_path(initial, final_st, n_images.max(3));
    let n = images.len();
    let mut energies = vec![0.0_f64; n];
    let mut converged = false;

    for _step in 0..max_steps.max(1) {
        let mut forces_all = Vec::with_capacity(n);
        for (idx, img) in images.iter().enumerate() {
            let eval = evaluate_esen_onnx(onnx_path, img, model_name)?;
            energies[idx] = eval.total_energy_ev;
            forces_all.push(eval.forces_ev_a);
        }

        let mut max_neb_f = 0.0_f64;
        let mut neb_forces = vec![vec![[0.0_f64; 3]; images[0].atoms.len()]; n];

        for i in 1..(n - 1) {
            let mut tau = Vec::with_capacity(images[i].atoms.len());
            let mut tau_norm2 = 0.0_f64;
            let mut d_next2 = 0.0_f64;
            let mut d_prev2 = 0.0_f64;

            for a in 0..images[i].atoms.len() {
                let dx_n = images[i + 1].atoms[a].position[0] - images[i].atoms[a].position[0];
                let dy_n = images[i + 1].atoms[a].position[1] - images[i].atoms[a].position[1];
                let dz_n = images[i + 1].atoms[a].position[2] - images[i].atoms[a].position[2];
                let dx_p = images[i].atoms[a].position[0] - images[i - 1].atoms[a].position[0];
                let dy_p = images[i].atoms[a].position[1] - images[i - 1].atoms[a].position[1];
                let dz_p = images[i].atoms[a].position[2] - images[i - 1].atoms[a].position[2];
                d_next2 += dx_n * dx_n + dy_n * dy_n + dz_n * dz_n;
                d_prev2 += dx_p * dx_p + dy_p * dy_p + dz_p * dz_p;

                let tx = images[i + 1].atoms[a].position[0] - images[i - 1].atoms[a].position[0];
                let ty = images[i + 1].atoms[a].position[1] - images[i - 1].atoms[a].position[1];
                let tz = images[i + 1].atoms[a].position[2] - images[i - 1].atoms[a].position[2];
                tau_norm2 += tx * tx + ty * ty + tz * tz;
                tau.push([tx, ty, tz]);
            }

            let tau_norm = tau_norm2.sqrt().max(1e-12);
            let mut f_dot_tau = 0.0_f64;
            for a in 0..images[i].atoms.len() {
                tau[a][0] /= tau_norm;
                tau[a][1] /= tau_norm;
                tau[a][2] /= tau_norm;
                if !images[i].atoms[a].fixed {
                    f_dot_tau += forces_all[i][a][0] * tau[a][0]
                        + forces_all[i][a][1] * tau[a][1]
                        + forces_all[i][a][2] * tau[a][2];
                }
            }
            let f_spring = spring_k_ev_a2 * (d_next2.sqrt() - d_prev2.sqrt());

            for a in 0..images[i].atoms.len() {
                if images[i].atoms[a].fixed {
                    continue;
                }
                let fx = forces_all[i][a][0] - f_dot_tau * tau[a][0] + f_spring * tau[a][0];
                let fy = forces_all[i][a][1] - f_dot_tau * tau[a][1] + f_spring * tau[a][1];
                let fz = forces_all[i][a][2] - f_dot_tau * tau[a][2] + f_spring * tau[a][2];
                neb_forces[i][a] = [fx, fy, fz];
                let fnorm = (fx * fx + fy * fy + fz * fz).sqrt();
                if fnorm > max_neb_f {
                    max_neb_f = fnorm;
                }
            }
        }

        if max_neb_f <= fmax_ev_a {
            converged = true;
            break;
        }

        for i in 1..(n - 1) {
            for a in 0..images[i].atoms.len() {
                if images[i].atoms[a].fixed {
                    continue;
                }
                let step = 0.05;
                images[i].atoms[a].position[0] += (neb_forces[i][a][0] * step).clamp(-0.15, 0.15);
                images[i].atoms[a].position[1] += (neb_forces[i][a][1] * step).clamp(-0.15, 0.15);
                images[i].atoms[a].position[2] += (neb_forces[i][a][2] * step).clamp(-0.15, 0.15);
            }
        }
    }

    let mut summary = interpolate_neb_barrier(&energies).unwrap_or(MlipNebSummary {
        converged: false,
        forward_barrier_ev: 0.0,
        reverse_barrier_ev: 0.0,
        backend: "onnxruntime_neb".to_owned(),
    });
    summary.converged = converged;
    summary.backend = "onnxruntime_neb".to_owned();
    Ok(summary)
}
