//! MLIP / TorchScript / ONNX NEB barrier evaluation boundary (zero Python/PyO3).

use crate::screening::esen_ort::{evaluate_esen_onnx, evaluate_esen_onnx_batch, MlipError};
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

fn check_finite_neb_eval(
    e: f64,
    forces: &[[f64; 3]],
    expected_atoms: usize,
    label: &str,
) -> Result<(), MlipError> {
    if !e.is_finite() {
        return Err(MlipError::Inference(format!("{label}: non-finite energy ({e})")));
    }
    if forces.len() != expected_atoms {
        return Err(MlipError::Inference(format!(
            "{label}: force count mismatch ({} vs {expected_atoms})",
            forces.len()
        )));
    }
    if forces
        .iter()
        .any(|f| !f[0].is_finite() || !f[1].is_finite() || !f[2].is_finite())
    {
        return Err(MlipError::Inference(format!("{label}: non-finite force")));
    }
    Ok(())
}

/// Henkelman-Jonsson energy-weighted upwind NEB tangent over mobile atoms only.
fn compute_upwind_tangent(
    prev: &Structure,
    curr: &Structure,
    next: &Structure,
    e_prev: f64,
    e_curr: f64,
    e_next: f64,
) -> (Vec<[f64; 3]>, f64, f64) {
    let nat = curr.atoms.len();
    let mut tau = vec![[0.0_f64; 3]; nat];
    let mut d_next2 = 0.0_f64;
    let mut d_prev2 = 0.0_f64;
    let mut tau_norm2 = 0.0_f64;

    let (w_plus, w_minus) = if e_next > e_curr && e_curr > e_prev {
        (1.0, 0.0)
    } else if e_prev > e_curr && e_curr > e_next {
        (0.0, 1.0)
    } else {
        let dv_max = (e_next - e_curr).abs().max((e_prev - e_curr).abs());
        let dv_min = (e_next - e_curr).abs().min((e_prev - e_curr).abs());
        if e_next >= e_prev {
            (dv_max, dv_min)
        } else {
            (dv_min, dv_max)
        }
    };
    let use_bisect = (w_plus + w_minus) < 1e-12;

    for a in 0..nat {
        if curr.atoms[a].fixed {
            continue;
        }
        let dx_n = next.atoms[a].position[0] - curr.atoms[a].position[0];
        let dy_n = next.atoms[a].position[1] - curr.atoms[a].position[1];
        let dz_n = next.atoms[a].position[2] - curr.atoms[a].position[2];
        let dx_p = curr.atoms[a].position[0] - prev.atoms[a].position[0];
        let dy_p = curr.atoms[a].position[1] - prev.atoms[a].position[1];
        let dz_p = curr.atoms[a].position[2] - prev.atoms[a].position[2];
        d_next2 += dx_n * dx_n + dy_n * dy_n + dz_n * dz_n;
        d_prev2 += dx_p * dx_p + dy_p * dy_p + dz_p * dz_p;

        let (tx, ty, tz) = if use_bisect {
            (dx_n + dx_p, dy_n + dy_p, dz_n + dz_p)
        } else {
            (
                w_plus * dx_n + w_minus * dx_p,
                w_plus * dy_n + w_minus * dy_p,
                w_plus * dz_n + w_minus * dz_p,
            )
        };
        tau[a] = [tx, ty, tz];
        tau_norm2 += tx * tx + ty * ty + tz * tz;
    }
    let tau_norm = tau_norm2.sqrt().max(1e-12);
    for t in &mut tau {
        t[0] /= tau_norm;
        t[1] /= tau_norm;
        t[2] /= tau_norm;
    }
    (tau, d_next2.sqrt(), d_prev2.sqrt())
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
    if initial.atoms.len() != final_st.atoms.len() {
        return Err(MlipError::Inference(format!(
            "NEB endpoint atom count mismatch: {} vs {}",
            initial.atoms.len(),
            final_st.atoms.len()
        )));
    }
    let mut images = interpolate_linear_neb_path(initial, final_st, n_images.max(3));
    let n = images.len();
    let nat = images[0].atoms.len();
    let mut energies = vec![f64::NAN; n];
    let mut converged = false;

    let mut velocities = vec![vec![[0.0_f64; 3]; nat]; n];
    let mut dt = 0.08_f64;
    let dt_min = 1.0e-3_f64;
    let dt_max = 0.25_f64;
    let mut alpha = 0.1_f64;
    let mut n_pos = 0usize;

    // Fixed endpoints (0 and n-1) never move during NEB; evaluate them once before the loop.
    let (res_init, res_final) = rayon::join(
        || evaluate_esen_onnx(onnx_path, &images[0], model_name),
        || evaluate_esen_onnx(onnx_path, &images[n - 1], model_name),
    );
    let eval_init = res_init?;
    let eval_final = res_final?;
    check_finite_neb_eval(eval_init.total_energy_ev, &eval_init.forces_ev_a, nat, "neb_init")?;
    check_finite_neb_eval(eval_final.total_energy_ev, &eval_final.forces_ev_a, nat, "neb_final")?;
    energies[0] = eval_init.total_energy_ev;
    energies[n - 1] = eval_final.total_energy_ev;

    for _step in 0..max_steps.max(1) {
        use rayon::prelude::*;
        let interior_evals: Vec<Result<_, MlipError>> = images[1..(n - 1)]
            .par_iter()
            .map(|img| evaluate_esen_onnx(onnx_path, img, model_name))
            .collect();
        let mut forces_all: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n);
        forces_all.push(eval_init.forces_ev_a.clone());
        for (offset, res) in interior_evals.into_iter().enumerate() {
            let eval = res?;
            check_finite_neb_eval(eval.total_energy_ev, &eval.forces_ev_a, nat, "neb_int")?;
            energies[offset + 1] = eval.total_energy_ev;
            forces_all.push(eval.forces_ev_a);
        }
        forces_all.push(eval_final.forces_ev_a.clone());

        let mut max_neb_f = 0.0_f64;
        let mut neb_forces = vec![vec![[0.0_f64; 3]; nat]; n];

        for i in 1..(n - 1) {
            let (tau, d_next, d_prev) = compute_upwind_tangent(
                &images[i - 1],
                &images[i],
                &images[i + 1],
                energies[i - 1],
                energies[i],
                energies[i + 1],
            );
            let mut f_dot_tau = 0.0_f64;
            for a in 0..nat {
                if !images[i].atoms[a].fixed {
                    f_dot_tau += forces_all[i][a][0] * tau[a][0]
                        + forces_all[i][a][1] * tau[a][1]
                        + forces_all[i][a][2] * tau[a][2];
                }
            }
            let f_spring = spring_k_ev_a2 * (d_next - d_prev);

            for a in 0..nat {
                if images[i].atoms[a].fixed {
                    continue;
                }
                let fx = forces_all[i][a][0] - f_dot_tau * tau[a][0] + f_spring * tau[a][0];
                let fy = forces_all[i][a][1] - f_dot_tau * tau[a][1] + f_spring * tau[a][1];
                let fz = forces_all[i][a][2] - f_dot_tau * tau[a][2] + f_spring * tau[a][2];
                neb_forces[i][a] = [fx, fy, fz];
                let fnorm = (fx * fx + fy * fy + fz * fz).sqrt();
                if !fnorm.is_finite() {
                    return Err(MlipError::Inference("non-finite NEB force".to_owned()));
                }
                if fnorm > max_neb_f {
                    max_neb_f = fnorm;
                }
            }
        }

        if max_neb_f <= fmax_ev_a {
            converged = true;
            break;
        }

        // FIRE velocity mixing and position step across interior NEB images
        let mut p_val = 0.0_f64;
        let mut v_norm2 = 0.0_f64;
        let mut f_norm2 = 0.0_f64;
        for i in 1..(n - 1) {
            for a in 0..images[i].atoms.len() {
                if images[i].atoms[a].fixed {
                    continue;
                }
                for d in 0..3 {
                    velocities[i][a][d] += dt * neb_forces[i][a][d];
                    p_val += velocities[i][a][d] * neb_forces[i][a][d];
                    v_norm2 += velocities[i][a][d] * velocities[i][a][d];
                    f_norm2 += neb_forces[i][a][d] * neb_forces[i][a][d];
                }
            }
        }
        let v_norm = v_norm2.sqrt();
        let f_norm = f_norm2.sqrt().max(1e-12);
        if p_val > 0.0 {
            n_pos += 1;
            if n_pos > 3 {
                dt = (dt * 1.1).min(dt_max);
                alpha *= 0.99;
            }
            let mix = alpha * (v_norm / f_norm);
            for i in 1..(n - 1) {
                for a in 0..images[i].atoms.len() {
                    if images[i].atoms[a].fixed {
                        continue;
                    }
                    for d in 0..3 {
                        velocities[i][a][d] =
                            (1.0 - alpha) * velocities[i][a][d] + mix * neb_forces[i][a][d];
                    }
                }
            }
        } else {
            n_pos = 0;
            dt = (dt * 0.5).max(dt_min);
            alpha = 0.1;
            for i in 1..(n - 1) {
                for v in &mut velocities[i] {
                    *v = [0.0, 0.0, 0.0];
                }
            }
        }
        for i in 1..(n - 1) {
            for a in 0..images[i].atoms.len() {
                if images[i].atoms[a].fixed {
                    continue;
                }
                for d in 0..3 {
                    images[i].atoms[a].position[d] +=
                        (dt * velocities[i][a][d]).clamp(-0.20, 0.20);
                }
            }
        }
    }

    let mut summary = interpolate_neb_barrier(&energies).ok_or_else(|| {
        MlipError::Inference("NEB produced incomplete or non-finite energy profile".to_owned())
    })?;
    summary.converged = converged;
    summary.backend = "onnxruntime_neb".to_owned();
    Ok(summary)
}

/// Optimize multiple NEB `(initial, final)` pairs in lock-step using batched ONNX MLIP inference,
/// evaluating all fixed endpoints once and packing all active interior images per FIRE step.
#[allow(clippy::too_many_arguments)]
pub fn run_mlip_neb_onnx_batch(
    onnx_path: &Path,
    pairs: &[(Structure, Structure)],
    n_images: usize,
    spring_k_ev_a2: f64,
    max_steps: usize,
    fmax_ev_a: f64,
    model_name: &str,
) -> Vec<Result<MlipNebSummary, MlipError>> {
    let k = pairs.len();
    if k == 0 {
        return Vec::new();
    }
    let n = n_images.max(3);
    let n_int = n - 2;
    let mut bands: Vec<Vec<Structure>> = pairs
        .iter()
        .map(|(init, fin)| interpolate_linear_neb_path(init, fin, n))
        .collect();
    let mut energies: Vec<Vec<f64>> = vec![vec![f64::NAN; n]; k];
    let mut init_forces: Vec<Vec<[f64; 3]>> = Vec::with_capacity(k);
    let mut final_forces: Vec<Vec<[f64; 3]>> = Vec::with_capacity(k);
    let mut converged = vec![false; k];
    let mut done = vec![false; k];
    let mut errors: Vec<Option<String>> = pairs
        .iter()
        .map(|(init, fin)| {
            (init.atoms.len() != fin.atoms.len()).then(|| {
                format!(
                    "NEB endpoint atom count mismatch: {} vs {}",
                    init.atoms.len(),
                    fin.atoms.len()
                )
            })
        })
        .collect();
    for b_idx in 0..k {
        if errors[b_idx].is_some() {
            done[b_idx] = true;
        }
    }

    // Evaluate all 2*K fixed endpoints in a single batched forward pass.
    let ep_refs: Vec<&Structure> = bands
        .iter()
        .flat_map(|b| [&b[0], &b[n - 1]])
        .collect();
    let ep_evals = match evaluate_esen_onnx_batch(onnx_path, &ep_refs, model_name) {
        Ok(v) if v.len() == 2 * k => v,
        Ok(v) => {
            return (0..k)
                .map(|_| {
                    Err(MlipError::Inference(format!(
                        "batched NEB endpoints returned {} for {}",
                        v.len(),
                        2 * k
                    )))
                })
                .collect();
        }
        Err(e) => {
            let msg = e.to_string();
            return (0..k).map(|_| Err(MlipError::Inference(msg.clone()))).collect();
        }
    };
    let mut ep_iter = ep_evals.into_iter();
    for b_idx in 0..k {
        let e0 = ep_iter.next().expect("init endpoint eval");
        let e1 = ep_iter.next().expect("final endpoint eval");
        energies[b_idx][0] = e0.total_energy_ev;
        energies[b_idx][n - 1] = e1.total_energy_ev;
        init_forces.push(e0.forces_ev_a);
        final_forces.push(e1.forces_ev_a);
    }

    let mut velocities: Vec<Vec<Vec<[f64; 3]>>> = bands
        .iter()
        .map(|b| vec![vec![[0.0_f64; 3]; b[0].atoms.len()]; n])
        .collect();
    let mut dt = vec![0.08_f64; k];
    let dt_min = 1.0e-3_f64;
    let dt_max = 0.25_f64;
    let mut alpha = vec![0.1_f64; k];
    let mut n_pos = vec![0usize; k];

    for _step in 0..max_steps.max(1) {
        let active: Vec<usize> = (0..k).filter(|&b| !done[b]).collect();
        if active.is_empty() {
            break;
        }
        let int_refs: Vec<&Structure> = active
            .iter()
            .flat_map(|&b| bands[b][1..(n - 1)].iter())
            .collect();
        let evals = match evaluate_esen_onnx_batch(onnx_path, &int_refs, model_name) {
            Ok(v) if v.len() == int_refs.len() => v,
            Ok(v) => {
                let msg = format!(
                    "batched NEB interior returned {} for {}",
                    v.len(),
                    int_refs.len()
                );
                for b in active {
                    if errors[b].is_none() {
                        errors[b] = Some(msg.clone());
                    }
                    done[b] = true;
                }
                break;
            }
            Err(e) => {
                let msg = e.to_string();
                for b in active {
                    if errors[b].is_none() {
                        errors[b] = Some(msg.clone());
                    }
                    done[b] = true;
                }
                break;
            }
        };
        let mut ev_iter = evals.into_iter();
        for b in active {
            let images = &mut bands[b];
            let nat = images[0].atoms.len();
            let mut forces_all: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n);
            forces_all.push(init_forces[b].clone());
            for j in 0..n_int {
                let ev = ev_iter.next().expect("interior eval");
                energies[b][j + 1] = ev.total_energy_ev;
                forces_all.push(ev.forces_ev_a);
            }
            forces_all.push(final_forces[b].clone());

            let mut max_neb_f = 0.0_f64;
            let mut neb_forces = vec![vec![[0.0_f64; 3]; nat]; n];
            let mut bad_band = !energies[b].iter().all(|e| e.is_finite());
            for i in 1..(n - 1) {
                if bad_band || forces_all[i].len() != nat {
                    bad_band = true;
                    break;
                }
                let (tau, d_next, d_prev) = compute_upwind_tangent(
                    &images[i - 1],
                    &images[i],
                    &images[i + 1],
                    energies[b][i - 1],
                    energies[b][i],
                    energies[b][i + 1],
                );
                let mut f_dot_tau = 0.0_f64;
                for a in 0..nat {
                    if !images[i].atoms[a].fixed {
                        f_dot_tau += forces_all[i][a][0] * tau[a][0]
                            + forces_all[i][a][1] * tau[a][1]
                            + forces_all[i][a][2] * tau[a][2];
                    }
                }
                let f_spring = spring_k_ev_a2 * (d_next - d_prev);
                for a in 0..nat {
                    if images[i].atoms[a].fixed {
                        continue;
                    }
                    let fx = forces_all[i][a][0] - f_dot_tau * tau[a][0] + f_spring * tau[a][0];
                    let fy = forces_all[i][a][1] - f_dot_tau * tau[a][1] + f_spring * tau[a][1];
                    let fz = forces_all[i][a][2] - f_dot_tau * tau[a][2] + f_spring * tau[a][2];
                    neb_forces[i][a] = [fx, fy, fz];
                    let fnorm = (fx * fx + fy * fy + fz * fz).sqrt();
                    if !fnorm.is_finite() {
                        bad_band = true;
                        break;
                    }
                    if fnorm > max_neb_f {
                        max_neb_f = fnorm;
                    }
                }
            }
            if bad_band {
                errors[b] = Some("non-finite energy/force or force-count mismatch in NEB band".to_owned());
                done[b] = true;
                continue;
            }
            if max_neb_f <= fmax_ev_a {
                converged[b] = true;
                done[b] = true;
                continue;
            }
            let mut p_val = 0.0_f64;
            let mut v_norm2 = 0.0_f64;
            let mut f_norm2 = 0.0_f64;
            for i in 1..(n - 1) {
                for a in 0..nat {
                    if images[i].atoms[a].fixed {
                        continue;
                    }
                    for d in 0..3 {
                        velocities[b][i][a][d] += dt[b] * neb_forces[i][a][d];
                        p_val += velocities[b][i][a][d] * neb_forces[i][a][d];
                        v_norm2 += velocities[b][i][a][d] * velocities[b][i][a][d];
                        f_norm2 += neb_forces[i][a][d] * neb_forces[i][a][d];
                    }
                }
            }
            if p_val > 0.0 {
                n_pos[b] += 1;
                if n_pos[b] > 3 {
                    dt[b] = (dt[b] * 1.1).min(dt_max);
                    alpha[b] *= 0.99;
                }
                let mix = alpha[b] * (v_norm2.sqrt() / f_norm2.sqrt().max(1e-12));
                for i in 1..(n - 1) {
                    for a in 0..nat {
                        if images[i].atoms[a].fixed {
                            continue;
                        }
                        for d in 0..3 {
                            velocities[b][i][a][d] =
                                (1.0 - alpha[b]) * velocities[b][i][a][d] + mix * neb_forces[i][a][d];
                        }
                    }
                }
            } else {
                n_pos[b] = 0;
                dt[b] = (dt[b] * 0.5).max(dt_min);
                alpha[b] = 0.1;
                for i in 1..(n - 1) {
                    for v in &mut velocities[b][i] {
                        *v = [0.0, 0.0, 0.0];
                    }
                }
            }
            for i in 1..(n - 1) {
                for a in 0..nat {
                    if images[i].atoms[a].fixed {
                        continue;
                    }
                    for d in 0..3 {
                        images[i].atoms[a].position[d] +=
                            (dt[b] * velocities[b][i][a][d]).clamp(-0.20, 0.20);
                    }
                }
            }
        }
    }

    (0..k)
        .map(|b| {
            if let Some(ref msg) = errors[b] {
                return Err(MlipError::Inference(msg.clone()));
            }
            if !energies[b].iter().all(|e| e.is_finite()) {
                return Err(MlipError::Inference(
                    "batched NEB did not evaluate all interior images".to_owned(),
                ));
            }
            let mut summary = interpolate_neb_barrier(&energies[b]).ok_or_else(|| {
                MlipError::Inference("batched NEB energy interpolation failed".to_owned())
            })?;
            summary.converged = converged[b];
            summary.backend = "onnxruntime_neb_batched".to_owned();
            Ok(summary)
        })
        .collect()
}

/// Detailed Climbing-Image NEB (CI-NEB) output returning optimized image geometries & profile.
#[derive(Debug, Clone)]
pub struct MlipCiNebDetailed {
    /// Whether `max_neb_f <= fmax_ev_a` was achieved.
    pub converged: bool,
    /// Optimized path images `[IS, ..., TS, ..., FS]`.
    pub images: Vec<Structure>,
    /// Potential energy of each image `[eV]`.
    pub energies_ev: Vec<f64>,
    /// Index of the highest-energy interior saddle-point image (`1..n-1`).
    pub ts_index: usize,
    /// Forward activation barrier `E(TS) - E(IS)` `[eV]`.
    pub forward_barrier_ev: f64,
    /// Reverse activation barrier `E(TS) - E(FS)` `[eV]`.
    pub reverse_barrier_ev: f64,
}

/// Run a Climbing-Image NEB (CI-NEB) optimization between `initial` and `final_st` using batched
/// ONNX MLIP inference and FIRE dynamics, returning all optimized images and the saddle geometry.
#[allow(clippy::too_many_arguments)]
pub fn run_ci_neb_detailed_onnx(
    onnx_path: &Path,
    initial: &Structure,
    final_st: &Structure,
    n_images: usize,
    spring_k_ev_a2: f64,
    pre_climb_steps: usize,
    climb_steps: usize,
    fmax_ev_a: f64,
    model_name: &str,
) -> Result<MlipCiNebDetailed, MlipError> {
    if initial.atoms.len() != final_st.atoms.len() {
        return Err(MlipError::Inference(format!(
            "CI-NEB endpoint atom count mismatch: {} vs {}",
            initial.atoms.len(),
            final_st.atoms.len()
        )));
    }
    let n = n_images.max(3);
    let nat = initial.atoms.len();
    let mut images = interpolate_linear_neb_path(initial, final_st, n);
    let mut energies = vec![f64::NAN; n];

    let ep = evaluate_esen_onnx_batch(onnx_path, &[&images[0], &images[n - 1]], model_name)?;
    check_finite_neb_eval(ep[0].total_energy_ev, &ep[0].forces_ev_a, nat, "ci_neb_init")?;
    check_finite_neb_eval(ep[1].total_energy_ev, &ep[1].forces_ev_a, nat, "ci_neb_final")?;
    energies[0] = ep[0].total_energy_ev;
    energies[n - 1] = ep[1].total_energy_ev;

    let mut velocities = vec![vec![[0.0_f64; 3]; nat]; n];
    let mut dt = 0.05_f64;
    let mut alpha = 0.1_f64;
    let mut n_pos = 0usize;
    let mut converged = false;
    let total_steps = pre_climb_steps + climb_steps.max(1);

    for step in 0..total_steps {
        let climbing = step >= pre_climb_steps;
        let int_refs: Vec<&Structure> = images[1..(n - 1)].iter().collect();
        let evals = evaluate_esen_onnx_batch(onnx_path, &int_refs, model_name)?;
        let mut forces_all: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n);
        forces_all.push(ep[0].forces_ev_a.clone());
        for (offset, ev) in evals.into_iter().enumerate() {
            check_finite_neb_eval(ev.total_energy_ev, &ev.forces_ev_a, nat, "ci_neb_int")?;
            energies[offset + 1] = ev.total_energy_ev;
            forces_all.push(ev.forces_ev_a);
        }
        forces_all.push(ep[1].forces_ev_a.clone());

        let ci_idx = (1..(n - 1))
            .max_by(|&a, &b| energies[a].total_cmp(&energies[b]))
            .unwrap_or(1);

        let mut max_neb_f = 0.0_f64;
        let mut neb_forces = vec![vec![[0.0_f64; 3]; nat]; n];
        for i in 1..(n - 1) {
            let (tau, d_next, d_prev) = compute_upwind_tangent(
                &images[i - 1],
                &images[i],
                &images[i + 1],
                energies[i - 1],
                energies[i],
                energies[i + 1],
            );
            let mut f_dot_tau = 0.0_f64;
            for a in 0..nat {
                if !images[i].atoms[a].fixed {
                    f_dot_tau += forces_all[i][a][0] * tau[a][0]
                        + forces_all[i][a][1] * tau[a][1]
                        + forces_all[i][a][2] * tau[a][2];
                }
            }
            let f_spring = spring_k_ev_a2 * (d_next - d_prev);
            let is_ci = climbing && i == ci_idx;
            for a in 0..nat {
                if images[i].atoms[a].fixed {
                    continue;
                }
                let (fx, fy, fz) = if is_ci {
                    // Henkelman-Jonsson climbing image: F_CI = F - 2 (F . tau) tau
                    (
                        forces_all[i][a][0] - 2.0 * f_dot_tau * tau[a][0],
                        forces_all[i][a][1] - 2.0 * f_dot_tau * tau[a][1],
                        forces_all[i][a][2] - 2.0 * f_dot_tau * tau[a][2],
                    )
                } else {
                    (
                        forces_all[i][a][0] - f_dot_tau * tau[a][0] + f_spring * tau[a][0],
                        forces_all[i][a][1] - f_dot_tau * tau[a][1] + f_spring * tau[a][1],
                        forces_all[i][a][2] - f_dot_tau * tau[a][2] + f_spring * tau[a][2],
                    )
                };
                neb_forces[i][a] = [fx, fy, fz];
                let fnm = (fx * fx + fy * fy + fz * fz).sqrt();
                if fnm > max_neb_f {
                    max_neb_f = fnm;
                }
            }
        }
        if climbing && max_neb_f <= fmax_ev_a {
            converged = true;
            break;
        }
        let mut p_val = 0.0_f64;
        let mut v2 = 0.0_f64;
        let mut f2 = 0.0_f64;
        for i in 1..(n - 1) {
            for a in 0..nat {
                if images[i].atoms[a].fixed {
                    continue;
                }
                for d in 0..3 {
                    velocities[i][a][d] += dt * neb_forces[i][a][d];
                    p_val += velocities[i][a][d] * neb_forces[i][a][d];
                    v2 += velocities[i][a][d] * velocities[i][a][d];
                    f2 += neb_forces[i][a][d] * neb_forces[i][a][d];
                }
            }
        }
        if p_val > 0.0 {
            n_pos += 1;
            if n_pos > 3 {
                dt = (dt * 1.1).min(0.15);
                alpha *= 0.99;
            }
            let mix = alpha * (v2.sqrt() / f2.sqrt().max(1e-12));
            for i in 1..(n - 1) {
                for a in 0..nat {
                    if images[i].atoms[a].fixed {
                        continue;
                    }
                    for d in 0..3 {
                        velocities[i][a][d] =
                            (1.0 - alpha) * velocities[i][a][d] + mix * neb_forces[i][a][d];
                    }
                }
            }
        } else {
            n_pos = 0;
            dt = (dt * 0.5).max(1e-3);
            alpha = 0.1;
            for i in 1..(n - 1) {
                for v in &mut velocities[i] {
                    *v = [0.0; 3];
                }
            }
        }
        for i in 1..(n - 1) {
            for a in 0..nat {
                if images[i].atoms[a].fixed {
                    continue;
                }
                for d in 0..3 {
                    images[i].atoms[a].position[d] +=
                        (dt * velocities[i][a][d]).clamp(-0.08, 0.08);
                }
            }
        }
    }

    let ts_index = (1..(n - 1))
        .max_by(|&a, &b| energies[a].total_cmp(&energies[b]))
        .unwrap_or(1);
    let forward_barrier_ev = (energies[ts_index] - energies[0]).max(0.0);
    let reverse_barrier_ev = (energies[ts_index] - energies[n - 1]).max(0.0);
    Ok(MlipCiNebDetailed {
        converged,
        images,
        energies_ev: energies,
        ts_index,
        forward_barrier_ev,
        reverse_barrier_ev,
    })
}
