//! DFT validation stage executing QE `pw.x` over selected structures.

use crate::data_models::stages::DFTState;
use crate::screening::structure_builders::{default_magmom, Structure};
use crate::validation::qe_workflows::{run_neb_x, run_pw_x, NebConfig, NebParseResult, QEConfig};
use std::path::Path;

/// Run Quantum ESPRESSO `pw.x` over `structures` under `work_root` and summarize convergence counts.
pub fn run_dft_stage(
    pw_executable: &str,
    work_root: &Path,
    structures: &[(&str, &Structure)],
) -> DFTState {
    run_dft_stage_with_energies(pw_executable, work_root, structures).0
}

/// Run Quantum ESPRESSO `pw.x` over `structures` (in parallel across available CPU cores)
/// and return both `DFTState` and converged `(cid, energy_ev)` pairs in deterministic input order.
pub fn run_dft_stage_with_energies(
    pw_executable: &str,
    work_root: &Path,
    structures: &[(&str, &Structure)],
) -> (DFTState, Vec<(String, f64)>) {
    use rayon::prelude::*;

    let omp_threads = std::env::var("OMP_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4)
        .max(1);
    let avail_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let dft_workers = std::env::var("HYDROGEN_DFT_WORKERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| (avail_cpus / omp_threads).max(1))
        .max(1)
        .min(structures.len().max(1));

    let run_one = |&(cid, st): &(&str, &Structure)| -> (bool, Option<(String, f64)>) {
        let mut qe_cfg = QEConfig::default();
        if std::env::var("QE_NSPIN").is_err() {
            let has_magnetic = st
                .atoms
                .iter()
                .any(|a| a.magmom.abs() > 0.0 || default_magmom(&a.symbol) > 0.0);
            qe_cfg.nspin = if has_magnetic { 2 } else { 1 };
        }
        // Keep reference gas/graphene molecules and clean slabs as fast single-point SCF
        // (unless QE_RELAX_SLABS=1), and during adsorbate relaxation freeze the substrate
        // atoms so BFGS relaxes only the C*/H* adsorbate position without reconstruction drift.
        let mut owned_st: Option<Structure> = None;
        if cid.starts_with("ref_") {
            qe_cfg.calculation = "scf".to_owned();
            if matches!(cid, "ref_H2" | "ref_CH4" | "ref_H2O") {
                qe_cfg.k_points = [1, 1, 1];
            }
        } else if (cid.ends_with("__C")
            || cid.ends_with("__H")
            || cid.ends_with("__O")
            || cid.ends_with("__CH3"))
            && qe_cfg.calculation != "scf"
        {
            let mut frozen = st.clone();
            let ads_atoms = if cid.ends_with("__CH3") { 4 } else { 1 };
            let n = frozen.atoms.len();
            if n > ads_atoms {
                for a in &mut frozen.atoms[..n - ads_atoms] {
                    a.fixed = true;
                }
                for a in &mut frozen.atoms[n - ads_atoms..] {
                    a.fixed = false;
                }
            }
            owned_st = Some(frozen);
        } else if qe_cfg.calculation != "scf"
            && !std::env::var("QE_RELAX_SLABS").is_ok_and(|v| v == "1")
        {
            qe_cfg.calculation = "scf".to_owned();
        }
        let target_st = owned_st.as_ref().unwrap_or(st);
        let safe_cid = cid.replace(['/', '\\'], "_");
        let job_dir = work_root.join(&safe_cid);
        let is_ok = |res: &crate::validation::qe_workflows::QEParseResult, calc: &str| {
            res.converged
                && res.job_done
                && res.total_energy_ev.is_some()
                && (calc == "scf" || res.ionic_converged)
        };
        let first = run_pw_x(pw_executable, &job_dir, target_st, &qe_cfg);
        let allow_warmup = !std::env::var("QE_DISABLE_NSPIN_WARMUP").is_ok_and(|v| v == "1");
        let final_res = match first {
            Ok(ref res) if is_ok(res, &qe_cfg.calculation) => first,
            Ok(ref res) if allow_warmup && qe_cfg.nspin == 2 && !res.converged => {
                // Two-step nspin=1 -> nspin=2 SCF restart rescues oscillating magnetic HEA slabs.
                eprintln!("[dft] {cid} nspin=2 SCF did not converge; retrying via nspin=1 warmup");
                let mut warm_cfg = qe_cfg.clone();
                warm_cfg.calculation = "scf".to_owned();
                warm_cfg.nspin = 1;
                warm_cfg.conv_thr = warm_cfg.conv_thr.max(1.0e-4);
                warm_cfg.disk_io = Some("low".to_owned());
                let _ = run_pw_x(pw_executable, &job_dir, target_st, &warm_cfg);
                let mut retry_cfg = qe_cfg.clone();
                retry_cfg.startingwfc = Some("file".to_owned());
                retry_cfg.disk_io = Some("low".to_owned());
                retry_cfg.mixing_beta = retry_cfg.mixing_beta.min(0.05);
                run_pw_x(pw_executable, &job_dir, target_st, &retry_cfg)
            }
            other => other,
        };
        match final_res {
            Ok(res) if is_ok(&res, &qe_cfg.calculation) => {
                (true, res.total_energy_ev.map(|e| (cid.to_owned(), e)))
            }
            Ok(res) => {
                eprintln!(
                    "[dft] {cid} unconverged (calc={}, scf={}, ionic={}, job_done={}, has_e={})",
                    qe_cfg.calculation,
                    res.converged,
                    res.ionic_converged,
                    res.job_done,
                    res.total_energy_ev.is_some()
                );
                (false, None)
            }
            Err(err) => {
                eprintln!("[dft] {cid} pw.x error: {err}");
                (false, None)
            }
        }
    };

    let outcomes: Vec<(bool, Option<(String, f64)>)> = if dft_workers > 1 {
        if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(dft_workers).build() {
            pool.install(|| structures.par_iter().map(run_one).collect())
        } else {
            structures.iter().map(run_one).collect()
        }
    } else {
        structures.iter().map(run_one).collect()
    };

    let mut n_converged = 0usize;
    let mut n_failed = 0usize;
    let mut energies = Vec::new();
    for (ok, energy) in outcomes {
        if ok {
            n_converged += 1;
            if let Some(pair) = energy {
                energies.push(pair);
            }
        } else {
            n_failed += 1;
        }
    }
    (
        DFTState {
            n_validated: structures.len(),
            n_converged,
            n_failed,
        },
        energies,
    )
}

/// Run Quantum ESPRESSO `neb.x` climbing-image NEB calculations over `(cid, init, final)` endpoint pairs.
pub fn run_dft_neb_stage(
    neb_executable: &str,
    work_root: &Path,
    endpoint_pairs: &[(&str, &Structure, &Structure)],
) -> Vec<(String, NebParseResult)> {
    let n_images = std::env::var("QE_NEB_IMAGES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(7)
        .max(3);
    let nstep_path = std::env::var("QE_NEB_NSTEP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(40)
        .max(5);
    let path_thr = std::env::var("QE_NEB_THR")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.05);

    let mut out = Vec::with_capacity(endpoint_pairs.len());
    for &(cid, init_st, final_st) in endpoint_pairs {
        let mut pw_cfg = QEConfig {
            calculation: "scf".to_owned(),
            ..QEConfig::default()
        };
        if std::env::var("QE_NSPIN").is_err() {
            let has_mag = init_st
                .atoms
                .iter()
                .any(|a| a.magmom.abs() > 0.0 || default_magmom(&a.symbol) > 0.0);
            pw_cfg.nspin = if has_mag { 2 } else { 1 };
        }
        let cfg = NebConfig {
            pw: pw_cfg,
            num_of_images: n_images,
            nstep_path,
            path_thr,
            climbing_image: true,
        };
        let safe_cid = cid.replace(['/', '\\'], "_");
        let job_dir = work_root.join(format!("{safe_cid}__neb"));
        match run_neb_x(neb_executable, &job_dir, &[init_st.clone(), final_st.clone()], &cfg) {
            Ok(res) => out.push((cid.to_owned(), res)),
            Err(err) => {
                eprintln!("[dft-neb] {cid} neb.x error: {err}");
            }
        }
    }
    out
}
