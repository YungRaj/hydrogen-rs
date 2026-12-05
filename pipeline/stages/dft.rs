//! DFT validation stage executing QE `pw.x` over selected structures.

use crate::data_models::stages::DFTState;
use crate::screening::structure_builders::{default_magmom, Structure};
use crate::validation::qe_workflows::{run_pw_x, QEConfig};
use std::path::Path;

/// Run Quantum ESPRESSO `pw.x` over `structures` under `work_root` and summarize convergence counts.
pub fn run_dft_stage(
    pw_executable: &str,
    work_root: &Path,
    structures: &[(&str, &Structure)],
) -> DFTState {
    let mut n_converged = 0usize;
    let mut n_failed = 0usize;
    for &(cid, st) in structures {
        let mut qe_cfg = QEConfig::default();
        let has_magnetic = st.atoms.iter().any(|a| default_magmom(&a.symbol) > 0.0);
        qe_cfg.nspin = if has_magnetic { 2 } else { 1 };
        match run_pw_x(pw_executable, &work_root.join(cid), st, &qe_cfg) {
            Ok(res) if res.converged && res.job_done => n_converged += 1,
            Ok(_) => n_failed += 1,
            Err(err) => {
                eprintln!("[dft] {cid} pw.x error: {err}");
                n_failed += 1;
            }
        }
    }
    DFTState {
        n_validated: structures.len(),
        n_converged,
        n_failed,
    }
}
