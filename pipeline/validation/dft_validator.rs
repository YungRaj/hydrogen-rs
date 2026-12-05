//! Candidate DFT validator with 3d magnetic seeds and QE `pw.x` execution.

use crate::data_models::quantum::DFTResult;
use crate::screening::structure_builders::{default_magmom, Structure};
use crate::validation::qe_workflows::{run_pw_x, QEConfig};
use std::path::Path;

/// Execute Quantum ESPRESSO `pw.x` on `structure` in `work_dir` and package the outcome as a [`DFTResult`].
pub fn validate_candidate_dft(
    pw_executable: &str,
    work_dir: &Path,
    catalyst_name: &str,
    candidate_id: &str,
    material_class: &str,
    genome: &str,
    structure: &Structure,
) -> DFTResult {
    let has_magnetic = structure
        .atoms
        .iter()
        .any(|a| default_magmom(&a.symbol) > 0.0);
    let mut qe_cfg = QEConfig::default();
    qe_cfg.nspin = if has_magnetic { 2 } else { 1 };
    match run_pw_x(pw_executable, work_dir, structure, &qe_cfg) {
        Ok(res) => DFTResult {
            catalyst_name: catalyst_name.to_owned(),
            candidate_id: candidate_id.to_owned(),
            material_class: material_class.to_owned(),
            genome: genome.to_owned(),
            evidence_level: "dft".to_owned(),
            dft_energy_ry: res.total_energy_ry,
            dft_energy_ev: res.total_energy_ev,
            max_force_ry_bohr: None,
            converged: Some(res.converged && res.job_done),
            neb_converged: None,
            neb_forward_barrier_ev: None,
            neb_reverse_barrier_ev: None,
            neb_path_metric: None,
            error: None,
        },
        Err(err) => DFTResult {
            catalyst_name: catalyst_name.to_owned(),
            candidate_id: candidate_id.to_owned(),
            material_class: material_class.to_owned(),
            genome: genome.to_owned(),
            evidence_level: "dft".to_owned(),
            dft_energy_ry: None,
            dft_energy_ev: None,
            max_force_ry_bohr: None,
            converged: Some(false),
            neb_converged: None,
            neb_forward_barrier_ev: None,
            neb_reverse_barrier_ev: None,
            neb_path_metric: None,
            error: Some(err.to_string()),
        },
    }
}
