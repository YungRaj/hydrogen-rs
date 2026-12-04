//! Named data shapes produced by classical and quantum validation workflows.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverExecution {
    pub mpi_ranks: usize,
    pub omp_threads: usize,
    pub kpoint_pools: usize,
    pub image_groups: usize,
    pub require_gpu: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NEBRestartBoundResult {
    pub path: String,
    pub current_iteration: usize,
    pub old_limit: usize,
    pub new_limit: usize,
    pub sha256_before: String,
    pub sha256_after: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverRunResult {
    pub converged: bool,
    pub returncode: i32,
    pub output: String,
    pub execution: SolverExecution,
    pub timed_out: bool,
    pub gpu_accelerated: bool,
    #[serde(default)]
    pub candidate_specific: Option<bool>,
    #[serde(default)]
    pub restart_bound: Option<NEBRestartBoundResult>,
    #[serde(default)]
    pub checkpoint_restored: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DFTResult {
    pub catalyst_name: String,
    pub candidate_id: String,
    pub material_class: String,
    pub genome: String,
    pub evidence_level: String,
    #[serde(default, rename = "dft_energy_Ry")]
    pub dft_energy_ry: Option<f64>,
    #[serde(default, rename = "dft_energy_eV")]
    pub dft_energy_ev: Option<f64>,
    #[serde(default, rename = "max_force_Ry_bohr")]
    pub max_force_ry_bohr: Option<f64>,
    #[serde(default)]
    pub converged: Option<bool>,
    #[serde(default)]
    pub neb_converged: Option<bool>,
    #[serde(default, rename = "neb_forward_barrier_eV")]
    pub neb_forward_barrier_ev: Option<f64>,
    #[serde(default, rename = "neb_reverse_barrier_eV")]
    pub neb_reverse_barrier_ev: Option<f64>,
    #[serde(default)]
    pub neb_path_metric: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NEBResult {
    pub converged: bool,
    #[serde(rename = "forward_barrier_eV")]
    pub forward_barrier_ev: Option<f64>,
    #[serde(rename = "reverse_barrier_eV")]
    pub reverse_barrier_ev: Option<f64>,
    pub path_metric: Option<f64>,
    pub candidate_specific: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VQEResult {
    #[serde(rename = "energy_Ha")]
    pub energy_ha: f64,
    #[serde(rename = "energy_eV")]
    pub energy_ev: f64,
    pub n_qubits: usize,
    pub n_layers: usize,
    pub evidence_level: String,
    pub catalyst_specific_hamiltonian: bool,
    pub benchmarked: bool,
    #[serde(default)]
    pub hamiltonian: Option<BTreeMap<String, Value>>,
    #[serde(default, rename = "hf_energy_Ha")]
    pub hf_energy_ha: Option<f64>,
    #[serde(default, rename = "correlation_energy_eV")]
    pub correlation_energy_ev: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ORREnsembleResult {
    pub complete: bool,
    pub evidence_level: String,
    #[serde(default)]
    pub cases: Vec<BTreeMap<String, Value>>,
    pub case_count: usize,
    pub expected_cases: usize,
    pub invalid_or_incomplete_rows: usize,
    #[serde(rename = "orr_overpotential_V")]
    pub orr_overpotential_v: Option<f64>,
    pub limiting_step: String,
    #[serde(rename = "uncertainty_V")]
    pub uncertainty_v: f64,
}
