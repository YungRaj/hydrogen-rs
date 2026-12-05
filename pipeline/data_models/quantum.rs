//! Named data shapes produced by classical and quantum validation workflows.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Parallel resource configuration for a quantum or atomistic solver invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverExecution {
    /// Number of MPI ranks allocated to the run.
    pub mpi_ranks: usize,
    /// Number of OpenMP threads per rank.
    pub omp_threads: usize,
    /// Number of k-point parallelization pools.
    pub kpoint_pools: usize,
    /// Number of NEB image parallelization groups.
    pub image_groups: usize,
    /// Whether GPU execution is required.
    pub require_gpu: bool,
}

/// Audit record for extending the iteration limit on a restarted NEB calculation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NEBRestartBoundResult {
    /// Path to the updated NEB input or state file.
    pub path: String,
    /// Current NEB iteration count before restart.
    pub current_iteration: usize,
    /// Previous maximum iteration limit.
    pub old_limit: usize,
    /// Updated maximum iteration limit.
    pub new_limit: usize,
    /// SHA-256 digest of the file before modification.
    pub sha256_before: String,
    /// SHA-256 digest of the file after modification.
    pub sha256_after: String,
}

/// Raw outcome and execution metadata from a solver process run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverRunResult {
    /// Whether the solver reached convergence.
    pub converged: bool,
    /// Process exit code returned by the solver.
    pub returncode: i32,
    /// Captured solver stdout/stderr output.
    pub output: String,
    /// Parallel resource configuration used for the run.
    pub execution: SolverExecution,
    /// Whether the solver process exceeded its timeout.
    pub timed_out: bool,
    /// Whether the run executed with GPU acceleration.
    pub gpu_accelerated: bool,
    /// Optional flag indicating whether the run used candidate-specific inputs.
    #[serde(default)]
    pub candidate_specific: Option<bool>,
    /// Optional NEB restart-bound adjustment details.
    #[serde(default)]
    pub restart_bound: Option<NEBRestartBoundResult>,
    /// Optional flag indicating whether execution resumed from a checkpoint.
    #[serde(default)]
    pub checkpoint_restored: Option<bool>,
}

/// Density functional theory (DFT) validation result for a catalyst candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DFTResult {
    /// Human-readable catalyst name.
    pub catalyst_name: String,
    /// Unique catalyst candidate identifier.
    pub candidate_id: String,
    /// Material class label (for example, alloy or oxide).
    pub material_class: String,
    /// Encoded catalyst genome string.
    pub genome: String,
    /// Highest evidence level achieved by this evaluation.
    pub evidence_level: String,
    /// Optional total DFT energy in `[Ry]`.
    #[serde(default, rename = "dft_energy_Ry")]
    pub dft_energy_ry: Option<f64>,
    /// Optional total DFT energy in `[eV]`.
    #[serde(default, rename = "dft_energy_eV")]
    pub dft_energy_ev: Option<f64>,
    /// Optional maximum atomic force in `[Ry/bohr]`.
    #[serde(default, rename = "max_force_Ry_bohr")]
    pub max_force_ry_bohr: Option<f64>,
    /// Optional SCF/relaxation convergence flag.
    #[serde(default)]
    pub converged: Option<bool>,
    /// Optional NEB path convergence flag.
    #[serde(default)]
    pub neb_converged: Option<bool>,
    /// Optional NEB forward activation barrier in `[eV]`.
    #[serde(default, rename = "neb_forward_barrier_eV")]
    pub neb_forward_barrier_ev: Option<f64>,
    /// Optional NEB reverse activation barrier in `[eV]`.
    #[serde(default, rename = "neb_reverse_barrier_eV")]
    pub neb_reverse_barrier_ev: Option<f64>,
    /// Optional NEB reaction-path metric.
    #[serde(default)]
    pub neb_path_metric: Option<f64>,
    /// Optional error message if the DFT calculation failed.
    #[serde(default)]
    pub error: Option<String>,
}

/// Nudged elastic band (NEB) transition-state barrier summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NEBResult {
    /// Whether the NEB calculation converged.
    pub converged: bool,
    /// Optional forward activation barrier in `[eV]`.
    #[serde(rename = "forward_barrier_eV")]
    pub forward_barrier_ev: Option<f64>,
    /// Optional reverse activation barrier in `[eV]`.
    #[serde(rename = "reverse_barrier_eV")]
    pub reverse_barrier_ev: Option<f64>,
    /// Optional reaction-path progress or distance metric.
    pub path_metric: Option<f64>,
    /// Whether the NEB calculation used a candidate-specific geometry.
    pub candidate_specific: bool,
}

/// Variational Quantum Eigensolver (VQE) ground-state calculation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VQEResult {
    /// Computed VQE energy in Hartree (`[Ha]`).
    #[serde(rename = "energy_Ha")]
    pub energy_ha: f64,
    /// Computed VQE energy in `[eV]`.
    #[serde(rename = "energy_eV")]
    pub energy_ev: f64,
    /// Number of qubits in the ansatz circuit.
    pub n_qubits: usize,
    /// Number of variational ansatz layers.
    pub n_layers: usize,
    /// Evidence level associated with this VQE run.
    pub evidence_level: String,
    /// Whether the Hamiltonian was constructed specifically for the candidate.
    pub catalyst_specific_hamiltonian: bool,
    /// Whether the VQE solver passed benchmark validation.
    pub benchmarked: bool,
    /// Optional serialized Hamiltonian metadata and terms.
    #[serde(default)]
    pub hamiltonian: Option<BTreeMap<String, Value>>,
    /// Optional Hartree-Fock reference energy in `[Ha]`.
    #[serde(default, rename = "hf_energy_Ha")]
    pub hf_energy_ha: Option<f64>,
    /// Optional electronic correlation energy in `[eV]`.
    #[serde(default, rename = "correlation_energy_eV")]
    pub correlation_energy_ev: Option<f64>,
}

/// Aggregated oxygen reduction reaction (ORR) ensemble evaluation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ORREnsembleResult {
    /// Whether all expected ensemble cases completed validly.
    pub complete: bool,
    /// Highest evidence level achieved by the ensemble.
    pub evidence_level: String,
    /// Individual intermediate or surface-site case records.
    #[serde(default)]
    pub cases: Vec<BTreeMap<String, Value>>,
    /// Number of valid cases included in the ensemble.
    pub case_count: usize,
    /// Total number of cases expected for a complete ensemble.
    pub expected_cases: usize,
    /// Number of cases that were invalid or incomplete.
    pub invalid_or_incomplete_rows: usize,
    /// Optional computed ORR overpotential in `[V]`.
    #[serde(rename = "orr_overpotential_V")]
    pub orr_overpotential_v: Option<f64>,
    /// Rate- or potential-limiting elementary step identifier.
    pub limiting_step: String,
    /// Estimated ensemble uncertainty in `[V]`.
    #[serde(rename = "uncertainty_V")]
    pub uncertainty_v: f64,
}
