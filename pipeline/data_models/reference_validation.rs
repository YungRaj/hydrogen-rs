//! Typed records for comparing solver outputs with published references.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Solver family against which a reference benchmark is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverFamily {
    /// Quantum ESPRESSO plane-wave DFT solver.
    QuantumEspresso,
    /// CUDA-Q Variational Quantum Eigensolver backend.
    CudaqVqe,
}

/// Origin classification for a validation benchmark value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    /// Measured experimental benchmark data.
    Experiment,
    /// Previously published computational benchmark result.
    PublishedComputation,
}

/// Published experimental or computational reference benchmark record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceObservation {
    /// Unique identifier of the reference benchmark entry.
    pub reference_id: String,
    /// Identifier of the benchmark material or system.
    pub material_id: String,
    /// Physical observable name being compared.
    pub observable: String,
    /// Reference numerical value in `unit`.
    pub value: f64,
    /// Physical unit of `value` and `tolerance`.
    pub unit: String,
    /// Maximum allowed absolute error for validation pass.
    pub tolerance: f64,
    /// Whether the reference comes from experiment or published computation.
    pub reference_kind: ReferenceKind,
    /// Solver family targeted by this benchmark.
    pub solver_family: SolverFamily,
    /// Bibliographic citation for the reference source.
    pub citation: String,
    /// Canonical URL for the reference source.
    pub source_url: String,
    /// Physical and numerical conditions associated with the reference value.
    pub conditions: BTreeMap<String, Value>,
    /// Evaluation protocol identifier.
    pub protocol: String,
    /// Rationale or derivation basis for `tolerance`.
    pub tolerance_basis: String,
}

/// Solver-computed observation paired with provenance for reference comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputedObservation {
    /// Identifier of the target reference benchmark entry.
    pub reference_id: String,
    /// Identifier of the evaluated material or system.
    pub material_id: String,
    /// Physical observable name produced by the solver.
    pub observable: String,
    /// Computed numerical value in `unit`.
    pub value: f64,
    /// Physical unit of `value`.
    pub unit: String,
    /// Solver family that generated this observation.
    pub solver_family: SolverFamily,
    /// Evaluation protocol identifier.
    pub protocol: String,
    /// Nominal benchmark conditions requested for comparison.
    pub conditions: BTreeMap<String, Value>,
    /// Actual calculation conditions recorded by the solver run.
    pub calculation_conditions: BTreeMap<String, Value>,
    /// Whether the underlying solver calculation converged.
    pub converged: bool,
    /// Whether the observation came from a mock/synthetic stub rather than a live solver.
    pub mock: bool,
    /// Whether the calculation used candidate-specific inputs.
    pub candidate_specific: bool,
    /// Whether the solver configuration has been benchmark-verified.
    pub benchmarked: bool,
    /// SHA-256 digest of the backing solver output artifact.
    pub artifact_sha256: String,
}

/// Comparison result checking a computed observation against a reference tolerance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceComparison {
    /// Identifier of the compared reference benchmark entry.
    pub reference_id: String,
    /// Absolute difference between computed and reference values.
    pub absolute_error: f64,
    /// Tolerance threshold applied to `absolute_error`.
    pub tolerance: f64,
    /// Whether the comparison satisfied all validity and tolerance checks.
    pub passed: bool,
}
