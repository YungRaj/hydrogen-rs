//! Typed representations of validated JSON artifacts and solver handoffs.

use crate::data_models::core::{PathwayModeName, ReactorTypeName};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Feedstock composition and provenance metadata for a physical case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedDocument {
    /// Molar or mass fraction composition keyed by species name.
    pub composition: BTreeMap<String, f64>,
    /// Literature or dataset source for the feed specification.
    pub source: String,
}

/// Kinetic mechanism provenance metadata for a physical case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KineticsDocument {
    /// Literature or mechanism source identifier.
    pub source: String,
}

/// Calibration and holdout-validation configuration for a physical case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationDocument {
    /// Identifiers of cases used to train or calibrate the model.
    pub training_ids: Vec<String>,
    /// Identifiers of held-out cases used to validate the model.
    pub validation_ids: Vec<String>,
    /// Reference dataset or experimental source for calibration data.
    pub source: String,
    /// Name of the evaluation metric used for acceptance checks.
    pub metric: String,
    /// Maximum or target metric threshold required for acceptance.
    pub acceptance_threshold: f64,
    /// Optional flag indicating whether a paired control comparison was included.
    #[serde(default)]
    pub paired_control: Option<bool>,
}

/// Complete physical-case specification for reactor and solver execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicalCaseDocument {
    /// Schema version of the physical-case document.
    pub schema_version: u32,
    /// Whether this document serves as a reusable template rather than a concrete case.
    pub template: bool,
    /// Unique identifier of the catalyst or material candidate.
    pub candidate_id: String,
    /// Canonical methane-conversion pathway mode.
    pub pathway_mode: PathwayModeName,
    /// Canonical reactor type identifier.
    pub reactor_type: ReactorTypeName,
    /// Geometric parameters keyed by unit-annotated field name.
    pub geometry: BTreeMap<String, f64>,
    /// Operating conditions keyed by unit-annotated field name.
    pub operating: BTreeMap<String, f64>,
    /// Physical and transport properties keyed by unit-annotated field name.
    pub properties: BTreeMap<String, f64>,
    /// Sub-model identifiers keyed by model role.
    pub models: BTreeMap<String, String>,
    /// Feedstock composition and source specification.
    pub feed: FeedDocument,
    /// Kinetic mechanism source specification.
    pub kinetics: KineticsDocument,
    /// Provenance citations keyed by parameter name.
    pub parameter_sources: BTreeMap<String, String>,
    /// Calibration and holdout split configuration.
    pub calibration: CalibrationDocument,
    /// Optional electrolyte phase label for electrochemical cases.
    #[serde(default)]
    pub electrolyte_phase: Option<String>,
    /// Optional electrolyte metadata keyed by property name.
    #[serde(default)]
    pub electrolyte: Option<BTreeMap<String, String>>,
}

/// Summary of provenance and holdout integrity derived from a physical case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalCaseSummary {
    /// Schema version of the summarized physical case.
    pub schema_version: u32,
    /// Source identifier for the kinetic mechanism.
    pub kinetics_source: String,
    /// Source identifier for the feed composition.
    pub feed_source: String,
    /// Source identifier for the calibration dataset.
    pub calibration_source: String,
    /// Number of unique training/calibration case IDs.
    pub calibration_count: usize,
    /// Number of unique holdout validation case IDs.
    pub holdout_validation_count: usize,
    /// Whether training and validation ID sets are non-empty and mutually disjoint.
    pub disjoint_holdout: bool,
}

/// Flattened unit-annotated numerical inputs passed to surrogate models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurrogateInputDocument {
    /// Schema version of the surrogate input payload.
    pub schema_version: u32,
    /// Reactor type associated with the surrogate inputs.
    pub reactor_type: ReactorTypeName,
    /// Whether field keys include explicit unit suffixes.
    pub units_in_field_names: bool,
    /// Flattened numeric parameter values keyed by category and field name.
    pub values: BTreeMap<String, f64>,
}

/// Provenance hashes and coupling trace recorded by an external solver run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverProvenanceDocument {
    /// SHA-256 hex digest of the serialized solver input.
    pub input_sha256: String,
    /// Source identifier of the solver model or mechanism.
    pub model_source: String,
    /// Optional SHA-256 hex digest of the MOOSE input file.
    pub moose_input_sha256: Option<String>,
    /// Optional hydrodynamic handoff payload exchanged with downstream solvers.
    pub hydrodynamic_handoff: Option<BTreeMap<String, Value>>,
    /// Per-iteration coupling exchange records observed during the run.
    pub observed_coupling_iterations: Vec<BTreeMap<String, Value>>,
}

/// Validated output artifact produced by an external multiphysics or kinetic solver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalSolverArtifact {
    /// Schema version of the solver artifact.
    pub schema_version: u32,
    /// Unique identifier of the evaluated candidate.
    pub candidate_id: String,
    /// Methane-conversion pathway mode used for the run.
    pub pathway_mode: PathwayModeName,
    /// Reactor type simulated in the run.
    pub reactor_type: ReactorTypeName,
    /// Operating or reference temperature in Kelvin (`[K]`).
    #[serde(rename = "temperature_K")]
    pub temperature_k: f64,
    /// Whether the solver completed all required stages.
    pub complete: bool,
    /// Backend solver versions or identifiers keyed by solver role.
    pub backend_solvers: BTreeMap<String, String>,
    /// Convergence diagnostics reported by the solver.
    pub convergence: BTreeMap<String, Value>,
    /// Scalar physical outputs keyed by metric name.
    pub outputs: BTreeMap<String, f64>,
    /// Cryptographic and coupling provenance metadata.
    pub provenance: SolverProvenanceDocument,
    /// Summary of the underlying physical case and holdout split.
    pub physical_case: PhysicalCaseSummary,
    /// Surrogate-ready input vector extracted from the physical case.
    pub surrogate_inputs: SurrogateInputDocument,
    /// Optional calibration diagnostics attached to the artifact.
    #[serde(default)]
    pub calibration: Option<BTreeMap<String, Value>>,
    /// Optional kinetic mechanism details attached to the artifact.
    #[serde(default)]
    pub mechanism: Option<BTreeMap<String, Value>>,
    /// Optional electrolyte phase label for electrochemical artifacts.
    #[serde(default)]
    pub electrolyte_phase: Option<String>,
    /// Optional solver-coupling summary attached to the artifact.
    #[serde(default)]
    pub solver_coupling: Option<BTreeMap<String, Value>>,
    /// Optional model-validation metrics attached to the artifact.
    #[serde(default)]
    pub model_validation: Option<BTreeMap<String, Value>>,
}

/// Result of validating an external solver artifact on disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ArtifactValidationResult {
    /// Artifact passed all schema and provenance validation checks.
    Valid {
        /// Validation pass flag (`true`).
        valid: bool,
        /// Deserialized and validated solver artifact.
        artifact: ExternalSolverArtifact,
        /// Filesystem path to the validated artifact.
        path: String,
    },
    /// Artifact failed one or more validation checks or could not be parsed.
    Invalid {
        /// Validation pass flag (`false`).
        valid: bool,
        /// Human-readable summary of why validation failed.
        reason: String,
        /// Specific validation check names that failed.
        #[serde(default)]
        failed_checks: Vec<String>,
        /// Optional path to the rejected artifact.
        #[serde(default)]
        path: Option<String>,
        /// Optional underlying parse or I/O error message.
        #[serde(default)]
        error: Option<String>,
    },
}

/// Inlet and outlet totals for checking a conservation budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConservationBalance {
    /// Total conserved quantity entering the domain.
    pub inlet: f64,
    /// Total conserved quantity leaving the domain.
    pub outlet: f64,
}

/// Exchange payload written at each MOOSE-Cantera interface coupling iteration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterfaceExchangeFeedback {
    /// Schema version of the interface feedback document.
    pub schema_version: u32,
    /// Zero- or one-based coupling iteration index.
    pub iteration: u32,
    /// Interface values newly computed during this step.
    pub computed: BTreeMap<String, f64>,
    /// Previous interface values consumed by MOOSE on this step.
    pub moose_values_used: BTreeMap<String, f64>,
    /// Updated parameters handed back to MOOSE for the next step.
    pub moose_parameters: BTreeMap<String, f64>,
}

/// Single mesh-resolution sample in a grid-refinement convergence study.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshRefinementPoint {
    /// Number of computational cells in the mesh.
    pub cells: usize,
    /// Value of the monitored physical observable on this mesh.
    pub observable: f64,
}

/// Mesh-refinement and conservation-budget convergence diagnostics for coupled runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CouplingConvergenceDocument {
    /// Whether both mesh refinement and conservation checks converged.
    pub converged: bool,
    /// Sequence of observables evaluated across successively finer meshes.
    pub mesh_series: Vec<MeshRefinementPoint>,
    /// Relative tolerance used to assess mesh independence.
    pub mesh_tolerance_relative: f64,
    /// Inlet/outlet conservation balances keyed by conserved quantity name.
    pub conservation_budgets: BTreeMap<String, ConservationBalance>,
}

/// File path and content digest of a persisted coupling-feedback artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedbackArtifactDigest {
    /// Path to the serialized feedback JSON file.
    pub path: String,
    /// Canonical JSON SHA-256 hex digest of the feedback payload.
    pub sha256: String,
}

/// State and convergence summary for a single iterative interface-coupling step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CouplingStepState {
    /// Schema version of the coupling step state.
    pub schema_version: u32,
    /// Unique identifier of the candidate under evaluation.
    pub candidate_id: String,
    /// Reactor type label for the coupled simulation.
    pub reactor_type: String,
    /// Operating temperature in Kelvin (`[K]`).
    #[serde(rename = "temperature_K")]
    pub temperature_k: f64,
    /// Coupling iteration number.
    pub iteration: u32,
    /// Maximum relative residual across coupled interface quantities.
    pub residual_relative: f64,
    /// Relative residual threshold required for convergence.
    pub tolerance_relative: f64,
    /// Whether `residual_relative <= tolerance_relative`.
    pub converged: bool,
    /// Location and digest of the written feedback artifact.
    pub feedback_artifact: FeedbackArtifactDigest,
}
