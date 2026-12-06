//! Multiphysics solver orchestration, handoff contracts, and case management.

/// Solver artifact store and integrity hashing.
pub mod artifact_store;
/// OpenFOAM and MOOSE case directory and input deck preparation.
pub mod case_preparation;
/// Portable executable resolution across `PATH`, env vars, and conda/micromamba prefixes.
pub mod executables;
/// Fail-closed external solver execution, resource descriptors, and handoff validation.
pub mod external_runner;
/// Reactor model validation helpers.
pub mod model_validation;
/// MOOSE (`moose-opt`) executable resolution and CLI command builder.
pub mod moose_backend;
/// Physical case parameter-provenance checks.
pub mod physical_case;
/// Reactor handoff contract types and builders.
pub mod reactor_handoff;
/// Solver numerics and physical output contracts.
pub mod result_contract;
/// Screening-case preparation helpers.
pub mod screening_cases;

/// Solver execution service descriptors and resource allocation (re-exported from [`external_runner`]).
pub mod solver_execution {
    pub use super::external_runner::default_solver_execution;
}
/// Solver handoff integrity checks (re-exported from [`external_runner`]).
pub mod solver_handoff {
    pub use super::external_runner::{sha256, validate_coupling_state};
}
