//! Multiphysics solver orchestration, handoff contracts, and case management.

pub mod artifact_store;
pub mod case_preparation;
pub mod executables;
pub mod external_runner;
pub mod model_validation;
pub mod moose_backend;
pub mod physical_case;
pub mod reactor_handoff;
pub mod result_contract;
pub mod screening_cases;
pub mod solver_execution;
pub mod solver_handoff;
