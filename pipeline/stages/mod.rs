//! Pipeline stage execution modules and boundary contracts.

/// Candidate JSON serialization and loading helpers.
pub mod candidate_io;
/// Stage boundary contracts and progression checks.
pub mod contracts;
/// Quantum ESPRESSO DFT validation stage.
pub mod dft;
/// Parallel branch-search candidate discovery stage.
pub mod discovery;
/// Cathode screening and PEMFC stack simulation stage.
pub mod fuel_cell;
/// End-to-end 6-phase campaign and single-candidate pipeline orchestration.
pub mod orchestration;
/// Single-candidate reactor evaluation stage.
pub mod reactor;
/// Multi-catalyst reactor grid batch evaluation stage.
pub mod reactor_batch;
/// Markdown campaign report generation stage.
pub mod report;
/// VQE multi-reference quantum correction stage.
pub mod vqe;
