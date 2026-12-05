//! Typed data models shared across pipeline stages, solvers, and persistence.

/// Validated JSON artifact and solver handoff types.
pub mod artifacts;
/// Persisted top-level pipeline state and readiness report models.
pub mod campaigns;
/// Core dependency-free scientific boundary types and enums.
pub mod core;
/// Discovery selection and reactor evaluation records.
pub mod discovery;
/// Evidence, ledger, and calibration scorecard records.
pub mod evidence;
/// Cathode, PEMFC, and stack boundary records.
pub mod fuel_cells;
/// Multi-fidelity campaign plans, queries, and decision records.
pub mod multifidelity;
/// Classical and quantum validation workflow data shapes.
pub mod quantum;
/// Shared data shapes for mode-specific reactor models.
pub mod reactors;
/// Reference validation comparison records.
pub mod reference_validation;
/// Typed payloads exchanged between orchestration stages.
pub mod stages;
/// Full-physics and transport-surrogate exchange records.
pub mod transport;
