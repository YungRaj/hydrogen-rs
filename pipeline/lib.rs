//! Hydrogen Rust pipeline — pure-Rust core with zero PyO3.

/// Campaign orchestration definitions and presets.
pub mod campaigns;
/// Core candidate, property, and simulation data models.
pub mod data_models;
/// Techno-economic analysis (TEA) and cost modeling.
pub mod economics;
/// Electrochemical kinetics, overpotential, and catalyst descriptors.
pub mod electrochemistry;
/// Campaign evidence generation, audits, and readiness diagnostics.
pub mod evidence;
/// Fuel-cell polarization, stack sizing, and reactor coupling.
pub mod fuel_cell;
/// Input/output loaders, serializers, and artifact helpers.
pub mod io;
/// Chemical reactor thermodynamics, kinetics, and CFD bridges.
pub mod reactors;
/// High-throughput screening filters and scoring functions.
pub mod screening;
/// Indexed candidate design space and search utilities.
pub mod search;
/// Atomistic, MLIP, and molecular simulation interfaces.
pub mod simulation;
/// End-to-end pipeline stage contracts and execution drivers.
pub mod stages;
/// Mass, heat, and momentum transport correlations.
pub mod transport;
/// Shared physical constants, kinetics, ORR CHE overpotential, and element safety filters.
pub mod utils;
/// Quantum, transition-state, and viability validation modules.
pub mod validation;
