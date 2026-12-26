//! Catalyst structure construction, MLIP inference, OOD scoring, and multi-objective screening.

/// ONNX Runtime eSen MLIP energy, force, and adsorption thermochemistry evaluator.
pub mod esen_ort;
/// PEMFC cathode membrane & catalyst screening registry.
pub mod fc_cathode_screener;
/// Grand-canonical ORR cathode volcano screener.
pub mod fc_screener;
/// MLIP nudged elastic band (NEB) barrier optimizer.
pub mod mlip_neb;
/// Catalyst multi-objective definitions and element descriptors.
pub mod objectives;
/// Out-of-distribution (OOD) confidence scoring.
pub mod ood;
/// Damped MLIP geometry relaxation.
pub mod relaxation;
/// In-memory candidate evaluation result cache.
pub mod result_cache;
/// Multi-objective Pareto selection, surrogate ranking, branch discovery, and parallel execution.
pub mod selection_and_optimization;
/// Pure-Rust crystal, slab, graphene, and adsorbate structure builders.
pub mod structure_builders;
/// Surface coking, stability routing, dispersion, and batched evaluation.
pub mod surface_screening;
/// Hume-Rothery / Miedema solid-solution synthesizability and CH4 carburization diagnostics.
pub mod synthesizability;
/// Parallel worker supervisor configuration.
pub mod worker_supervisor;

/// Batched surface energy evaluation (re-exported from [`surface_screening`]).
pub mod batched_calculator {
    pub use super::surface_screening::evaluate_batch;
}
/// Branch discovery integration (re-exported from [`selection_and_optimization`]).
pub mod branch_discovery {
    pub use super::selection_and_optimization::discover_branch_champions;
}
/// PEMFC genetic optimizer helpers (re-exported from [`selection_and_optimization`]).
pub mod fc_genetic_optimizer {
    pub use super::selection_and_optimization::select_pareto_cathodes;
}
/// Pyrolysis NSGA-II optimizer helpers (re-exported from [`selection_and_optimization`]).
pub mod genetic_optimizer {
    pub use super::selection_and_optimization::select_pareto_pyrolysis;
}
/// Parallel execution pool (re-exported from [`selection_and_optimization`]).
pub mod gpu_executor {
    pub use super::selection_and_optimization::execute_parallel;
}
/// Screening calculator protocol traits (re-exported from [`surface_screening`]).
pub mod protocols {
    pub use super::surface_screening::SurfaceEnergyCalculator;
}
/// Small-data ridge ranker (re-exported from [`selection_and_optimization`]).
pub mod small_data_ranker {
    pub use super::selection_and_optimization::ridge_predict_linear;
}
/// DFT candidate stage selection (re-exported from [`selection_and_optimization`]).
pub mod stage_selection {
    pub use super::selection_and_optimization::select_top_for_dft;
}
/// Supported nanoparticle dispersion helpers (re-exported from [`surface_screening`]).
pub mod supported_nanoparticle {
    pub use super::surface_screening::dispersion_fraction;
}
/// Surface coking index calculator (re-exported from [`surface_screening`]).
pub mod surface_calculator {
    pub use super::surface_screening::coking_index_ev;
}
/// Surface stability metric routing (re-exported from [`surface_screening`]).
pub mod surface_screener {
    pub use super::surface_screening::stability_metric_ev;
}
