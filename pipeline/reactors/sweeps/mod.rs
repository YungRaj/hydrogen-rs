//! Reactor parameter-sweep runners and carbon-deposition criteria evaluators.

/// Carbon-deposition criteria checks for pyrolysis sweeps.
pub mod carbon_criteria;
/// Joint temperature/barrier operating band analysis.
pub mod joint_band;
/// Reactor sweep runner, activation grid, and staged Lagrangian profile helpers.
pub mod runner;

/// Activation energy sweep grid helpers (re-exported from [`runner`]).
pub mod activation {
    pub use super::runner::DEFAULT_E_ACT_GRID_EV;
}
/// Staged Lagrangian reactor integration helpers (re-exported from [`runner`]).
pub mod staged {
    pub use super::runner::run_staged_profile;
}
