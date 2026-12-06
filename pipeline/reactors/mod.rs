//! Reactor models, thermochemistry, Cantera FFI bridges, and parameter sweep modules.

pub mod cantera_ffi;
pub mod carbon_accounting;
pub mod electrochemical_models;
pub mod eligibility;
pub mod equilibrium;
pub mod feedstocks;
pub mod fluidized_bed;
pub mod mechanism_yaml;
/// Gas-only and catalytic surface mechanism generation helpers (re-exported from [`mechanism_yaml`]).
pub mod mechanisms {
    pub use super::mechanism_yaml::write_gas_only_mechanism;
}
pub mod mmbcr;
pub mod modes;
pub mod models;
pub mod ni_filament_closure;
pub mod pbr;
pub mod pfr;
pub mod reactor_core;
pub mod scorecard;
pub mod sweeps;
