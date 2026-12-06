//! Campaign configuration, execution, active-learning referral, and ledger modules.

/// Campaign CLI defaults and full-physics external solver execution.
pub mod campaign_runner;
/// Campaign ledger tracking evaluated candidate dispositions.
pub mod ledger;
/// Multi-fidelity active-learning referral queue.
pub mod multifidelity;

/// CLI argument parsing & campaign setup helpers (re-exported from [`campaign_runner`]).
pub mod cli_setup {
    pub use super::campaign_runner::default_campaign_config;
}
/// Full-physics campaign execution loop over designed cases (re-exported from [`campaign_runner`]).
pub mod full_physics {
    pub use super::campaign_runner::execute_designed_case;
}
