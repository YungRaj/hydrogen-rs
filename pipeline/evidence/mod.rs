//! Evidence generation, calibration diagnostics, benchmarks, and readiness audits.

/// Thermochemistry, ORR scaling, volcano activity, molten-metal, and saddle-point cross-checks.
pub mod benchmarks_and_crosschecks;
/// Campaign provenance, manifest verification, prior-art novelty, and pilot audit helpers.
pub mod campaign_audit;
/// Six-point campaign readiness assessment.
pub mod campaign_status;
/// Design-space size and coverage audit across material classes.
pub mod design_space_audit;
/// Experimental literature dataset schema and anti-contamination validation.
pub mod experimental_dataset;
/// Multi-pathway reactor, TEA, and PEMFC scorecard builder.
pub mod multipathway_scorecard;
/// Pyrolysis thermochemistry, effective barrier averaging, and ROC-AUC utilities.
pub mod pyrolysis_benchmark;
/// Combined application and six-point campaign readiness report builder.
pub mod readiness;
/// Markdown campaign summary report generator.
pub mod report_generator;
/// Round-2 active-learning delta-ML calibration statistics.
pub mod round2_calibration;

/// Production campaign qualification gate checks (re-exported from [`campaign_audit`]).
pub mod campaign_qualification {
    pub use super::campaign_audit::is_campaign_qualified;
}
/// Design-space admissibility policy provenance hashing (re-exported from [`campaign_audit`]).
pub mod design_space_provenance {
    pub use super::campaign_audit::design_space_provenance_id;
}
/// Evidence artifact SHA-256 manifest verification (re-exported from [`campaign_audit`]).
pub mod manifest {
    pub use super::campaign_audit::verify_manifest_entries;
}
/// Molten alloy AIMD / MLIP molecular dynamics diagnostics (re-exported from [`benchmarks_and_crosschecks`]).
pub mod molten_md {
    pub use super::benchmarks_and_crosschecks::mean_displacement_a;
}
/// Molten alloy nudged elastic band (NEB) barrier averaging (re-exported from [`benchmarks_and_crosschecks`]).
pub mod molten_neb {
    pub use super::benchmarks_and_crosschecks::molten_neb_effective_barrier_ev;
}
/// Novelty classification ROC-AUC benchmark helpers (re-exported from [`benchmarks_and_crosschecks`]).
pub mod novelty_benchmark {
    pub use super::benchmarks_and_crosschecks::novelty_auc;
}
/// Oxygen reduction reaction (ORR) DFT validation slate eligibility (re-exported from [`benchmarks_and_crosschecks`]).
pub mod orr_dft_slate {
    pub use super::benchmarks_and_crosschecks::is_orr_slate_eligible;
}
/// ORR scaling-relation quality diagnostics (re-exported from [`benchmarks_and_crosschecks`]).
pub mod orr_quality_diagnostic {
    pub use super::benchmarks_and_crosschecks::orr_scaling_residual_ev;
}
/// Pilot campaign pass-rate verification metrics (re-exported from [`campaign_audit`]).
pub mod pilot_benchmark {
    pub use super::campaign_audit::pilot_pass_rate;
}
/// Active-learning policy enrichment ratio diagnostics (re-exported from [`campaign_audit`]).
pub mod policy_pilot {
    pub use super::campaign_audit::policy_enrichment_ratio;
}
/// Prior-art novelty comparison helpers (re-exported from [`campaign_audit`]).
pub mod prior_art {
    pub use super::campaign_audit::is_novel_against_prior_art;
}
/// Canonical JSON SHA-256 provenance hashing for evidence records (re-exported from [`campaign_audit`]).
pub mod provenance {
    pub use super::campaign_audit::record_provenance_sha256;
}
/// First-order saddle-point vibrational frequency checks (re-exported from [`benchmarks_and_crosschecks`]).
pub mod saddle_refinement {
    pub use super::benchmarks_and_crosschecks::is_valid_first_order_saddle;
}
/// Thermochemistry cross-check using Shomate `H2` chemical potential (re-exported from [`benchmarks_and_crosschecks`]).
pub mod thermochemistry_crosscheck {
    pub use super::benchmarks_and_crosschecks::shomate_h2_mu_ev;
}
/// Sabatier volcano exchange-current activity ratio cross-check (re-exported from [`benchmarks_and_crosschecks`]).
pub mod volcano_crosscheck {
    pub use super::benchmarks_and_crosschecks::volcano_activity_ratio;
}
