//! Evidence generation, calibration diagnostics, benchmarks, and readiness audits.

/// Production campaign qualification gate checks.
pub mod campaign_qualification;
/// Six-point campaign readiness assessment.
pub mod campaign_status;
/// Design-space size and coverage audit across material classes.
pub mod design_space_audit;
/// Design-space admissibility policy provenance hashing.
pub mod design_space_provenance;
/// Experimental literature dataset schema and anti-contamination validation.
pub mod experimental_dataset;
/// Evidence artifact SHA-256 manifest verification.
pub mod manifest;
/// Molten alloy AIMD / MLIP molecular dynamics diagnostics.
pub mod molten_md;
/// Molten alloy nudged elastic band (NEB) barrier averaging.
pub mod molten_neb;
/// Multi-pathway reactor, TEA, and PEMFC scorecard builder.
pub mod multipathway_scorecard;
/// Novelty classification ROC-AUC benchmark helpers.
pub mod novelty_benchmark;
/// Oxygen reduction reaction (ORR) DFT validation slate eligibility.
pub mod orr_dft_slate;
/// ORR scaling-relation quality diagnostics.
pub mod orr_quality_diagnostic;
/// Pilot campaign pass-rate verification metrics.
pub mod pilot_benchmark;
/// Active-learning policy enrichment ratio diagnostics.
pub mod policy_pilot;
/// Prior-art novelty comparison helpers.
pub mod prior_art;
/// Canonical JSON SHA-256 provenance hashing for evidence records.
pub mod provenance;
/// Pyrolysis thermochemistry, effective barrier averaging, and ROC-AUC utilities.
pub mod pyrolysis_benchmark;
/// Combined application and six-point campaign readiness report builder.
pub mod readiness;
/// Markdown campaign summary report generator.
pub mod report_generator;
/// Round-2 active-learning delta-ML calibration statistics.
pub mod round2_calibration;
/// First-order saddle-point vibrational frequency checks.
pub mod saddle_refinement;
/// Thermochemistry cross-check using Shomate `H2` chemical potential.
pub mod thermochemistry_crosscheck;
/// Sabatier volcano exchange-current activity ratio cross-check.
pub mod volcano_crosscheck;
