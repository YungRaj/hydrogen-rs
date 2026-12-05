//! Supported-Ni(111)/SiO2 filament closure gate.

use serde::{Deserialize, Serialize};

/// Result of evaluating the supported Ni(111)/SiO2 filament closure authority gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupportedNiFilamentClosureGateResult {
    /// Whether solids ranking authority is accepted across all gate checks.
    pub solids_ranking_authority_accepted: bool,
    /// Whether the reference judge catalyst passed its baseline check.
    pub judge_ok: bool,
    /// Plug-flow reactor conversion in the region of interest.
    pub pfr_roi_conversion: f64,
    /// Packed-bed reactor conversion in the region of interest.
    pub pbr_roi_conversion: f64,
    /// Fluidized-bed reactor conversion in the region of interest.
    pub fluidized_roi_conversion: f64,
    /// Whether PFR conversion met `min_roi_conversion` with `judge_ok`.
    pub pfr_conversion_ok: bool,
    /// Whether PBR conversion met `min_roi_conversion` with `judge_ok`.
    pub pbr_conversion_ok: bool,
    /// Whether fluidized-bed conversion met `min_roi_conversion` with `judge_ok`.
    pub fluidized_conversion_ok: bool,
    /// Whether Baker-Helveg carbon encapsulation criteria passed.
    pub baker_helveg_carbon_criteria_ok: bool,
    /// Whether Ermakova-Takenaka joint yield-lifetime ROI criteria passed.
    pub ermakova_takenaka_joint_roi_ok: bool,
}

/// Evaluate the multi-reactor supported-Ni(111)/SiO2 filament closure gate.
pub fn evaluate_supported_ni_filament_closure_gate(
    judge_ok: bool,
    pfr_x: f64,
    pbr_x: f64,
    fluid_x: f64,
    carbon_criteria_ok: bool,
    joint_ok: bool,
    min_roi_conversion: f64,
) -> SupportedNiFilamentClosureGateResult {
    let pfr_ok = judge_ok && pfr_x >= min_roi_conversion;
    let pbr_ok = judge_ok && pbr_x >= min_roi_conversion;
    let fluid_ok = judge_ok && fluid_x >= min_roi_conversion;
    let passed = (pfr_ok || pbr_ok) && pbr_ok && fluid_ok && carbon_criteria_ok && joint_ok;
    SupportedNiFilamentClosureGateResult {
        solids_ranking_authority_accepted: passed,
        judge_ok,
        pfr_roi_conversion: pfr_x,
        pbr_roi_conversion: pbr_x,
        fluidized_roi_conversion: fluid_x,
        pfr_conversion_ok: pfr_ok,
        pbr_conversion_ok: pbr_ok,
        fluidized_conversion_ok: fluid_ok,
        baker_helveg_carbon_criteria_ok: carbon_criteria_ok,
        ermakova_takenaka_joint_roi_ok: joint_ok,
    }
}
