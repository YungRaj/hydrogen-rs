//! Supported-Ni(111)/SiO2 filament closure gate.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupportedNiFilamentClosureGateResult {
    pub solids_ranking_authority_accepted: bool,
    pub judge_ok: bool,
    pub pfr_roi_conversion: f64,
    pub pbr_roi_conversion: f64,
    pub fluidized_roi_conversion: f64,
    pub pfr_conversion_ok: bool,
    pub pbr_conversion_ok: bool,
    pub fluidized_conversion_ok: bool,
    pub baker_helveg_carbon_criteria_ok: bool,
    pub ermakova_takenaka_joint_roi_ok: bool,
}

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
