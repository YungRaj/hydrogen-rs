//! Campaign readiness report assembly.

use crate::data_models::campaigns::{
    ApplicationReadinessReport, CampaignReadinessReport, SixPointReadinessStatus,
};

/// Assemble the overall [`CampaignReadinessReport`] from application reports and six-point status.
pub fn build_readiness_report(
    turquoise_hydrogen: ApplicationReadinessReport,
    fuel_cell: ApplicationReadinessReport,
    six_point_status: SixPointReadinessStatus,
) -> CampaignReadinessReport {
    let c = &six_point_status.criteria;
    let all_criteria = c.complete_search
        && c.validated_champions
        && c.validated_reactor
        && c.validated_pemfc
        && c.defensible_novelty;
    let ready = turquoise_hydrogen.ready
        && fuel_cell.ready
        && six_point_status.ready
        && all_criteria
        && six_point_status.evidence_manifest_valid
        && six_point_status.missing.is_empty()
        && six_point_status.evidence_errors.is_empty()
        && turquoise_hydrogen.failures.is_empty()
        && fuel_cell.failures.is_empty();
    CampaignReadinessReport {
        turquoise_hydrogen,
        fuel_cell,
        ready,
        six_point_status,
    }
}
