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
    let ready = turquoise_hydrogen.ready && fuel_cell.ready && six_point_status.ready;
    CampaignReadinessReport {
        turquoise_hydrogen,
        fuel_cell,
        ready,
        six_point_status,
    }
}
