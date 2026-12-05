//! Six-point campaign readiness assessment.

use crate::data_models::campaigns::{SixPointCriteriaStatus, SixPointReadinessStatus};

/// Evaluate campaign readiness from `criteria` and `evidence_errors`, listing any missing gates.
pub fn assess_campaign(
    criteria: SixPointCriteriaStatus,
    evidence_errors: Vec<String>,
) -> SixPointReadinessStatus {
    let mut missing = Vec::new();
    if !criteria.complete_search {
        missing.push("complete_search".to_owned());
    }
    if !criteria.validated_champions {
        missing.push("validated_champions".to_owned());
    }
    if !criteria.validated_reactor {
        missing.push("validated_reactor".to_owned());
    }
    if !criteria.validated_pemfc {
        missing.push("validated_pemfc".to_owned());
    }
    if !criteria.defensible_novelty {
        missing.push("defensible_novelty".to_owned());
    }
    let evidence_manifest_valid = evidence_errors.is_empty();
    let ready = missing.is_empty() && evidence_manifest_valid;
    SixPointReadinessStatus {
        ready,
        criteria,
        missing,
        evidence_manifest_valid,
        evidence_errors,
    }
}
