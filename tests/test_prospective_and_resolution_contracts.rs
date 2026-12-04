use hydrogen::data_models::campaigns::{ApplicationReadinessReport, SixPointCriteriaStatus};
use hydrogen::evidence::campaign_status::assess_campaign;
use hydrogen::evidence::readiness::build_readiness_report;
use hydrogen::search::indexed_space::candidate_at;
use hydrogen::search::scope::{
    phase_stable_at_application_t, ScopeStatus, APPLICATION_PEMFC, APPLICATION_PYROLYSIS,
};
use std::collections::BTreeMap;

#[test]
fn test_prospective_readiness_and_candidate_resolution_contracts() {
    let cand = candidate_at(0).unwrap();
    assert!(!cand.is_empty());

    let pyro = phase_stable_at_application_t(&cand, Some(973.15), APPLICATION_PYROLYSIS);
    assert!(pyro.status == ScopeStatus::Candidate || pyro.reason.is_some());

    let pemfc = phase_stable_at_application_t(&cand, Some(353.15), APPLICATION_PEMFC);
    assert!(pemfc.status == ScopeStatus::Candidate || pemfc.reason.is_some());

    let six_ok = assess_campaign(
        SixPointCriteriaStatus {
            complete_search: true,
            validated_champions: true,
            validated_reactor: true,
            validated_pemfc: true,
            defensible_novelty: true,
        },
        vec![],
    );
    assert!(six_ok.ready);
    assert!(six_ok.missing.is_empty());

    let six_bad = assess_campaign(
        SixPointCriteriaStatus {
            complete_search: true,
            validated_champions: false,
            validated_reactor: true,
            validated_pemfc: true,
            defensible_novelty: true,
        },
        vec!["missing_manifest".to_owned()],
    );
    assert!(!six_bad.ready);
    assert!(six_bad.missing.contains(&"validated_champions".to_owned()));

    let app = ApplicationReadinessReport {
        ready: true,
        failures: vec![],
        warnings: vec![],
        prior_art_records: 5,
        coverage: BTreeMap::new(),
        evidence: BTreeMap::new(),
    };
    let report = build_readiness_report(app.clone(), app, six_ok);
    assert!(report.ready);
}
