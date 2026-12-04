use hydrogen::search::indexed_space::{candidate_at, total_size};
use hydrogen::search::scope::GenomeElement;
use hydrogen::transport::surrogate::TransportSurrogate;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct IndexedSpaceGolden {
    total_size: u64,
    samples: Vec<IndexedSample>,
}

#[derive(Deserialize)]
struct IndexedSample {
    global_index: u64,
    genome: Vec<GenomeElement>,
}

#[test]
fn parity_indexed_space_all_14_classes() {
    let raw = include_str!("../fixtures/golden_indexed_space_parity.json");
    let g: IndexedSpaceGolden = serde_json::from_str(raw).expect("valid indexed_space golden json");
    assert_eq!(total_size(), g.total_size);
    for s in &g.samples {
        let rust_genome = candidate_at(s.global_index).unwrap();
        assert_eq!(
            rust_genome, s.genome,
            "genome mismatch at global_index {}",
            s.global_index
        );
    }
}

#[test]
fn surrogate_validation_and_prediction_closures() {
    let model = TransportSurrogate {
        schema_version: 1,
        pathway_mode: "thermocatalytic_fluidized".to_owned(),
        reactor_type: "Fluidized".to_owned(),
        feature_names: vec!["T_K".to_owned(), "P_Pa".to_owned()],
        target_names: vec![
            "gas_velocity_m_s".to_owned(),
            "u_mf_m_s".to_owned(),
            "bubble_fraction".to_owned(),
        ],
        center: vec![1000.0, 100_000.0],
        scale: vec![100.0, 20_000.0],
        feature_min: vec![800.0, 50_000.0],
        feature_max: vec![1200.0, 200_000.0],
        // 2 ensemble members, 1 + 2*2 = 5 design cols, 3 targets
        coefficients: vec![
            vec![
                vec![0.40, 0.10, 0.25],
                vec![0.02, 0.01, 0.01],
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0],
            ],
            vec![
                vec![0.42, 0.11, 0.26],
                vec![0.02, 0.01, 0.01],
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0],
            ],
        ],
        validation_rmse: vec![0.01, 0.005, 0.01],
        uncertainty_limits: vec![0.05, 0.05, 0.05],
        training_case_ids: vec!["train-1".to_owned()],
        validation_case_ids: vec!["val-1".to_owned()],
        scope: "transport_closure_only".to_owned(),
        candidate_exclusion_authorized: false,
    };
    model.validate().unwrap();

    let mut in_domain = BTreeMap::new();
    in_domain.insert("T_K".to_owned(), 1000.0);
    in_domain.insert("P_Pa".to_owned(), 100_000.0);
    let pred = model.predict(&in_domain);
    assert!(pred.usable);
    assert_eq!(pred.decision, "surrogate_closure");
    assert!((pred.predictions.unwrap()["gas_velocity_m_s"] - 0.41).abs() < 1e-12);

    let mut out_domain = BTreeMap::new();
    out_domain.insert("T_K".to_owned(), 1500.0);
    out_domain.insert("P_Pa".to_owned(), 100_000.0);
    let pred_out = model.predict(&out_domain);
    assert!(!pred_out.usable);
    assert_eq!(pred_out.reason.as_deref(), Some("outside_calibrated_domain"));
}
