use hydrogen::data_models::reference_validation::{
    ComputedObservation, ReferenceKind, ReferenceObservation, SolverFamily,
};
use hydrogen::evidence::pyrolysis_benchmark::{
    effective_barrier_ev, h2_chemical_potential_ev, roc_auc,
};
use hydrogen::reactors::carbon_accounting::local_tp_x_eq;
use hydrogen::validation::ni111_methane_reference::{
    ni111_reference_residual_ev, NI111_CH4_EXPERIMENTAL_BARRIER_EV, NI111_CH4_PBE_D3_BARRIER_EV,
};
use hydrogen::validation::reference_benchmarks::compare_observation;
use std::collections::BTreeMap;

#[test]
fn test_ni111_reference_benchmarks_and_shomate_h2() {
    assert!((NI111_CH4_EXPERIMENTAL_BARRIER_EV - 0.89).abs() < 1e-6);
    assert!((NI111_CH4_PBE_D3_BARRIER_EV - 0.86).abs() < 1e-6);
    assert!((ni111_reference_residual_ev(0.86) - 0.0).abs() < 1e-6);

    let ref_obs = ReferenceObservation {
        reference_id: "ni111_ch4".to_owned(),
        material_id: "Ni(111)".to_owned(),
        observable: "e_act".to_owned(),
        value: 0.89,
        unit: "eV".to_owned(),
        tolerance: 0.10,
        reference_kind: ReferenceKind::Experiment,
        solver_family: SolverFamily::QuantumEspresso,
        citation: "DOI:10.1021/test".to_owned(),
        source_url: "https://example.org".to_owned(),
        conditions: BTreeMap::new(),
        protocol: "PBE-D3".to_owned(),
        tolerance_basis: "literature".to_owned(),
    };
    let comp = ComputedObservation {
        reference_id: "ni111_ch4".to_owned(),
        material_id: "Ni(111)".to_owned(),
        observable: "e_act".to_owned(),
        value: 0.86,
        unit: "eV".to_owned(),
        solver_family: SolverFamily::QuantumEspresso,
        protocol: "PBE-D3".to_owned(),
        conditions: BTreeMap::new(),
        calculation_conditions: BTreeMap::new(),
        converged: true,
        mock: false,
        candidate_specific: true,
        benchmarked: true,
        artifact_sha256: "abc".to_owned(),
    };
    let cmp = compare_observation(&ref_obs, &comp);
    assert!(cmp.passed);
    assert!(cmp.absolute_error < 0.05);

    let mut mock_comp = comp;
    mock_comp.mock = true;
    assert!(!compare_observation(&ref_obs, &mock_comp).passed);

    let e_eff = effective_barrier_ev(&[0.85, 1.20, 1.50], 1000.0).unwrap();
    assert!(e_eff >= 0.85 && e_eff < 1.0);

    let mu_300 = h2_chemical_potential_ev(300.0, 1.0).unwrap();
    let mu_1000 = h2_chemical_potential_ev(1000.0, 1.0).unwrap();
    assert!(mu_1000 < mu_300);

    let auc = roc_auc(&[true, true, false, false], &[0.9, 0.8, 0.2, 0.1]).unwrap();
    assert!((auc - 1.0).abs() < 1e-12);

    let x_973 = local_tp_x_eq(973.15, 101_325.0, 0.95);
    let x_1173 = local_tp_x_eq(1173.15, 101_325.0, 0.95);
    assert!(x_1173 > x_973 && x_1173 <= 1.0);
}
