use hydrogen::data_models::quantum::VQEResult;
use hydrogen::data_models::reference_validation::{
    ComputedObservation, ReferenceKind, ReferenceObservation, SolverFamily,
};
use hydrogen::evidence::orr_quality_diagnostic::orr_scaling_residual_ev;
use hydrogen::evidence::saddle_refinement::is_valid_first_order_saddle;
use hydrogen::validation::candidate_hamiltonian::build_candidate_hamiltonian_spec;
use hydrogen::validation::ni111_methane_reference::{
    ni111_reference_residual_ev, NI111_CH4_PBE_D3_BARRIER_EV,
};
use hydrogen::validation::qe_reference_eos::birch_murnaghan_energy;
use hydrogen::validation::reference_benchmarks::compare_observation;
use hydrogen::validation::vqe_transition_state::{
    is_variational_bound_valid, vqe_barrier_correction_ev,
};
use std::collections::BTreeMap;

#[test]
fn test_qe_eos_ni111_reference_and_saddle_point() {
    let e_min = birch_murnaghan_energy(10.9, -150.0, 10.9, 1.8, 4.5);
    let e_comp = birch_murnaghan_energy(9.5, -150.0, 10.9, 1.8, 4.5);
    assert!(e_comp > e_min);
    assert!(ni111_reference_residual_ev(NI111_CH4_PBE_D3_BARRIER_EV) < 1e-12);
    assert!(is_valid_first_order_saddle(&[-420.0, 110.0, 230.0, 450.0]));
    assert!(!is_valid_first_order_saddle(&[-420.0, -50.0, 230.0]));
    assert!((orr_scaling_residual_ev(3.95, 0.75) - 0.0).abs() < 1e-12);
}

#[test]
fn test_vqe_variational_bound_and_reference_comparison() {
    let spec = build_candidate_hamiltonian_spec("Ni-Fe", 8, "CH4_activation");
    assert_eq!(spec.n_qubits, 8);
    let corrected = vqe_barrier_correction_ev(0.86, -1.05, -1.00);
    assert!((corrected - 0.81).abs() < 1e-12);

    let vqe = VQEResult {
        energy_ha: -1.137,
        energy_ev: -30.94,
        n_qubits: 4,
        n_layers: 2,
        evidence_level: "cudaq_cuquantum_gpu".to_owned(),
        catalyst_specific_hamiltonian: true,
        benchmarked: true,
        hamiltonian: None,
        hf_energy_ha: Some(-1.117),
        correlation_energy_ev: Some(-0.54),
    };
    assert!(is_variational_bound_valid(&vqe, -1.1372, 1e-3));

    let ref_obs = ReferenceObservation {
        reference_id: "ni111-ch4".to_owned(),
        material_id: "Ni(111)".to_owned(),
        observable: "E_act".to_owned(),
        value: 0.86,
        unit: "eV".to_owned(),
        tolerance: 0.10,
        reference_kind: ReferenceKind::PublishedComputation,
        solver_family: SolverFamily::QuantumEspresso,
        citation: "Norskov 2002".to_owned(),
        source_url: "https://example.org".to_owned(),
        conditions: BTreeMap::new(),
        protocol: "PBE-D3".to_owned(),
        tolerance_basis: "DFT functional spread".to_owned(),
    };
    let comp_obs = ComputedObservation {
        reference_id: "ni111-ch4".to_owned(),
        material_id: "Ni(111)".to_owned(),
        observable: "E_act".to_owned(),
        value: 0.89,
        unit: "eV".to_owned(),
        solver_family: SolverFamily::QuantumEspresso,
        protocol: "PBE-D3".to_owned(),
        conditions: BTreeMap::new(),
        calculation_conditions: BTreeMap::new(),
        converged: true,
        mock: false,
        candidate_specific: true,
        benchmarked: true,
        artifact_sha256: "0".repeat(64),
    };
    assert!(compare_observation(&ref_obs, &comp_obs).passed);
}
