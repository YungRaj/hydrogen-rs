use hydrogen::economics::tea::{estimate_hydrogen_cost, estimate_scenario_range, TEAOptions};
use hydrogen::screening::gpu_executor::execute_parallel;
use hydrogen::validation::candidate_hamiltonian::{
    build_candidate_hamiltonian_spec, render_candidate_pauli_terms_json,
};
use hydrogen::validation::viability::evaluate_pyrolysis_viability;

#[test]
fn test_tea_sensitivity_and_scenario_ordering() {
    let range = estimate_scenario_range(0.80, TEAOptions::default()).unwrap();
    assert!(range.min_usd_kg <= range.max_usd_kg);
    assert!(range.estimates["optimistic"].h2_cost_usd_kg <= range.estimates["base"].h2_cost_usd_kg);
    assert!(range.estimates["base"].h2_cost_usd_kg <= range.estimates["conservative"].h2_cost_usd_kg);

    let low_conv = estimate_hydrogen_cost(0.25, "base", TEAOptions::default()).unwrap();
    let high_conv = estimate_hydrogen_cost(0.85, "base", TEAOptions::default()).unwrap();
    assert!(low_conv.h2_cost_usd_kg > high_conv.h2_cost_usd_kg);
}

#[test]
fn test_vqe_hamiltonian_viability_and_parallel_executor() {
    let spec = build_candidate_hamiltonian_spec("Ni-Pt", 2, "CH4_activation");
    assert_eq!(spec.n_qubits, 4);
    assert_eq!(spec.basis, "def2-svp");
    let pauli = render_candidate_pauli_terms_json("Ni-Pt", 0.85, -0.25, -0.40, 4);
    assert!(pauli.contains("\"coeff\"") && pauli.contains("\"pauli\"") && pauli.contains("XXII"));

    let good = evaluate_pyrolysis_viability(0.85, -0.30, 0.80, 0.97);
    assert!(good.viable);
    assert!(good.reasons.is_empty());

    let bad = evaluate_pyrolysis_viability(2.20, -2.0, 0.01, 0.50);
    assert!(!bad.viable);
    assert_eq!(bad.reasons.len(), 4);

    let items = [1u64, 2, 3, 4, 5, 6];
    let out = execute_parallel(&items, |x| x * x);
    assert_eq!(out, vec![1, 4, 9, 16, 25, 36]);
}
