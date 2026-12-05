use hydrogen::data_models::core::ReactorTypeName;
use hydrogen::reactors::mechanism_yaml::render_surface_mechanism_yaml;
use hydrogen::reactors::models::dispatch_screening_reactor;
use hydrogen::reactors::scorecard::build_solids_scorecard;
use hydrogen::reactors::eligibility::ReactorEligibilityRecord;
use hydrogen::simulation::result_contract::{
    verify_numerics, verify_physical_outputs, ConservationBudget, ConvergenceInput, MeshPoint,
};
use std::collections::BTreeMap;

#[test]
fn test_all_6_reactor_reference_contracts() {
    let cases = [
        (ReactorTypeName::PFR, 1073.15),
        (ReactorTypeName::PBR, 1073.15),
        (ReactorTypeName::Fluidized, 1073.15),
        (ReactorTypeName::MMBCR, 1273.15),
        (ReactorTypeName::NTEC, 473.15),
        (ReactorTypeName::Electrochemical, 823.15),
    ];
    for (rt, t_k) in cases {
        let res = dispatch_screening_reactor(rt, 0.70, t_k, 101_325.0);
        assert!(res.ch4_conversion > 0.0 && res.ch4_conversion <= 1.0);
        assert!(res.h2_selectivity > 0.0 && res.h2_selectivity <= 1.0);
    }

    let yaml = render_surface_mechanism_yaml("Ni-Fe", 0.85, -0.25, -0.40);
    assert!(yaml.contains("model: NASA7"));
    assert!(yaml.contains("adjacent-phases: [gas, carbon_bulk]"));

    let scorecard = build_solids_scorecard(&[ReactorEligibilityRecord {
        status: "complete".to_owned(),
        mock: false,
        exceeds_equilibrium: false,
        feedstock_conversion: Some(0.82),
        ch4_conversion: Some(0.82),
        carbon_balance_ok: Some(true),
    }]);
    assert_eq!(scorecard.n_candidates, 1);
    assert!((scorecard.max_conversion - 0.82).abs() < 1e-12);
}

#[test]
fn test_multiphysics_numerics_and_physical_output_contracts() {
    let mut budgets = BTreeMap::new();
    for b in ["mass", "carbon", "hydrogen", "energy"] {
        budgets.insert(
            b.to_owned(),
            ConservationBudget {
                inlet: 100.0,
                outlet: 100.0001,
            },
        );
    }
    let num = verify_numerics(
        &ConvergenceInput {
            mesh_series: vec![
                MeshPoint { cells: 100, observable: 0.50 },
                MeshPoint { cells: 200, observable: 0.52 },
                MeshPoint { cells: 400, observable: 0.5205 },
            ],
            mesh_tolerance_relative: 0.01,
            conservation_budgets: budgets,
        },
        Some("Fluidized"),
    );
    assert!(num.mesh_independent && num.conservation_satisfied);

    let mut out = BTreeMap::new();
    out.insert("gas_velocity_m_s".to_owned(), 0.45);
    out.insert("u_mf_m_s".to_owned(), 0.08);
    out.insert("bubble_fraction".to_owned(), 0.30);
    assert!(verify_physical_outputs("Fluidized", &out, None).is_empty());
}
