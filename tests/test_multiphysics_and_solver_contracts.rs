use hydrogen::screening::structure_builders::build_fcc111_slab;
use hydrogen::simulation::case_preparation::{
    prepare_moose_ntec_case, prepare_openfoam_fluidized_case,
};
use hydrogen::simulation::external_runner::{run_external_solver, RunnerError};
use hydrogen::simulation::moose_backend::{build_moose_command, default_moose_input};
use hydrogen::simulation::result_contract::{
    mode_solvers, required_balances, required_outputs, verify_numerics, ConservationBudget,
    ConvergenceInput, MeshPoint,
};
use hydrogen::validation::qe_workflows::{parse_pw_output, render_pw_input, QEConfig};
use std::collections::BTreeMap;
use std::path::Path;

#[test]
fn test_mode_solvers_outputs_and_numerics_contracts() {
    assert_eq!(mode_solvers("thermocatalytic_pfr"), Some(&["cantera"][..]));
    assert_eq!(mode_solvers("ntec"), Some(&["cantera", "moose"][..]));
    assert!(required_outputs("Fluidized").unwrap().contains(&"u_mf_m_s"));
    assert!(required_outputs("MMBCR")
        .unwrap()
        .contains(&"gas_holdup_fraction"));
    assert!(required_balances("NTEC").unwrap().contains(&"charge"));

    let mut budgets = BTreeMap::new();
    budgets.insert(
        "carbon".to_owned(),
        ConservationBudget {
            inlet: 1.0,
            outlet: 1.0 - 1e-6,
        },
    );
    budgets.insert(
        "mass".to_owned(),
        ConservationBudget {
            inlet: 1.0,
            outlet: 1.0,
        },
    );
    budgets.insert(
        "hydrogen".to_owned(),
        ConservationBudget {
            inlet: 4.0,
            outlet: 4.0,
        },
    );
    budgets.insert(
        "energy".to_owned(),
        ConservationBudget {
            inlet: 100.0,
            outlet: 100.0,
        },
    );
    let conv = ConvergenceInput {
        mesh_series: vec![
            MeshPoint {
                cells: 50,
                observable: 0.78,
            },
            MeshPoint {
                cells: 100,
                observable: 0.80,
            },
            MeshPoint {
                cells: 200,
                observable: 0.801,
            },
        ],
        mesh_tolerance_relative: 0.01,
        conservation_budgets: budgets.clone(),
    };
    let num = verify_numerics(&conv, Some("Fluidized"));
    assert!(num.mesh_independent);
    assert!(num.conservation_satisfied);

    let mut bad_budgets = budgets;
    bad_budgets.insert(
        "carbon".to_owned(),
        ConservationBudget {
            inlet: 1.0,
            outlet: 0.99,
        },
    );
    let bad_conv = ConvergenceInput {
        conservation_budgets: bad_budgets,
        ..conv
    };
    assert!(!verify_numerics(&bad_conv, Some("Fluidized")).conservation_satisfied);
}

#[test]
fn test_moose_command_qe_io_and_external_runner_fail_closed() {
    assert_eq!(default_moose_input("NTEC"), "moose/ntec/ntec_coupled.i");
    assert_eq!(
        default_moose_input("Electrochemical"),
        "moose/electrochemical/cell_coupled.i"
    );

    let mut params = BTreeMap::new();
    params.insert("Outputs/csv".to_owned(), "true".to_owned());
    let cmd = build_moose_command(
        Path::new("/usr/bin/moose-opt"),
        Path::new("moose/ntec/ntec_coupled.i"),
        &params,
    );
    assert_eq!(cmd[0], "/usr/bin/moose-opt");
    assert_eq!(cmd[1], "-i");
    assert!(cmd.contains(&"Outputs/csv=true".to_owned()));

    let slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap();
    let pw_in = render_pw_input(&slab, &QEConfig::default());
    assert!(pw_in.contains("nspin = 2"));
    assert!(pw_in.contains("0 0 0"));

    let non_conv = parse_pw_output("Maximum number of steps reached\nJOB DONE.");
    assert!(!non_conv.converged);

    let tmp_case = std::env::temp_dir().join("hydrogen_rs_missing_output_case");
    let _ = std::fs::create_dir_all(&tmp_case);
    let err = run_external_solver("true", &[], &tmp_case, "NTEC");
    assert!(matches!(err, Err(RunnerError::MissingOutput(_))));
    let _ = std::fs::remove_dir_all(&tmp_case);

    let of_dir = std::env::temp_dir().join("hydrogen_rs_openfoam_case");
    let _ = std::fs::remove_dir_all(&of_dir);
    let ctrl = prepare_openfoam_fluidized_case(&of_dir, 0.45, 1073.15, 101_325.0).unwrap();
    assert!(ctrl.is_file());
    assert!(of_dir.join("constant").join("phaseProperties").is_file());
    let moose_in = prepare_moose_ntec_case(&of_dir, 473.15, 200.0).unwrap();
    assert!(moose_in.is_file());
    let _ = std::fs::remove_dir_all(&of_dir);
}
