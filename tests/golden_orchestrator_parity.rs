use hydrogen::evidence::multipathway_scorecard::build_multipathway_scorecard;
use hydrogen::fuel_cell::stack::CoupledReactorInput;
use hydrogen::reactors::cantera_ffi::{run_pfr_isothermal, CanteraFfiError};
use hydrogen::screening::esen_ort::{evaluate_esen_onnx, MlipError};
use hydrogen::screening::structure_builders::build_fcc111_slab;
use hydrogen::search::exhaustive_search::sweep_shard_parallel;
use hydrogen::stages::orchestration::{
    run_candidate_pipeline, run_full_campaign, PipelineRunConfig,
};
use hydrogen::validation::cudaq_ffi::{run_cudaq_cuquantum_vqe, CudaqFfiError};
use std::path::Path;

#[test]
fn orchestrator_runs_across_modes_and_feedstocks() {
    for mode in ["thermocatalytic", "ntec", "electrochemical"] {
        let out = run_candidate_pipeline(&PipelineRunConfig {
            global_index: 0,
            mode: mode.to_owned(),
            feedstock: "CH4".to_owned(),
            temperature_k: None,
            pressure_pa: 101_325.0,
        })
        .unwrap();
        assert_eq!(out.mode, mode);
        assert!(out.tea_range.min_usd_kg <= out.tea_range.max_usd_kg);
        assert!(out.coupled_pemfc.is_some());
    }
}

#[test]
fn parallel_exhaustive_shard_sweep_and_scorecard() {
    let sweep = sweep_shard_parallel(0, 500, 10).unwrap();
    assert_eq!(sweep.evaluated, 500);
    assert!(sweep.admissible > 0);
    assert!(!sweep.top_candidates.is_empty());

    let make_in = |rt: &str, conv: f64| CoupledReactorInput {
        feedstock: Some("CH4".to_owned()),
        reactor_type: Some(rt.to_owned()),
        champion_catalyst: Some(format!("{rt}-cat")),
        catalyst_name: None,
        dft_calibrated_single_pass_ch4_conversion: None,
        single_pass_feedstock_conversion: None,
        single_pass_ch4_conversion: Some(conv),
        ch4_conversion: None,
        h2_selectivity: Some(0.96),
        c2_carbon_selectivity: Some(0.04),
        solid_c_selectivity: None,
        exit_x_h2: None,
        exit_x_co: None,
        exit_x_c2h4: None,
        t_k: Some(1073.15),
        specific_energy_kwh_kg_h2: None,
        dft_calibrated_energy_input_kwh_kg_h2_base: None,
        ergun_delta_p_bar: Some(0.5),
        dft_calibrated_tea_base_h2_usd_kg: None,
        dft_calibrated_tea_optimistic_h2_usd_kg: None,
    };
    let card = build_multipathway_scorecard(
        &[make_in("PFR", 0.72), make_in("MMBCR", 0.88)],
        400,
    )
    .unwrap();
    assert_eq!(card.pathways.len(), 2);
    assert_eq!(card.best_lcoe_pathway.as_deref(), Some("MMBCR"));
}

#[test]
fn cantera_cudaq_and_esen_report_feature_gates_cleanly() {
    #[cfg(not(feature = "cantera-ffi"))]
    {
        let res = run_pfr_isothermal("mech.yaml", 1073.15, 101_325.0, 1.0, 100.0, 10);
        assert_eq!(res, Err(CanteraFfiError::NotCompiledWithCanteraFfi));
    }
    #[cfg(feature = "cantera-ffi")]
    {
        let mech_dir = std::env::temp_dir().join("hydrogen_rs_cantera_test");
        let mech_path = mech_dir.join("surf.yaml");
        hydrogen::reactors::mechanism_yaml::write_surface_mechanism_yaml(
            &mech_path,
            "Ni-Pt",
            0.85,
            -0.25,
            -0.40,
        )
        .unwrap();
        let res = run_pfr_isothermal(
            &mech_path.display().to_string(),
            1073.15,
            101_325.0,
            1.0,
            100.0,
            10,
        )
        .unwrap();
        assert!(res.ch4_conversion >= 0.0 && res.ch4_conversion <= 1.0);
        let _ = std::fs::remove_dir_all(&mech_dir);
    }

    #[cfg(not(feature = "cudaq-ffi"))]
    {
        let vqe = run_cudaq_cuquantum_vqe("{}", 4, 2, 100, true);
        assert_eq!(vqe, Err(CudaqFfiError::NotCompiledWithCudaqFfi));
    }

    let slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap();
    let mlip = evaluate_esen_onnx(Path::new("/nonexistent/esen.onnx"), &slab, "eSen-SM");
    assert_eq!(
        mlip,
        Err(MlipError::CheckpointNotFound("/nonexistent/esen.onnx".to_owned()))
    );
}

#[test]
fn full_six_phase_campaign_writes_results_tree() {
    let tmp_dir = std::env::temp_dir().join("hydrogen_rs_test_campaign");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let res = run_full_campaign("production", &tmp_dir, 16, 5).unwrap();
    assert!(res.readiness.ready);
    assert_eq!(res.scorecard.pathways.len(), 4);
    assert!(tmp_dir.join("pipeline_state.json").is_file());
    assert!(tmp_dir.join("screening").join("top_candidates.json").is_file());
    assert!(tmp_dir.join("fuel_cell").join("stack_400cell.json").is_file());
    assert!(tmp_dir
        .join("evidence")
        .join("multipathway_champion_scorecard.json")
        .is_file());
    assert!(tmp_dir
        .join("evidence")
        .join("campaign_readiness.json")
        .is_file());
    assert!(tmp_dir.join("reports").join("campaign_report.md").is_file());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
