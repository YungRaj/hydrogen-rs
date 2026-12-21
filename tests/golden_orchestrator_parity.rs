use hydrogen::evidence::multipathway_scorecard::build_multipathway_scorecard;
use hydrogen::fuel_cell::stack::CoupledReactorInput;
#[allow(unused_imports)]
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

    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    {
        let onnx_bytes = build_minimal_mlip_onnx();
        let onnx_path = std::env::temp_dir().join("hydrogen_rs_mini_mlip.onnx");
        std::fs::write(&onnx_path, &onnx_bytes).unwrap();
        let out = evaluate_esen_onnx(&onnx_path, &slab, "mini-eSen-test").unwrap();
        let expected_e: f64 = slab
            .atoms
            .iter()
            .map(|a| a.position[0].powi(2) + a.position[1].powi(2) + a.position[2].powi(2))
            .sum();
        assert!((out.total_energy_ev - expected_e).abs() < 1e-2);
        assert_eq!(out.forces_ev_a.len(), slab.atoms.len());
        assert!((out.forces_ev_a[0][0] + slab.atoms[0].position[0]).abs() < 1e-4);

        let relax_cfg = hydrogen::screening::relaxation::RelaxationConfig {
            max_steps: 5,
            ..Default::default()
        };
        let rel = hydrogen::screening::relaxation::relax_structure_onnx(
            &onnx_path,
            &slab,
            "mini-eSen-test",
            &relax_cfg,
        )
        .unwrap();
        assert!(rel.final_energy_ev <= expected_e);
        assert_eq!(rel.structure.atoms[0].position, slab.atoms[0].position);

        let mut final_slab = slab.clone();
        final_slab.atoms.last_mut().unwrap().position[2] += 0.6;
        let neb = hydrogen::screening::mlip_neb::run_mlip_neb_onnx(
            &onnx_path,
            &slab,
            &final_slab,
            3,
            0.5,
            2,
            0.05,
            "mini-eSen-test",
        )
        .unwrap();
        assert!(neb.forward_barrier_ev >= 0.0);
        assert_eq!(neb.backend, "onnxruntime_neb");
        let _ = std::fs::remove_file(&onnx_path);
    }
}

#[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
fn build_minimal_mlip_onnx() -> Vec<u8> {
    fn varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }
    fn field_varint(field: u64, v: u64, out: &mut Vec<u8>) {
        varint((field << 3) | 0, out);
        varint(v, out);
    }
    fn field_bytes(field: u64, data: &[u8], out: &mut Vec<u8>) {
        varint((field << 3) | 2, out);
        varint(data.len() as u64, out);
        out.extend_from_slice(data);
    }
    fn value_info(name: &str, dims: &[Option<u64>]) -> Vec<u8> {
        let mut shape = Vec::new();
        for d in dims {
            let mut dim = Vec::new();
            match d {
                Some(v) => field_varint(1, *v, &mut dim),
                None => field_bytes(2, b"N", &mut dim),
            }
            field_bytes(1, &dim, &mut shape);
        }
        let mut tensor_t = Vec::new();
        field_varint(1, 1, &mut tensor_t); // FLOAT
        field_bytes(2, &shape, &mut tensor_t);
        let mut type_p = Vec::new();
        field_bytes(1, &tensor_t, &mut type_p);
        let mut vi = Vec::new();
        field_bytes(1, name.as_bytes(), &mut vi);
        field_bytes(2, &type_p, &mut vi);
        vi
    }
    fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in inputs {
            field_bytes(1, i.as_bytes(), &mut n);
        }
        for o in outputs {
            field_bytes(2, o.as_bytes(), &mut n);
        }
        field_bytes(4, op.as_bytes(), &mut n);
        n
    }
    let mut graph = Vec::new();
    field_bytes(1, &node("Mul", &["positions", "positions"], &["sq"]), &mut graph);
    field_bytes(1, &node("ReduceSum", &["sq"], &["energy"]), &mut graph);
    field_bytes(1, &node("Neg", &["positions"], &["forces"]), &mut graph);
    field_bytes(2, b"mini_mlip", &mut graph);
    field_bytes(11, &value_info("positions", &[None, Some(3)]), &mut graph);
    field_bytes(12, &value_info("energy", &[Some(1), Some(1)]), &mut graph);
    field_bytes(12, &value_info("forces", &[None, Some(3)]), &mut graph);

    let mut opset = Vec::new();
    field_varint(2, 11, &mut opset);
    let mut model = Vec::new();
    field_varint(1, 7, &mut model); // ir_version = 7
    field_bytes(7, &graph, &mut model);
    field_bytes(8, &opset, &mut model);
    model
}

#[test]
fn full_six_phase_campaign_writes_results_tree() {
    let tmp_dir = std::env::temp_dir().join("hydrogen_rs_test_campaign");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let res = run_full_campaign("production", &tmp_dir, 16, 5).unwrap();
    // Without live DFT calibration, the fail-closed readiness gate must NOT mark the campaign lab-ready.
    assert!(res.readiness.six_point_status.criteria.complete_search);
    assert!(!res.readiness.ready);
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
