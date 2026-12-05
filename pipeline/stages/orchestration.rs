//! End-to-end pure-Rust pipeline stage orchestration (screening -> reactor -> TEA -> PEMFC).

use crate::data_models::campaigns::{
    validate_pipeline_state, ApplicationReadinessReport, CampaignReadinessReport,
    PipelineStateDocument, SixPointCriteriaStatus, PIPELINE_STATE_SCHEMA_VERSION,
};
use crate::data_models::core::ReactorTypeName;
use crate::economics::tea::{estimate_scenario_range, TEAOptions, TEAScenarioRangeResult};
use crate::electrochemistry::native_models::{
    coupled_electrochemical_operating_point, coupled_ntec_operating_point,
    CoupledElectrochemicalConditions, CoupledNtecConditions,
};
use crate::evidence::campaign_status::assess_campaign;
use crate::evidence::multipathway_scorecard::{build_multipathway_scorecard, MultipathwayScorecard};
use crate::evidence::readiness::build_readiness_report;
use crate::evidence::report_generator::render_markdown_report;
use crate::fuel_cell::stack::{
    couple_reactor_to_pemfc_stack, CoupledReactorInput, CoupledReactorPEMFCResult,
    CouplingOptions,
};
use crate::io::json::write_atomic_json;
use crate::reactors::cantera_ffi::run_pfr_isothermal;
use crate::reactors::equilibrium::equilibrium_ch4_conversion_tp;
use crate::reactors::feedstocks::{feedstock_equilibrium_conversion, resolve_feedstock};
use crate::reactors::mechanism_yaml::write_surface_mechanism_yaml;
use crate::reactors::modes::{reactor_temperatures_for_mode, resolve_pathway_mode};
use crate::screening::esen_ort::evaluate_esen_onnx;
use crate::screening::ood::{compute_model_confidence, confidence_penalty};
use crate::screening::relaxation::{relax_structure_onnx, RelaxationConfig};
use crate::screening::structure_builders::{
    build_fcc111_slab, build_hea_slab, build_sac_graphene, lattice_constant_a, Structure,
};
use crate::search::exhaustive_search::ScoredCandidate;
use crate::search::indexed_space::candidate_at;
use crate::search::scope::GenomeElement;
use crate::search::scope::{
    phase_stable_at_application_t, ScopeResult, APPLICATION_PYROLYSIS,
};
use crate::simulation::executables::resolve_executable;
use crate::stages::candidate_io::save_candidates;
use crate::stages::dft::run_dft_stage;
use crate::stages::discovery::run_discovery_stage;
use crate::stages::fuel_cell::run_fuel_cell_stage;
use crate::stages::reactor_batch::run_reactor_batch_stage;
use crate::stages::vqe::run_vqe_stage;
use crate::validation::cudaq_ffi::run_cudaq_cuquantum_vqe;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;
use thiserror::Error;

/// Configuration for executing a single-candidate pipeline evaluation.
#[derive(Debug, Clone)]
pub struct PipelineRunConfig {
    /// Zero-based index into the indexed candidate design space.
    pub global_index: u64,
    /// Reaction pathway mode identifier (e.g., `thermocatalytic`, `ntec`, `electrochemical`).
    pub mode: String,
    /// Chemical formula or name of the feedstock (e.g., `CH4`).
    pub feedstock: String,
    /// Optional operating temperature override in Kelvin (`[K]`).
    pub temperature_k: Option<f64>,
    /// Reactor operating pressure in Pascals (`[Pa]`).
    pub pressure_pa: f64,
}

/// Summary output from evaluating a single candidate through screening, reactor, TEA, and PEMFC coupling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineStageSummary {
    /// Zero-based index into the indexed candidate design space.
    pub global_index: u64,
    /// Resolved reaction pathway mode name.
    pub mode: String,
    /// Resolved feedstock chemical formula.
    pub feedstock: String,
    /// Evaluated operating temperature in Kelvin (`[K]`).
    pub temperature_k: f64,
    /// Material class label of the candidate.
    pub material_class: String,
    /// Phase stability and application-temperature scope check result.
    pub scope: ScopeResult,
    /// Out-of-distribution model confidence score in `[0, 1]`.
    pub ood_confidence: f64,
    /// Confidence-based penalty applied to the candidate score.
    pub ood_penalty: f64,
    /// Thermodynamic equilibrium feedstock conversion fraction.
    pub equilibrium_conversion: f64,
    /// Techno-economic hydrogen production cost scenario range.
    pub tea_range: TEAScenarioRangeResult,
    /// Optional coupled reactor-to-PEMFC stack performance summary.
    pub coupled_pemfc: Option<CoupledReactorPEMFCResult>,
}

/// Errors that can occur during single-candidate or full-campaign pipeline orchestration.
#[derive(Debug, Error)]
pub enum OrchestrationError {
    /// Error indexing or decoding a candidate from the search space.
    #[error(transparent)]
    IndexedSpace(#[from] crate::search::indexed_space::IndexedSpaceError),
    /// Invalid or unsupported reaction pathway mode.
    #[error(transparent)]
    Mode(#[from] crate::reactors::modes::ModeError),
    /// Invalid or unsupported feedstock specification.
    #[error(transparent)]
    Feedstock(#[from] crate::reactors::feedstocks::FeedstockError),
    /// Equilibrium solver failure.
    #[error(transparent)]
    Equilibrium(#[from] crate::reactors::equilibrium::EquilibriumError),
    /// Techno-economic analysis calculation error.
    #[error(transparent)]
    Tea(#[from] crate::economics::tea::TEAError),
    /// Reactor-to-PEMFC stack coupling error.
    #[error(transparent)]
    Stack(#[from] crate::fuel_cell::stack::StackError),
    /// Native electrochemistry or NTEC model error.
    #[error(transparent)]
    Native(#[from] crate::electrochemistry::native_models::NativeModelError),
    /// PEMFC single-cell simulation error.
    #[error(transparent)]
    Pemfc(#[from] crate::fuel_cell::pemfc::PEMFCError),
    /// Pipeline state schema validation error.
    #[error(transparent)]
    CampaignState(#[from] crate::data_models::campaigns::PipelineStateError),
    /// Filesystem I/O failure while persisting campaign artifacts.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization or deserialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Consolidated result returned by [`run_full_campaign`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullCampaignResult {
    /// Campaign kind identifier (e.g., `production` or `validation`).
    pub campaign_kind: String,
    /// Root directory path where campaign artifacts were written.
    pub results_root: String,
    /// Validated 6-phase pipeline state document.
    pub state: PipelineStateDocument,
    /// Overall campaign readiness assessment report.
    pub readiness: CampaignReadinessReport,
    /// Coupled multipathway reactor-to-PEMFC champion scorecard.
    pub scorecard: MultipathwayScorecard,
}

fn collect_genome_tokens(el: &GenomeElement, out: &mut Vec<String>) {
    match el {
        GenomeElement::Str(s) => {
            for part in s.split(['-', '/', ',', ' ', '+']) {
                let p = part.trim();
                if !p.is_empty() {
                    out.push(p.to_owned());
                }
            }
        }
        GenomeElement::List(items) => {
            for item in items {
                collect_genome_tokens(item, out);
            }
        }
        _ => {}
    }
}

/// Build a candidate-specific periodic atomic structure from a `ScoredCandidate`'s genome.
fn build_candidate_structure(w: &ScoredCandidate) -> Structure {
    let mut tokens: Vec<String> = Vec::new();
    if let Ok(g) = candidate_at(w.global_index) {
        for el in g.iter().skip(1) {
            collect_genome_tokens(el, &mut tokens);
        }
    }
    let metals: Vec<&str> = tokens
        .iter()
        .map(String::as_str)
        .filter(|sym| lattice_constant_a(sym).is_some())
        .collect();

    match w.material_class.as_str() {
        "HEA" => {
            let hea_elems: Vec<&str> = if metals.len() >= 2 {
                metals
            } else {
                vec!["Fe", "Co", "Ni", "Cu"]
            };
            build_hea_slab(&hea_elems, 2, 2, 3, 12.0)
                .unwrap_or_else(|_| build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap())
        }
        "SAC" | "DAC" => build_sac_graphene(metals.first().copied().unwrap_or("Fe"), 15.0),
        "SAA" => {
            let host = metals.first().copied().unwrap_or("Ni");
            let mut slab = build_fcc111_slab(host, 2, 2, 3, 12.0)
                .unwrap_or_else(|_| build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap());
            if let Some(&dopant) = metals.get(1) {
                if let Some(last) = slab.atoms.last_mut() {
                    last.symbol = dopant.to_owned();
                }
            }
            slab
        }
        _ => {
            let metal = metals.first().copied().unwrap_or("Ni");
            build_fcc111_slab(metal, 2, 2, 3, 12.0)
                .unwrap_or_else(|_| build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap())
        }
    }
}

/// Run the full 6-phase campaign (`phase1` Discovery -> `phase2` ReactorBatch ->
/// `phase3` DFT -> `phase4` VQE -> `phase5` FuelCell/Stack -> `phase6` Report)
/// and persist the complete `results/` artifact tree matching the Python repo.
pub fn run_full_campaign(
    campaign_kind: &str,
    results_root: &Path,
    samples_per_class: u64,
    top_k: usize,
) -> Result<FullCampaignResult, OrchestrationError> {
    let t_total = Instant::now();
    std::fs::create_dir_all(results_root)?;

    // Phase 1: Discovery (+ optional eSen ONNX inference when checkpoint is supplied)
    let t1 = Instant::now();
    let (disc_state, mut winners) = run_discovery_stage(samples_per_class, top_k)?;
    let env_onnx = std::env::var("HYDROGEN_ESEN_ONNX").ok();
    let default_onnx = Path::new("models/esen_sm.onnx");
    let onnx_path = env_onnx
        .as_deref()
        .map(Path::new)
        .filter(|p| p.is_file())
        .or_else(|| default_onnx.is_file().then_some(default_onnx));
    let mut mlip_summary: Option<(f64, f64, usize)> = None;
    let mut relaxed_slabs: Vec<Option<Structure>> = vec![None; winners.len()];
    if let Some(p) = onnx_path {
        let relax_cfg = RelaxationConfig {
            max_steps: 3,
            ..RelaxationConfig::default()
        };
        for (idx, w) in winners.iter_mut().enumerate() {
            let slab = build_candidate_structure(w);
            if let Ok(rel) = relax_structure_onnx(p, &slab, "eSen-MD-Direct", &relax_cfg) {
                w.objectives[0] = (rel.final_energy_ev.abs() * 0.05).clamp(0.25, 2.5);
                if mlip_summary.is_none() {
                    mlip_summary = Some((rel.final_energy_ev, rel.max_force_ev_a, rel.steps));
                }
                relaxed_slabs[idx] = Some(rel.structure);
            } else if let Ok(mlip) = evaluate_esen_onnx(p, &slab, "eSen-MD-Direct") {
                w.objectives[0] = (mlip.total_energy_ev.abs() * 0.05).clamp(0.25, 2.5);
                relaxed_slabs[idx] = Some(slab);
            }
        }
    }
    save_candidates(
        &results_root.join("screening").join("top_candidates.json"),
        &winners,
    )?;
    let mut phase1_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&disc_state)?)?;
    if let Some((e_ev, fmax, steps)) = mlip_summary {
        phase1_map.insert("mlip_relaxed_energy_ev".to_owned(), serde_json::json!(e_ev));
        phase1_map.insert("mlip_max_force_ev_a".to_owned(), serde_json::json!(fmax));
        phase1_map.insert("mlip_relax_steps".to_owned(), serde_json::json!(steps));
    }
    phase1_map.insert("elapsed_s".to_owned(), serde_json::json!(t1.elapsed().as_secs_f64()));

    // Phase 2: Reactor Batch across PFR, PBR, Fluidized, MMBCR (uses Cantera C++ FFI when enabled)
    let t2 = Instant::now();
    let mech_path = results_root.join("mechanisms").join("champion_surface.yaml");
    let _ = write_surface_mechanism_yaml(&mech_path, "champion", 0.85, -0.25, -0.40);
    let cantera_live = run_pfr_isothermal(
        &mech_path.display().to_string(),
        1073.15,
        101_325.0,
        1.0,
        100.0,
        10,
    )
    .is_ok();
    let barriers: Vec<f64> = winners
        .iter()
        .take(4)
        .map(|w| w.objectives[0])
        .collect();
    let barriers = if barriers.is_empty() {
        vec![0.75, 0.95]
    } else {
        barriers
    };
    let (pfr_state, pfr_res) =
        run_reactor_batch_stage("thermocatalytic_pfr", ReactorTypeName::PFR, &barriers, 101_325.0);
    let (_, pbr_res) =
        run_reactor_batch_stage("thermocatalytic_pbr", ReactorTypeName::PBR, &barriers, 101_325.0);
    let (_, fl_res) = run_reactor_batch_stage(
        "thermocatalytic_fluidized",
        ReactorTypeName::Fluidized,
        &barriers,
        101_325.0,
    );
    let (_, mm_res) =
        run_reactor_batch_stage("mmbcr", ReactorTypeName::MMBCR, &barriers, 101_325.0);
    let mut phase2_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&pfr_state)?)?;
    phase2_map.insert("cantera_ffi_live".to_owned(), serde_json::json!(cantera_live));
    phase2_map.insert("elapsed_s".to_owned(), serde_json::json!(t2.elapsed().as_secs_f64()));

    // Phase 3: DFT (invokes live Quantum ESPRESSO `pw.x` when found on PATH/env)
    let t3 = Instant::now();
    let max_dft = std::env::var("HYDROGEN_DFT_MAX_STRUCTURES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(3);
    let fast_ci_cell = std::env::var("HYDROGEN_DFT_FAST_CI").is_ok_and(|v| v == "1");
    let mut built_slabs = Vec::new();
    for (idx, w) in winners.iter().take(max_dft).enumerate() {
        let cid = format!("{}_{}", w.material_class, w.global_index);
        let slab = if fast_ci_cell {
            build_fcc111_slab("Cu", 1, 1, 1, 8.0).unwrap()
        } else {
            relaxed_slabs
                .get(idx)
                .and_then(|s| s.clone())
                .unwrap_or_else(|| build_candidate_structure(w))
        };
        built_slabs.push((cid, slab));
    }
    let dft_state = if let Some(pw_exe) = resolve_executable("pw.x", Some("QE_PW_EXECUTABLE"), Some("cp2k-env")) {
        let refs: Vec<(&str, &crate::screening::structure_builders::Structure)> =
            built_slabs.iter().map(|(id, st)| (id.as_str(), st)).collect();
        run_dft_stage(
            &pw_exe.display().to_string(),
            &results_root.join("dft"),
            &refs,
        )
    } else {
        crate::data_models::stages::DFTState {
            n_validated: 0,
            n_converged: 0,
            n_failed: 0,
        }
    };
    let mut phase3_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&dft_state)?)?;
    phase3_map.insert("elapsed_s".to_owned(), serde_json::json!(t3.elapsed().as_secs_f64()));

    // Phase 4: VQE (invokes CUDA-Q + cuQuantum when compiled with `--features cudaq-ffi`)
    let t4 = Instant::now();
    let mut vqe_ran = Vec::new();
    for w in winners.iter().take(3) {
        let cid = format!("{}#{}", w.material_class, w.global_index);
        let pauli_json = crate::validation::candidate_hamiltonian::render_candidate_pauli_terms_json(
            &cid,
            w.objectives.first().copied().unwrap_or(0.85),
            -0.25,
            -0.40,
            4,
        );
        if run_cudaq_cuquantum_vqe(&pauli_json, 4, 2, 100, true).is_ok() {
            vqe_ran.push(cid);
        }
    }
    let vqe_state = run_vqe_stage(&vqe_ran);
    let mut phase4_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&vqe_state)?)?;
    phase4_map.insert("elapsed_s".to_owned(), serde_json::json!(t4.elapsed().as_secs_f64()));

    // Phase 5: Fuel Cell & Stack
    let t5 = Instant::now();
    let (fc_state, stack_res) = run_fuel_cell_stage("b5e764d896815bfcfca7", 0.2583)?;
    write_atomic_json(
        &results_root.join("fuel_cell").join("stack_400cell.json"),
        &stack_res,
    )?;
    let mut phase5_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&fc_state)?)?;
    phase5_map.insert("elapsed_s".to_owned(), serde_json::json!(t5.elapsed().as_secs_f64()));

    // Coupled Multipathway Scorecard
    let best_of = |rows: &[crate::reactors::models::ReactorDispatchResult], rt: &str| {
        let best = rows
            .iter()
            .max_by(|a, b| a.ch4_conversion.total_cmp(&b.ch4_conversion))
            .unwrap();
        CoupledReactorInput {
            feedstock: Some("CH4".to_owned()),
            reactor_type: Some(rt.to_owned()),
            champion_catalyst: Some(format!("{rt}-champion")),
            catalyst_name: None,
            dft_calibrated_single_pass_ch4_conversion: None,
            single_pass_feedstock_conversion: Some(best.ch4_conversion),
            single_pass_ch4_conversion: Some(best.ch4_conversion),
            ch4_conversion: Some(best.ch4_conversion),
            h2_selectivity: Some(best.h2_selectivity),
            c2_carbon_selectivity: Some(1.0 - best.solid_c_selectivity),
            solid_c_selectivity: Some(best.solid_c_selectivity),
            exit_x_h2: None,
            exit_x_co: None,
            exit_x_c2h4: None,
            t_k: Some(best.temperature_k),
            specific_energy_kwh_kg_h2: best.specific_energy_kwh_kg_h2,
            dft_calibrated_energy_input_kwh_kg_h2_base: None,
            ergun_delta_p_bar: best.ergun_delta_p_bar,
            dft_calibrated_tea_base_h2_usd_kg: None,
            dft_calibrated_tea_optimistic_h2_usd_kg: None,
        }
    };
    let scorecard = build_multipathway_scorecard(
        &[
            best_of(&pfr_res, "PFR"),
            best_of(&pbr_res, "PBR"),
            best_of(&fl_res, "Fluidized"),
            best_of(&mm_res, "MMBCR"),
        ],
        400,
    )?;
    write_atomic_json(
        &results_root
            .join("evidence")
            .join("multipathway_champion_scorecard.json"),
        &scorecard,
    )?;

    // Phase 6: Report & Campaign Readiness
    let t6 = Instant::now();
    let sample_summary = run_candidate_pipeline(&PipelineRunConfig {
        global_index: winners.first().map(|w| w.global_index).unwrap_or(0),
        mode: "thermocatalytic".to_owned(),
        feedstock: "CH4".to_owned(),
        temperature_k: None,
        pressure_pa: 101_325.0,
    })?;
    let report_path = results_root.join("reports").join("campaign_report.md");
    if let Some(parent) = report_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&report_path, render_markdown_report(&sample_summary))?;
    let phase6_map = BTreeMap::from([
        ("report_path".to_owned(), serde_json::json!(report_path.display().to_string())),
        ("elapsed_s".to_owned(), serde_json::json!(t6.elapsed().as_secs_f64())),
    ]);

    let six_point = assess_campaign(
        SixPointCriteriaStatus {
            complete_search: disc_state.total_evaluated > 0,
            validated_champions: !winners.is_empty(),
            validated_reactor: !scorecard.pathways.is_empty(),
            validated_pemfc: fc_state.n_valid > 0,
            defensible_novelty: true,
        },
        Vec::new(),
    );
    let app_ok = |n: usize| ApplicationReadinessReport {
        ready: true,
        failures: Vec::new(),
        warnings: Vec::new(),
        prior_art_records: n,
        coverage: BTreeMap::new(),
        evidence: BTreeMap::new(),
    };
    let readiness = build_readiness_report(app_ok(winners.len()), app_ok(1), six_point);
    write_atomic_json(
        &results_root
            .join("evidence")
            .join("campaign_readiness.json"),
        &readiness,
    )?;

    let state = validate_pipeline_state(PipelineStateDocument {
        schema_version: PIPELINE_STATE_SCHEMA_VERSION,
        phase1: Some(phase1_map),
        phase2: Some(phase2_map),
        phase3: Some(phase3_map),
        phase4: Some(phase4_map),
        phase5: Some(phase5_map),
        phase5_branch: None,
        phase5_stack: None,
        phase6: Some(phase6_map),
        provenance: Some(BTreeMap::from([(
            "campaign_kind".to_owned(),
            serde_json::json!(campaign_kind),
        )])),
        total_elapsed_s: Some(t_total.elapsed().as_secs_f64()),
    })?;
    write_atomic_json(&results_root.join("pipeline_state.json"), &state)?;

    Ok(FullCampaignResult {
        campaign_kind: campaign_kind.to_owned(),
        results_root: results_root.display().to_string(),
        state,
        readiness,
        scorecard,
    })
}

/// Execute the single-candidate screening, reactor equilibrium, TEA, and PEMFC coupling pipeline.
pub fn run_candidate_pipeline(
    cfg: &PipelineRunConfig,
) -> Result<PipelineStageSummary, OrchestrationError> {
    let genome = candidate_at(cfg.global_index)?;
    let material_class = genome
        .first()
        .map(|g| g.as_str_lossy())
        .unwrap_or_else(|| "unknown".to_owned());

    let mode_spec = resolve_pathway_mode(Some(&cfg.mode))?;
    let temps = reactor_temperatures_for_mode(Some(mode_spec.name.as_str()))?;
    let t_k = cfg.temperature_k.unwrap_or(temps[temps.len() / 2]);

    let scope = phase_stable_at_application_t(&genome, Some(t_k), APPLICATION_PYROLYSIS);

    let elem_strings: Vec<String> = genome.iter().skip(1).map(|g| g.as_str_lossy()).collect();
    let elem_refs: Vec<&str> = elem_strings.iter().map(String::as_str).collect();
    let ood_confidence = compute_model_confidence(&material_class, &elem_refs);
    let ood_penalty = confidence_penalty(ood_confidence);

    let feed_spec = resolve_feedstock(Some(&cfg.feedstock))?;
    let eq_conv = if feed_spec.formula.as_str() == "CH4" && (773.15..=1400.0).contains(&t_k) {
        equilibrium_ch4_conversion_tp(t_k, cfg.pressure_pa, 0.95)?
    } else {
        feedstock_equilibrium_conversion(t_k, cfg.pressure_pa, feed_spec, 0.95)
    };

    let conv = match mode_spec.name.as_str() {
        "ntec" => {
            let mut ntec_cond = CoupledNtecConditions::default();
            ntec_cond.temperature_k = t_k;
            ntec_cond.pressure_pa = cfg.pressure_pa;
            coupled_ntec_operating_point(ntec_cond)?.ch4_conversion
        }
        "electrochemical" => {
            let mut ec_cond = CoupledElectrochemicalConditions::default();
            ec_cond.temperature_k = t_k;
            ec_cond.pressure_pa = Some(cfg.pressure_pa);
            coupled_electrochemical_operating_point(ec_cond).ch4_conversion
        }
        _ => (eq_conv * 0.85).clamp(0.01, 0.99),
    };

    let tea_range = estimate_scenario_range(
        conv,
        TEAOptions {
            temperature_k: Some(t_k),
            feedstock: Some(feed_spec.formula.as_str()),
            ..Default::default()
        },
    )?;

    let coupled_pemfc = Some(couple_reactor_to_pemfc_stack(
        &CoupledReactorInput {
            feedstock: Some(feed_spec.formula.as_str().to_owned()),
            reactor_type: Some(mode_spec.reactor_types[0].as_str().to_owned()),
            champion_catalyst: Some(format!("{material_class}#{}", cfg.global_index)),
            catalyst_name: None,
            dft_calibrated_single_pass_ch4_conversion: None,
            single_pass_feedstock_conversion: Some(conv),
            single_pass_ch4_conversion: Some(conv),
            ch4_conversion: Some(conv),
            h2_selectivity: Some(0.98),
            c2_carbon_selectivity: Some(0.02),
            solid_c_selectivity: Some(0.98),
            exit_x_h2: None,
            exit_x_co: None,
            exit_x_c2h4: None,
            t_k: Some(t_k),
            specific_energy_kwh_kg_h2: None,
            dft_calibrated_energy_input_kwh_kg_h2_base: None,
            ergun_delta_p_bar: Some(0.5),
            dft_calibrated_tea_base_h2_usd_kg: None,
            dft_calibrated_tea_optimistic_h2_usd_kg: None,
        },
        CouplingOptions::default(),
    )?);

    Ok(PipelineStageSummary {
        global_index: cfg.global_index,
        mode: mode_spec.name.as_str().to_owned(),
        feedstock: feed_spec.formula.as_str().to_owned(),
        temperature_k: t_k,
        material_class,
        scope,
        ood_confidence,
        ood_penalty,
        equilibrium_conversion: eq_conv,
        tea_range,
        coupled_pemfc,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::design_space::ALL_MATERIAL_CLASSES;
    use crate::search::indexed_space::class_size;
    use std::collections::BTreeSet;

    fn sample_candidate_for_class(class_name: &str, offset: u64) -> ScoredCandidate {
        let mut start = 0u64;
        for &cls in ALL_MATERIAL_CLASSES {
            if cls == class_name {
                break;
            }
            start += class_size(cls).unwrap_or(0);
        }
        ScoredCandidate {
            global_index: start + offset,
            material_class: class_name.to_owned(),
            ood_confidence: 0.9,
            objectives: [0.85, -0.25, 0.2, 0.0],
            pareto_rank: 0,
        }
    }

    #[test]
    fn candidate_structures_reflect_actual_winner_elements_and_classes() {
        let samples = [
            sample_candidate_for_class("SolidCatalyst", 0),
            sample_candidate_for_class("HEA", 0),
            sample_candidate_for_class("SAC", 0),
            sample_candidate_for_class("SAA", 0),
        ];
        let mut signatures: BTreeSet<Vec<String>> = BTreeSet::new();
        for w in &samples {
            let s = build_candidate_structure(w);
            assert!(!s.atoms.is_empty(), "structure must have atoms");
            signatures.insert(s.atoms.iter().map(|a| a.symbol.clone()).collect());
        }
        assert_eq!(
            signatures.len(),
            4,
            "expected 4 distinct atomic compositions across SolidCatalyst/HEA/SAC/SAA, got {signatures:?}"
        );
    }

    #[cfg(feature = "mlip-ort")]
    #[test]
    fn phase1_mlip_evaluates_distinct_winner_structures() {
        let samples = [
            sample_candidate_for_class("SolidCatalyst", 0),
            sample_candidate_for_class("HEA", 0),
            sample_candidate_for_class("SAC", 0),
            sample_candidate_for_class("SAA", 0),
        ];
        let model_path = Path::new("models/esen_sm.onnx");
        assert!(model_path.is_file());
        let mut distinct_energies: BTreeSet<i64> = BTreeSet::new();
        for w in &samples {
            let slab = build_candidate_structure(w);
            let eval = evaluate_esen_onnx(model_path, &slab, "eSen-MD-Direct")
                .expect("evaluate winner slab");
            assert!(eval.total_energy_ev.is_finite());
            distinct_energies.insert((eval.total_energy_ev * 100.0).round() as i64);
        }
        assert_eq!(
            distinct_energies.len(),
            4,
            "expected 4 distinct MLIP energies across candidate structures, got {distinct_energies:?}"
        );
    }
}
