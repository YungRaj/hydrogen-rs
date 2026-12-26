//! End-to-end pure-Rust pipeline stage orchestration (screening -> reactor -> TEA -> PEMFC).

use crate::data_models::campaigns::{
    validate_pipeline_state, ApplicationReadinessReport, CampaignReadinessReport,
    PipelineStateDocument, SixPointCriteriaStatus, PIPELINE_STATE_SCHEMA_VERSION,
};
use crate::data_models::core::ReactorTypeName;
use crate::economics::tea::{
    estimate_catalyst_lifetime_hours, estimate_catalyst_replacement_ref_usd_kg_h2,
    estimate_scenario_range, TEAOptions, TEAScenarioRangeResult,
};
use crate::electrochemistry::native_models::{
    coupled_electrochemical_operating_point, coupled_ntec_operating_point,
    CoupledElectrochemicalConditions, CoupledNtecConditions,
};
use crate::evidence::campaign_status::assess_campaign;
use crate::evidence::multipathway_scorecard::{
    build_multipathway_scorecard_with_options, MultipathwayScorecard,
};
use crate::evidence::readiness::build_readiness_report;
use crate::evidence::report_generator::render_markdown_report;
use crate::fuel_cell::pemfc::tafel_slope_by_class;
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
use crate::screening::esen_ort::{
    evaluate_adsorption_thermochemistry_onnx, evaluate_adsorption_thermochemistry_onnx_batch,
    evaluate_orr_che_onnx_batch, model_supports_batching, run_literature_controls_onnx,
    AdsorptionThermochemistry, LiteratureControlReport, OrrCheThermochemistry,
};
use crate::screening::fc_cathode_screener::{
    evaluate_orr_pourbaix_stability, screen_cathode_across_membranes,
};
use crate::screening::mlip_neb::{run_mlip_neb_onnx, run_mlip_neb_onnx_batch, MlipNebSummary};
use crate::screening::objectives::element_descriptors;
use crate::screening::ood::{compute_model_confidence, confidence_penalty};
use crate::screening::relaxation::{
    relax_structure_onnx, relax_structures_onnx_batch, RelaxationConfig,
};
use crate::screening::structure_builders::{
    add_adsorbate_hollow, add_ch3_adsorbate_on_top, build_ch_dissociation_endpoints,
    build_fcc111_slab, build_gas_molecule, build_hea_slab, build_max_phase_slab,
    build_molten_metal_slab, build_mxene_slab, build_native_metal_slab, build_perovskite_001_slab,
    build_pristine_graphene, build_rocksalt_100_slab, build_sac_graphene, build_spinel_slab,
    default_magmom, lattice_constant_a, Structure,
};
use crate::screening::synthesizability::evaluate_candidate_synthesizability;
use crate::search::design_space::ALL_MATERIAL_CLASSES;
use crate::search::discovery::fast_non_dominated_sort;
use crate::search::exhaustive_search::ScoredCandidate;
use crate::search::indexed_space::{candidate_at, class_size};
use crate::search::scope::{
    melting_point_k, pemfc_cathode_scope, phase_stable_at_application_t, GenomeElement,
    ScopeResult, ScopeStatus, APPLICATION_PYROLYSIS,
};
use crate::simulation::case_preparation::{
    prepare_moose_ntec_case, prepare_openfoam_fluidized_case,
};

/// Compute the desorption-aware Sabatier effective turnover barrier (eV) at operating
/// temperature: `max(E_act, max(0, -2 ΔG_H), max(0, -ΔG_C))`.
///
/// Surfaces that strongly overbind `H*` (e.g. `O-H` traps on oxides) or `C*` are rate-limited
/// by product desorption (`2 H* -> H2` or `C* -> C(s)`) rather than `C-H` bond cleavage.
/// This keeps ranking purely thermodynamic without element- or class-specific bias.
pub fn sabatier_effective_barrier_ev(e_act_ev: f64, dg_h_ev: f64, dg_c_ev: f64) -> f64 {
    let dg_des_h2 = (-2.0 * dg_h_ev).max(0.0);
    let dg_des_c = (-dg_c_ev).max(0.0);
    e_act_ev.max(dg_des_h2).max(dg_des_c)
}

/// Select up to `max_n` candidate indices with material-class diversity first (top-1 from each
/// distinct class in ranked order, always starting with index 0), then filling remaining slots
/// in ranked order.
pub fn select_diverse_indices(winners: &[ScoredCandidate], max_n: usize) -> Vec<usize> {
    let mut picks: Vec<usize> = Vec::with_capacity(max_n.min(winners.len()));
    let mut seen_classes: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for (idx, w) in winners.iter().enumerate() {
        if picks.len() >= max_n {
            break;
        }
        if seen_classes.insert(w.material_class.as_str()) {
            picks.push(idx);
        }
    }
    for idx in 0..winners.len() {
        if picks.len() >= max_n {
            break;
        }
        if !picks.contains(&idx) {
            picks.push(idx);
        }
    }
    picks
}

/// Classify structural fidelity of a candidate's atomistic slab model so pure-metal alloys
/// are cleanly separated from interstitial rocksalt carbides/nitrides/phosphides/borides
/// (`C`, `N`, `P`, `B` routed to `build_rocksalt_100_slab`) and class-native compounds.
pub fn classify_structure_fidelity(material_class: &str, elems: &[&str]) -> &'static str {
    const INTERSTITIAL_X: &[&str] = &["C", "N", "P", "B"];
    const OTHER_NONMETALS: &[&str] = &["O", "S", "H", "F", "Cl", "Br", "I", "Se", "Te"];
    let is_alloy_class = matches!(
        material_class,
        "SolidCatalyst" | "HEA" | "SAA" | "SupportedNanoparticle"
    );
    if !is_alloy_class {
        "class_native"
    } else if matches!(material_class, "SolidCatalyst" | "SupportedNanoparticle")
        && elems.iter().any(|e| INTERSTITIAL_X.contains(e))
    {
        "interstitial_rocksalt"
    } else if elems
        .iter()
        .any(|e| INTERSTITIAL_X.contains(e) || OTHER_NONMETALS.contains(e))
    {
        "substitutional_nonmetal_caveat"
    } else {
        "all_metal"
    }
}
use crate::simulation::executables::resolve_executable;
use crate::simulation::external_runner::run_external_solver;
use crate::simulation::moose_backend::{build_moose_command, resolve_moose_executable};
use crate::stages::candidate_io::save_candidates;
use crate::stages::dft::{run_dft_neb_stage, run_dft_stage_with_energies};
use crate::stages::discovery::run_discovery_stage;
use crate::stages::fuel_cell::run_fuel_cell_stage_for_class;
use crate::stages::reactor_batch::{run_reactor_batch_stage_with_thermo, CatalystThermoInput};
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

/// Recursively extract valid chemical element symbols from a catalyst genome (skipping class name & non-element params).
pub fn extract_genome_elements(genome: &[GenomeElement]) -> Vec<String> {
    let mut tokens = Vec::new();
    for el in genome.iter().skip(1) {
        collect_genome_tokens(el, &mut tokens);
    }
    tokens
        .into_iter()
        .filter(|s| crate::screening::esen_ort::atomic_number(s) > 0)
        .collect()
}

/// Recursively collect string tokens from a `GenomeElement`.
fn collect_genome_tokens(el: &GenomeElement, out: &mut Vec<String>) {
    match el {
        GenomeElement::Str(s) => out.push(s.clone()),
        GenomeElement::List(items) => {
            for item in items {
                collect_genome_tokens(item, out);
            }
        }
        _ => {}
    }
}

/// Build an atomic `Structure` from a `ScoredCandidate`'s actual genome across all 14 material classes.
pub fn build_candidate_structure(w: &ScoredCandidate) -> Structure {
    let mut tokens: Vec<String> = Vec::new();
    let decoded_genome = candidate_at(w.global_index).ok();
    if let Some(ref g) = decoded_genome {
        for el in g.iter().skip(1) {
            collect_genome_tokens(el, &mut tokens);
        }
    }
    let genome_slot = |idx: usize| -> Option<String> {
        decoded_genome
            .as_ref()
            .and_then(|g| g.get(idx))
            .map(GenomeElement::as_str_lossy)
            .filter(|s| !s.is_empty() && !matches!(s.as_str(), "None" | "none"))
    };
    let metals: Vec<&str> = tokens
        .iter()
        .map(String::as_str)
        .filter(|sym| lattice_constant_a(sym).is_some())
        .collect();

    let build_multi_or_single = |syms: &[&str], default_sym: &str| -> Structure {
        if syms.len() >= 2 {
            build_hea_slab(syms, 2, 2, 3, 12.0)
                .or_else(|_| build_native_metal_slab(syms[0], 2, 2, 3, 12.0))
                .unwrap_or_else(|_| build_native_metal_slab(default_sym, 2, 2, 3, 12.0).unwrap())
        } else {
            let sym = syms.first().copied().unwrap_or(default_sym);
            build_native_metal_slab(sym, 2, 2, 3, 12.0)
                .unwrap_or_else(|_| build_native_metal_slab(default_sym, 2, 2, 3, 12.0).unwrap())
        }
    };

    match w.material_class.as_str() {
        "MoltenMetal" => {
            let host = metals.first().copied().unwrap_or("Sn");
            let promoter = metals.get(1).copied();
            build_molten_metal_slab(host, promoter, 12.0)
                .unwrap_or_else(|_| build_fcc111_slab("Sn", 2, 2, 3, 12.0).unwrap())
        }
        "SolidCatalyst" => {
            let active = metals.first().copied().unwrap_or("Pt");
            // Route interstitial carbide/nitride/phosphide/boride dopants (C, N, P, B) to a true
            // rocksalt B1(100) slab instead of dropping them via lattice_constant_a.
            let interstitial_x = decoded_genome
                .as_ref()
                .and_then(|g| g.get(5))
                .and_then(|el| match el {
                    GenomeElement::List(dops) => dops
                        .iter()
                        .map(GenomeElement::as_str_lossy)
                        .find(|d| matches!(d.as_str(), "C" | "N" | "P" | "B")),
                    _ => None,
                });
            if let Some(x_elem) = interstitial_x {
                let metal_dop = metals
                    .iter()
                    .skip(1)
                    .copied()
                    .find(|&d| d != active && !matches!(d, "C" | "N" | "P" | "B"));
                let second_x = decoded_genome
                    .as_ref()
                    .and_then(|g| g.get(5))
                    .and_then(|el| match el {
                        GenomeElement::List(dops) => dops
                            .iter()
                            .map(GenomeElement::as_str_lossy)
                            .find(|d| {
                                matches!(d.as_str(), "C" | "N" | "P" | "B") && d.as_str() != x_elem
                            }),
                        _ => None,
                    });
                let mut slab = build_rocksalt_100_slab(active, &x_elem, metal_dop, 12.0);
                if let Some(x2) = second_x {
                    // Substitute one top-layer X site so mixed carbonitrides (e.g. Ti-C-N)
                    // and borophosphides (Co-B-P) stay distinct from binary rocksalt slabs.
                    if let Some(top_x) = slab
                        .atoms
                        .iter_mut()
                        .rev()
                        .find(|a| a.symbol == x_elem && !a.fixed)
                    {
                        top_x.symbol = x2;
                    }
                }
                slab
            } else {
                let mut slab = build_native_metal_slab(active, 2, 2, 3, 12.0)
                    .unwrap_or_else(|_| build_native_metal_slab("Pt", 2, 2, 3, 12.0).unwrap());
                for (idx, &dopant) in metals.iter().skip(1).take(2).enumerate() {
                    if dopant != active {
                        let pos = slab.atoms.len().saturating_sub(1 + idx);
                        if let Some(atom) = slab.atoms.get_mut(pos) {
                            atom.symbol = dopant.to_owned();
                            atom.magmom = default_magmom(dopant);
                        }
                    }
                }
                slab
            }
        }
        "SAC" => {
            let metal = metals.first().copied().unwrap_or("Fe");
            build_sac_graphene(metal, 15.0)
        }
        "DAC" => {
            let m1 = metals.first().copied().unwrap_or("Fe");
            let mut sheet = build_sac_graphene(m1, 15.0);
            if let Some(&m2) = metals.get(1) {
                if let Some(m1_pos) = sheet.atoms.iter().find(|a| a.symbol == m1).map(|a| a.position)
                {
                    if let Some(nbr) = sheet
                        .atoms
                        .iter_mut()
                        .filter(|a| a.symbol == "N" || a.symbol == "C")
                        .min_by(|a, b| {
                            let da = (a.position[0] - m1_pos[0]).powi(2)
                                + (a.position[1] - m1_pos[1]).powi(2);
                            let db = (b.position[0] - m1_pos[0]).powi(2)
                                + (b.position[1] - m1_pos[1]).powi(2);
                            da.total_cmp(&db)
                        })
                    {
                        nbr.symbol = m2.to_owned();
                        nbr.magmom = default_magmom(m2);
                    }
                }
            }
            sheet
        }
        "MOF" => {
            let node = metals.first().copied().unwrap_or("Cu");
            build_sac_graphene(node, 15.0)
        }
        "COF" => {
            if let Some(&node) = metals.first() {
                build_sac_graphene(node, 15.0)
            } else {
                build_sac_graphene("N", 15.0)
            }
        }
        "Perovskite" => {
            // Genome: [class, A (g[1]), B (g[2]), B_dopant (g[3]), ...]
            let a_slot = genome_slot(1);
            let b_slot = genome_slot(2);
            let d_slot = genome_slot(3);
            let a_site = a_slot.as_deref().or_else(|| metals.first().copied()).unwrap_or("La");
            let b_site = b_slot.as_deref().or_else(|| metals.get(1).copied()).unwrap_or("Co");
            let b_dop = d_slot.as_deref();
            build_perovskite_001_slab(a_site, b_site, b_dop, 12.0)
        }
        "MetalHydride" => build_multi_or_single(&metals, "Mg"),
        "MAXPhase" => {
            // Genome: [class, M (g[1]), A (g[2]), X (g[3]), n (g[4]), m_dopant (g[5]), facet (g[6])]
            // Read slots directly so non-metallic A elements (S, P) never drop out and shift m_dopant into A.
            let m_slot = genome_slot(1);
            let a_slot = genome_slot(2);
            let x_slot = genome_slot(3);
            let d_slot = genome_slot(5);
            let m_elem = m_slot.as_deref().or_else(|| metals.first().copied()).unwrap_or("Ti");
            let a_elem = a_slot.as_deref().or_else(|| metals.get(1).copied()).unwrap_or("Al");
            let x_elem = x_slot
                .as_deref()
                .filter(|&t| matches!(t, "C" | "N"))
                .unwrap_or("C");
            let m_dop = d_slot.as_deref();
            build_max_phase_slab(m_elem, a_elem, x_elem, m_dop, 12.0)
        }
        "HEA" => {
            let hea_elems: Vec<&str> = if metals.len() >= 2 {
                metals
            } else {
                vec!["Fe", "Co", "Ni", "Cu"]
            };
            build_hea_slab(&hea_elems, 2, 2, 3, 12.0)
                .unwrap_or_else(|_| build_fcc111_slab("Fe", 2, 2, 3, 12.0).unwrap())
        }
        "Spinel" => {
            // Genome: [class, A (g[1]), B (g[2]), dopant (g[3]), ...]
            let a_slot = genome_slot(1);
            let b_slot = genome_slot(2);
            let d_slot = genome_slot(3);
            let a_metal = a_slot.as_deref().or_else(|| metals.first().copied()).unwrap_or("Co");
            let b_metal = b_slot.as_deref().or_else(|| metals.get(1).copied()).unwrap_or("Al");
            let dop = d_slot.as_deref().filter(|d| crate::screening::esen_ort::atomic_number(d) > 0);
            build_spinel_slab(a_metal, b_metal, dop, 12.0)
        }
        "MXene" => {
            // Genome: [class, M (g[1]), X (g[2]), n (g[3]), termination (g[4]), sac_metal (g[5])]
            let m_slot = genome_slot(1);
            let x_slot = genome_slot(2);
            let t_slot = genome_slot(4);
            let s_slot = genome_slot(5);
            let m_elem = m_slot.as_deref().or_else(|| metals.first().copied()).unwrap_or("Ti");
            let x_elem = x_slot
                .as_deref()
                .filter(|&t| matches!(t, "C" | "N"))
                .unwrap_or("C");
            let sac_metal = s_slot.as_deref().filter(|d| crate::screening::esen_ort::atomic_number(d) > 0);
            build_mxene_slab(m_elem, x_elem, t_slot.as_deref(), sac_metal, 12.0)
        }
        "SAA" => {
            // SAA genome order: [class, trace_metal, host_metal, facet, loading_ppm]
            let host = metals.get(1).copied().or_else(|| metals.first().copied()).unwrap_or("Cu");
            let mut slab = build_native_metal_slab(host, 2, 2, 3, 12.0)
                .unwrap_or_else(|_| build_native_metal_slab("Cu", 2, 2, 3, 12.0).unwrap());
            if let Some(&trace) = metals.first() {
                if trace != host {
                    if let Some(last) = slab.atoms.last_mut() {
                        last.symbol = trace.to_owned();
                        last.magmom = default_magmom(trace);
                    }
                }
            }
            slab
        }
        "MetalFreeCarbon" => {
            // Genome: [class, n_type, n_frac, defect_type, substrate, dopant]
            let dopant = tokens
                .last()
                .map(String::as_str)
                .filter(|&d| matches!(d, "B" | "S" | "P" | "F"))
                .unwrap_or("N");
            build_sac_graphene(dopant, 15.0)
        }
        other => {
            let sym = metals.first().copied().unwrap_or(other);
            build_fcc111_slab(sym, 2, 2, 3, 12.0)
                .unwrap_or_else(|_| build_sac_graphene("N", 15.0))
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
    let (mut disc_state, mut winners) = run_discovery_stage(samples_per_class, top_k)?;
    let env_onnx = std::env::var("HYDROGEN_ESEN_ONNX").ok();
    let batched_onnx = Path::new("models/esen_sm_batched.onnx");
    let default_onnx = Path::new("models/esen_sm.onnx");
    let onnx_path = env_onnx
        .as_deref()
        .map(Path::new)
        .filter(|p| p.is_file())
        .or_else(|| batched_onnx.is_file().then_some(batched_onnx))
        .or_else(|| default_onnx.is_file().then_some(default_onnx));
    let mut mlip_summary: Option<(f64, f64, usize)> = None;
    let mut mlip_thermo: Option<AdsorptionThermochemistry> = None;
    let mut mlip_neb: Option<MlipNebSummary> = None;
    let mut phase0_controls: Option<LiteratureControlReport> = None;
    let mut winner_thermos: Vec<Option<AdsorptionThermochemistry>> = vec![None; winners.len()];
    let mut relaxed_slabs: Vec<Option<Structure>> = vec![None; winners.len()];
    let resort_winners = |winners: &mut Vec<ScoredCandidate>,
                          thermos: &mut Vec<Option<AdsorptionThermochemistry>>,
                          slabs: &mut Vec<Option<Structure>>| {
        if winners.is_empty() {
            return;
        }
        // Rank purely on desorption-aware raw MLIP physics [E_act_eff, -coking_index, overbinding]
        // (excluding OOD and cost penalties from objectives[3] so novel/exotic materials compete fairly,
        // while keeping raw E_act_bep in objectives[0] to avoid double-counting in Cantera).
        let eff_barrier = |idx: usize| -> f64 {
            let ea = winners[idx].objectives[0];
            match thermos[idx].as_ref() {
                Some(th) => sabatier_effective_barrier_ev(ea, th.dg_h_ev, th.dg_c_ev),
                None => ea,
            }
        };
        let obj_vecs: Vec<Vec<f64>> = winners
            .iter()
            .enumerate()
            .map(|(i, w)| vec![eff_barrier(i), w.objectives[1], w.objectives[2]])
            .collect();
        let fronts = fast_non_dominated_sort(&obj_vecs);
        let mut order: Vec<(usize, usize)> = Vec::with_capacity(winners.len());
        for (rank, mut front) in fronts.into_iter().enumerate() {
            front.sort_by(|&a, &b| {
                let has_a = thermos[a].is_some();
                let has_b = thermos[b].is_some();
                has_b
                    .cmp(&has_a)
                    .then_with(|| eff_barrier(a).total_cmp(&eff_barrier(b)))
                    .then_with(|| winners[a].objectives[1].total_cmp(&winners[b].objectives[1]))
            });
            for idx in front {
                order.push((idx, rank));
            }
        }
        let old_w = std::mem::take(winners);
        let old_t = std::mem::take(thermos);
        let old_s = std::mem::take(slabs);
        for (idx, rank) in order {
            let mut w = old_w[idx].clone();
            w.pareto_rank = rank;
            winners.push(w);
            thermos.push(old_t[idx].clone());
            slabs.push(old_s[idx].clone());
        }
    };
    if let Some(p) = onnx_path {
        // Phase 0: fast batched positive/negative literature controls (Ni, Pt, Pd vs Cu, Au, Ag)
        if !std::env::var("HYDROGEN_SKIP_PHASE0_CONTROLS").is_ok_and(|v| v == "1") {
            if let Ok(ctrl) = run_literature_controls_onnx(p, "eSen-MD-Direct") {
                phase0_controls = Some(ctrl);
            }
        }
        if model_supports_batching(p) && !winners.is_empty() {
            // 4-wave lock-step batched GPU execution (slabs -> adsorption -> re-rank -> NEB endpoints -> NEB FIRE)
            let raw_slabs: Vec<Structure> = winners.iter().map(build_candidate_structure).collect();
            let slab_cfgs: Vec<RelaxationConfig> = winners
                .iter()
                .map(|w| {
                    let is_complex = matches!(
                        w.material_class.as_str(),
                        "Perovskite" | "Spinel" | "MAXPhase" | "MXene" | "MoltenMetal"
                    );
                    RelaxationConfig {
                        max_steps: if is_complex { 15 } else { 8 },
                        fmax_ev_a: if is_complex { 0.15 } else { 0.08 },
                        ..RelaxationConfig::default()
                    }
                })
                .collect();
            let slab_refs: Vec<&Structure> = raw_slabs.iter().collect();
            let relaxed = relax_structures_onnx_batch(p, &slab_refs, "eSen-MD-Direct", &slab_cfgs);

            let mut thermo_indices = Vec::new();
            let mut thermo_inputs_owned: Vec<(Structure, f64, String)> = Vec::new();
            for (idx, res) in relaxed.into_iter().enumerate() {
                if let Ok(rel) = res {
                    if mlip_summary.is_none() {
                        mlip_summary = Some((rel.final_energy_ev, rel.max_force_ev_a, rel.steps));
                    }
                    relaxed_slabs[idx] = Some(rel.structure.clone());
                    thermo_indices.push(idx);
                    thermo_inputs_owned.push((
                        rel.structure,
                        rel.final_energy_ev,
                        winners[idx].material_class.clone(),
                    ));
                }
            }
            if !thermo_inputs_owned.is_empty() {
                let thermo_refs: Vec<(&Structure, f64, &str)> = thermo_inputs_owned
                    .iter()
                    .map(|(s, e, c)| (s, *e, c.as_str()))
                    .collect();
                if let Ok(thermos) = evaluate_adsorption_thermochemistry_onnx_batch(
                    p,
                    &thermo_refs,
                    "eSen-MD-Direct",
                    1073.15,
                ) {
                    for (idx, thermo) in thermo_indices.into_iter().zip(thermos.into_iter()) {
                        winners[idx].objectives[0] = thermo.e_act_bep_ev;
                        // Minimization vector: -coking_index_ev so more positive coking_index (less coking) is smaller.
                        winners[idx].objectives[1] = (-thermo.coking_index_ev).clamp(-2.5, 2.5);
                        winners[idx].objectives[2] =
                            ((-2.0 * thermo.de_h_ev).max(-thermo.de_c_ev).max(0.0)).clamp(0.0, 2.5);
                        winner_thermos[idx] = Some(thermo);
                    }
                }
            }
            // Re-rank AFTER MLIP thermochemistry so NEB runs on true post-MLIP top candidates, not proxy winners.
            resort_winners(&mut winners, &mut winner_thermos, &mut relaxed_slabs);
            let mut neb_indices = Vec::new();
            let mut neb_raw_endpoints: Vec<Structure> = Vec::new();
            for idx in 0..winners.len() {
                if neb_indices.len() >= 3 {
                    break;
                }
                if let Some(ref slab_st) = relaxed_slabs[idx] {
                    if winner_thermos[idx].is_some() {
                        let mut frozen_rel = slab_st.clone();
                        for a in &mut frozen_rel.atoms {
                            a.fixed = true;
                        }
                        let (raw_init, raw_final) = build_ch_dissociation_endpoints(&frozen_rel);
                        neb_indices.push(idx);
                        neb_raw_endpoints.push(raw_init);
                        neb_raw_endpoints.push(raw_final);
                    }
                }
            }
            if !neb_raw_endpoints.is_empty() {
                let end_cfg = RelaxationConfig {
                    max_steps: 12,
                    fmax_ev_a: 0.15,
                    ..RelaxationConfig::default()
                };
                let ep_refs: Vec<&Structure> = neb_raw_endpoints.iter().collect();
                let ep_cfgs = vec![end_cfg; ep_refs.len()];
                let ep_relaxed =
                    relax_structures_onnx_batch(p, &ep_refs, "eSen-MD-Direct", &ep_cfgs);
                let mut pairs = Vec::with_capacity(neb_indices.len());
                for j in 0..neb_indices.len() {
                    if let (Ok(r0), Ok(r1)) = (&ep_relaxed[2 * j], &ep_relaxed[2 * j + 1]) {
                        pairs.push((r0.structure.clone(), r1.structure.clone()));
                    }
                }
                if !pairs.is_empty() {
                    let neb_results =
                        run_mlip_neb_onnx_batch(p, &pairs, 5, 1.0, 120, 0.35, "eSen-MD-Direct");
                    for res in neb_results {
                        if let Ok(neb) = res {
                            // Record coarse 5-image NEB without overwriting the 4-probe BEP
                            // objective[0], keeping ranking apples-to-apples across all winners.
                            if mlip_neb.is_none()
                                || (neb.converged
                                    && !mlip_neb.as_ref().is_some_and(|m| m.converged))
                            {
                                mlip_neb = Some(neb);
                            }
                        }
                    }
                }
            }
        } else {
        use rayon::prelude::*;
        let n_workers = std::env::var("HYDROGEN_PHASE1_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                if cfg!(feature = "mlip-ort-cuda") {
                    crate::screening::esen_ort::default_mlip_stream_count().max(4)
                } else {
                    1
                }
            })
            .max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_workers)
            .build()
            .ok();
        let eval_one = |(idx, w): (usize, &mut crate::search::exhaustive_search::ScoredCandidate)| -> (
            Option<AdsorptionThermochemistry>,
            Option<MlipNebSummary>,
            Option<(f64, f64, usize)>,
            Option<Structure>,
        ) {
            let slab = build_candidate_structure(w);
            let n_atoms = slab.atoms.len().max(1) as f64;
            let is_complex_slab = matches!(
                w.material_class.as_str(),
                "Perovskite" | "Spinel" | "MAXPhase" | "MXene" | "MoltenMetal"
            );
            let relax_cfg = RelaxationConfig {
                max_steps: if is_complex_slab { 15 } else { 3 },
                fmax_ev_a: if is_complex_slab { 0.15 } else { 0.05 },
                ..RelaxationConfig::default()
            };
            let mut local_thermo = None;
            let mut local_neb = None;
            let mut local_summary = None;
            let mut local_slab = None;
            if let Ok(rel) = relax_structure_onnx(p, &slab, "eSen-MD-Direct", &relax_cfg) {
                local_slab = Some(rel.structure.clone());
                if let Ok(thermo) = evaluate_adsorption_thermochemistry_onnx(
                    p,
                    &rel.structure,
                    &w.material_class,
                    "eSen-MD-Direct",
                ) {
                    w.objectives[0] = thermo.e_act_bep_ev;
                    w.objectives[1] = (-thermo.coking_index_ev).clamp(-2.5, 2.5);
                    w.objectives[2] =
                        ((-2.0 * thermo.de_h_ev).max(-thermo.de_c_ev).max(0.0)).clamp(0.0, 2.5);
                    local_thermo = Some(thermo);
                }
                if idx < 3 {
                    let mut frozen_rel = rel.structure.clone();
                    for a in &mut frozen_rel.atoms {
                        a.fixed = true;
                    }
                    let (raw_init, raw_final) = build_ch_dissociation_endpoints(&frozen_rel);
                    let end_cfg = RelaxationConfig {
                        max_steps: 12,
                        fmax_ev_a: 0.15,
                        ..RelaxationConfig::default()
                    };
                    let (r_init, r_final) = rayon::join(
                        || relax_structure_onnx(p, &raw_init, "eSen-MD-Direct", &end_cfg),
                        || relax_structure_onnx(p, &raw_final, "eSen-MD-Direct", &end_cfg),
                    );
                    if let (Ok(init_r), Ok(final_r)) = (r_init, r_final) {
                        if let Ok(neb) = run_mlip_neb_onnx(
                            p,
                            &init_r.structure,
                            &final_r.structure,
                            5,
                            1.0,
                            120,
                            0.35,
                            "eSen-MD-Direct",
                        ) {
                            local_neb = Some(neb);
                        }
                    }
                }
                local_summary = Some((rel.final_energy_ev, rel.max_force_ev_a, rel.steps));
            }
            let _ = n_atoms;
            (local_thermo, local_neb, local_summary, local_slab)
        };
        let results: Vec<_> = if let Some(tp) = pool {
            tp.install(|| winners.par_iter_mut().enumerate().map(eval_one).collect())
        } else {
            winners.iter_mut().enumerate().map(eval_one).collect()
        };
        for (idx, (th, nb, sm, sl)) in results.into_iter().enumerate() {
            if th.is_some() {
                winner_thermos[idx] = th;
            }
            if sl.is_some() {
                relaxed_slabs[idx] = sl;
            }
            if let Some(neb) = nb {
                if mlip_neb.is_none()
                    || (neb.converged && !mlip_neb.as_ref().is_some_and(|m| m.converged))
                {
                    mlip_neb = Some(neb);
                }
            }
            if mlip_summary.is_none() && sm.is_some() {
                mlip_summary = sm;
            }
        }
        }
        resort_winners(&mut winners, &mut winner_thermos, &mut relaxed_slabs);
        mlip_thermo = winner_thermos.first().and_then(|t| t.clone());
        if let Some(best_w) = winners.first() {
            disc_state.best_e_act = Some(best_w.objectives[0]);
        }
    }
    save_candidates(
        &results_root.join("screening").join("top_candidates.json"),
        &winners,
    )?;
    // Export class-diverse relaxed slabs (extended XYZ) so downstream cross-model triangulation
    // or manual DFT runs work even when HYDROGEN_DFT_MAX_STRUCTURES=0.
    let export_slabs_n = std::env::var("HYDROGEN_EXPORT_SLABS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(24);
    if export_slabs_n > 0 && relaxed_slabs.iter().any(Option::is_some) {
        let slabs_dir = results_root.join("screening").join("slabs");
        if std::fs::create_dir_all(&slabs_dir).is_ok() {
            let ref_gr = build_pristine_graphene(4, 4, 15.0);
            let _ = ref_gr.write_xyz(&slabs_dir.join("ref_graphene.extxyz"));
            // Reserve half of exported slabs for oxidation-tolerant candidates (ΔE_O > -0.75 eV)
            // so downstream 3-MLIP triangulation and DFT cover both fastest-overall and
            // moisture-tolerant hits instead of only UHP-only oxophilic alloys.
            let tol_quota = export_slabs_n / 2;
            let mut export_picks: Vec<usize> = Vec::with_capacity(export_slabs_n);
            let tol_indices: Vec<usize> = (0..winners.len())
                .filter(|&i| {
                    winner_thermos
                        .get(i)
                        .and_then(|t| t.as_ref())
                        .and_then(|t| t.de_o_ev)
                        .is_some_and(|o| o > -0.75)
                })
                .collect();
            let tol_winners: Vec<ScoredCandidate> =
                tol_indices.iter().map(|&i| winners[i].clone()).collect();
            for rel_i in select_diverse_indices(&tol_winners, tol_quota) {
                export_picks.push(tol_indices[rel_i]);
            }
            for idx in select_diverse_indices(&winners, export_slabs_n) {
                if export_picks.len() >= export_slabs_n {
                    break;
                }
                if !export_picks.contains(&idx) {
                    export_picks.push(idx);
                }
            }
            for idx in export_picks {
                if let Some(ref st) = relaxed_slabs[idx] {
                    let w = &winners[idx];
                    let cid = format!("{}_{}", w.material_class, w.global_index);
                    let _ = st.write_xyz(&slabs_dir.join(format!("{cid}.extxyz")));
                }
            }
        }
    }
    let mut phase1_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&disc_state)?)?;
    if let Some((e_ev, fmax, steps)) = mlip_summary {
        phase1_map.insert("mlip_relaxed_energy_ev".to_owned(), serde_json::json!(e_ev));
        phase1_map.insert("mlip_max_force_ev_a".to_owned(), serde_json::json!(fmax));
        phase1_map.insert("mlip_relax_steps".to_owned(), serde_json::json!(steps));
    }
    if let Some(thermo) = mlip_thermo {
        phase1_map.insert("mlip_de_c_ev".to_owned(), serde_json::json!(thermo.de_c_ev));
        phase1_map.insert("mlip_de_h_ev".to_owned(), serde_json::json!(thermo.de_h_ev));
        phase1_map.insert(
            "mlip_coking_index_ev".to_owned(),
            serde_json::json!(thermo.coking_index_ev),
        );
        phase1_map.insert(
            "mlip_e_act_bep_ev".to_owned(),
            serde_json::json!(thermo.e_act_bep_ev),
        );
        phase1_map.insert("mlip_dg_c_1073k_ev".to_owned(), serde_json::json!(thermo.dg_c_ev));
        phase1_map.insert("mlip_dg_h_1073k_ev".to_owned(), serde_json::json!(thermo.dg_h_ev));
        phase1_map.insert(
            "mlip_dg_coking_index_ev".to_owned(),
            serde_json::json!(thermo.dg_coking_index_ev),
        );
    }
    if let Some(neb) = mlip_neb {
        phase1_map.insert(
            "mlip_neb_forward_barrier_ev".to_owned(),
            serde_json::json!(neb.forward_barrier_ev),
        );
        phase1_map.insert(
            "mlip_neb_reverse_barrier_ev".to_owned(),
            serde_json::json!(neb.reverse_barrier_ev),
        );
        phase1_map.insert(
            "mlip_neb_converged".to_owned(),
            serde_json::json!(neb.converged),
        );
    }
    phase1_map.insert("elapsed_s".to_owned(), serde_json::json!(t1.elapsed().as_secs_f64()));

    // Phase 2: Reactor Batch across PFR, PBR, Fluidized, MMBCR (uses Cantera C++ FFI when enabled)
    let t2 = Instant::now();
    let mech_path = results_root.join("mechanisms").join("champion_surface.yaml");
    let (champ_name, ea_ch4_ev, de_h_ev, de_c_ev) = if let Some(w) = winners.first() {
        let th = winner_thermos.first().and_then(|t| t.as_ref());
        (
            format!("{}_{}", w.material_class, w.global_index),
            w.objectives[0],
            th.map(|t| t.de_h_ev).unwrap_or(-0.25),
            th.map(|t| t.de_c_ev).unwrap_or(0.50),
        )
    } else {
        ("fallback_unscreened".to_owned(), 0.85, -0.25, 0.50)
    };
    let _ = write_surface_mechanism_yaml(&mech_path, &champ_name, ea_ch4_ev, de_h_ev, de_c_ev);
    let cantera_live = run_pfr_isothermal(
        &mech_path.display().to_string(),
        1073.15,
        101_325.0,
        1.0,
        100.0,
        10,
    )
    .is_ok();
    let thermo_input_for = |idx: usize, w: &ScoredCandidate| -> CatalystThermoInput {
        let th = winner_thermos.get(idx).and_then(|t| t.as_ref());
        CatalystThermoInput {
            e_act_ev: w.objectives[0],
            de_h_ev: th.map(|t| t.de_h_ev).unwrap_or(-0.25),
            de_c_ev: th.map(|t| t.de_c_ev).unwrap_or(0.50),
        }
    };
    let solid_inputs: Vec<CatalystThermoInput> = winners
        .iter()
        .enumerate()
        .filter(|(_, w)| w.material_class != "MoltenMetal")
        .take(4)
        .map(|(i, w)| thermo_input_for(i, w))
        .collect();
    let molten_inputs: Vec<CatalystThermoInput> = winners
        .iter()
        .enumerate()
        .filter(|(_, w)| w.material_class == "MoltenMetal")
        .take(4)
        .map(|(i, w)| thermo_input_for(i, w))
        .collect();
    let fallback_inputs = winners
        .first()
        .map(|w| vec![thermo_input_for(0, w)])
        .unwrap_or_else(|| {
            vec![
                CatalystThermoInput {
                    e_act_ev: 0.75,
                    de_h_ev: -0.25,
                    de_c_ev: 0.50,
                },
                CatalystThermoInput {
                    e_act_ev: 0.95,
                    de_h_ev: -0.25,
                    de_c_ev: 0.50,
                },
            ]
        });
    let solid_b = if solid_inputs.is_empty() {
        fallback_inputs.clone()
    } else {
        solid_inputs
    };
    let molten_b = if molten_inputs.is_empty() {
        fallback_inputs
    } else {
        molten_inputs
    };
    let (pfr_state, pfr_res) =
        run_reactor_batch_stage_with_thermo("thermocatalytic_pfr", ReactorTypeName::PFR, &solid_b, 101_325.0);
    let (_, pbr_res) =
        run_reactor_batch_stage_with_thermo("thermocatalytic_pbr", ReactorTypeName::PBR, &solid_b, 101_325.0);
    let (_, fl_res) = run_reactor_batch_stage_with_thermo(
        "thermocatalytic_fluidized",
        ReactorTypeName::Fluidized,
        &solid_b,
        101_325.0,
    );
    let (_, mm_res) =
        run_reactor_batch_stage_with_thermo("mmbcr", ReactorTypeName::MMBCR, &molten_b, 101_325.0);
    let of_dir = results_root.join("continuum").join("openfoam_fluidized");
    let openfoam_case_prepared = prepare_openfoam_fluidized_case(&of_dir, 0.35, 1073.15, 101_325.0).is_ok();
    let openfoam_live = if openfoam_case_prepared {
        resolve_executable("multiphaseEulerFoam", Some("OPENFOAM_EXECUTABLE"), None)
            .is_some_and(|exe| {
                run_external_solver(
                    &exe.display().to_string(),
                    &["-case", &of_dir.display().to_string()],
                    &of_dir,
                    "thermocatalytic_fluidized",
                )
                .is_ok_and(|(_, _, ok)| ok)
            })
    } else {
        false
    };
    let moose_dir = results_root.join("continuum").join("moose_ntec");
    let moose_case_prepared = prepare_moose_ntec_case(&moose_dir, 473.15, 1500.0).is_ok();
    let moose_live = if moose_case_prepared {
        resolve_moose_executable().is_some_and(|exe| {
            let cmd = build_moose_command(&exe, Path::new("ntec_coupled.i"), &BTreeMap::new());
            let refs: Vec<&str> = cmd.iter().skip(1).map(String::as_str).collect();
            run_external_solver(&exe.display().to_string(), &refs, &moose_dir, "ntec")
                .is_ok_and(|(_, _, ok)| ok)
        })
    } else {
        false
    };
    let mut phase2_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&pfr_state)?)?;
    phase2_map.insert("cantera_ffi_live".to_owned(), serde_json::json!(cantera_live));
    phase2_map.insert("openfoam_case_prepared".to_owned(), serde_json::json!(openfoam_case_prepared));
    phase2_map.insert("openfoam_live".to_owned(), serde_json::json!(openfoam_live));
    phase2_map.insert("moose_case_prepared".to_owned(), serde_json::json!(moose_case_prepared));
    phase2_map.insert("moose_live".to_owned(), serde_json::json!(moose_live));
    phase2_map.insert("elapsed_s".to_owned(), serde_json::json!(t2.elapsed().as_secs_f64()));

    // Phase 3: DFT (invokes live Quantum ESPRESSO `pw.x` when found on PATH/env)
    let t3 = Instant::now();
    let max_dft = std::env::var("HYDROGEN_DFT_MAX_STRUCTURES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(3);
    let fast_ci_cell = std::env::var("HYDROGEN_DFT_FAST_CI").is_ok_and(|v| v == "1");
    let run_dft_ads = std::env::var("HYDROGEN_DFT_ADSORPTION").is_ok_and(|v| v == "1");
    let run_dft_ch3 = std::env::var("HYDROGEN_DFT_EXPLICIT_CH3").is_ok_and(|v| v == "1");
    let run_dft_neb = std::env::var("HYDROGEN_DFT_NEB").is_ok_and(|v| v == "1");
    // Select up to max_dft candidates with class diversity first (top-1 from each distinct
    // material class, always starting with Rank 1) so DFT validates the full discovery frontier
    // rather than multiple near-identical candidates from a single class.
    let dft_pick_indices = select_diverse_indices(&winners, max_dft);
    let mut built_slabs = Vec::new();
    for &idx in &dft_pick_indices {
        let w = &winners[idx];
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
    let mut ads_structures: Vec<(String, crate::screening::structure_builders::Structure)> =
        Vec::new();
    if (run_dft_ads || run_dft_ch3) && !built_slabs.is_empty() {
        let ref_gr = build_pristine_graphene(4, 4, 15.0);
        debug_assert!(ref_gr.atoms.iter().all(|a| a.symbol == "C"));
        ads_structures.push(("ref_H2".to_owned(), build_gas_molecule("H2", 15.0)));
        ads_structures.push(("ref_graphene".to_owned(), ref_gr));
        if run_dft_ch3 {
            ads_structures.push(("ref_CH4".to_owned(), build_gas_molecule("CH4", 15.0)));
        }
        for (cid, slab) in built_slabs.iter().take(3) {
            ads_structures.push((format!("{cid}__C"), add_adsorbate_hollow(slab, "C", 1.15)));
            ads_structures.push((format!("{cid}__H"), add_adsorbate_hollow(slab, "H", 1.00)));
            if run_dft_ch3 {
                ads_structures.push((format!("{cid}__CH3"), add_ch3_adsorbate_on_top(slab, 2.00)));
            }
        }
    }
    let (dft_state, dft_energies, dft_adsorption, dft_neb_records) = if let Some(pw_exe) =
        resolve_executable("pw.x", Some("QE_PW_EXECUTABLE"), Some("cp2k-env"))
    {
        let pw_str = pw_exe.display().to_string();
        let dft_root = results_root.join("dft");
        let n_slabs = built_slabs.len();
        let mut combined_refs: Vec<(&str, &crate::screening::structure_builders::Structure)> =
            built_slabs.iter().map(|(id, st)| (id.as_str(), st)).collect();
        if (run_dft_ads || run_dft_ch3) && !ads_structures.is_empty() {
            combined_refs.extend(ads_structures.iter().map(|(id, st)| (id.as_str(), st)));
        }
        let (_, all_en) = run_dft_stage_with_energies(&pw_str, &dft_root, &combined_refs);
        let slab_ids: std::collections::HashSet<&str> =
            built_slabs.iter().map(|(id, _)| id.as_str()).collect();
        let en: Vec<(String, f64)> = all_en
            .iter()
            .filter(|(cid, _)| slab_ids.contains(cid.as_str()))
            .cloned()
            .collect();
        let n_slab_conv = en.len();
        let st = crate::data_models::stages::DFTState {
            n_validated: n_slabs,
            n_converged: n_slab_conv,
            n_failed: n_slabs.saturating_sub(n_slab_conv),
        };
        let mut ads_records = Vec::new();
        if (run_dft_ads || run_dft_ch3) && !ads_structures.is_empty() {
            let e_map: std::collections::HashMap<String, f64> = all_en.into_iter().collect();
            let e_h2 = e_map.get("ref_H2").copied();
            let e_ch4 = e_map.get("ref_CH4").copied();
            let n_graphene = ads_structures
                .iter()
                .find(|(id, _)| id == "ref_graphene")
                .map(|(_, s)| s.atoms.len().max(1) as f64)
                .unwrap_or(32.0);
            let e_c_ref = e_map.get("ref_graphene").copied().map(|e| e / n_graphene);
            for (slot, (cid, _)) in built_slabs.iter().take(3).enumerate() {
                if let Some(&e_slab) = e_map.get(cid) {
                    let de_c = e_map
                        .get(&format!("{cid}__C"))
                        .zip(e_c_ref)
                        .map(|(&ec, er)| ec - e_slab - er);
                    let de_h = e_map
                        .get(&format!("{cid}__H"))
                        .zip(e_h2)
                        .map(|(&eh, eh2)| eh - e_slab - 0.5 * eh2);
                    let de_rxn_ch3_h = e_map
                        .get(&format!("{cid}__CH3"))
                        .zip(e_map.get(&format!("{cid}__H")))
                        .zip(e_ch4)
                        .map(|((&ech3, &eh), ech4)| (ech3 - e_slab) + (eh - e_slab) - ech4);
                    let dft_ea_explicit_bep =
                        de_rxn_ch3_h.map(|dr| (0.87 + 0.75 * dr).max(dr).max(0.05));
                    let coking = de_c.zip(de_h).map(|(c, h)| c - 2.0 * h);
                    let w_idx = dft_pick_indices.get(slot).copied().unwrap_or(slot);
                    let mlip_th = winner_thermos.get(w_idx).and_then(|t| t.as_ref());
                    let res_c = de_c.zip(mlip_th.map(|t| t.de_c_ev)).map(|(d, m)| d - m);
                    let res_h = de_h.zip(mlip_th.map(|t| t.de_h_ev)).map(|(d, m)| d - m);
                    ads_records.push(serde_json::json!({
                        "cid": cid,
                        "dft_slab_ev": e_slab,
                        "dft_de_c_ev": de_c,
                        "dft_de_h_ev": de_h,
                        "dft_de_rxn_ch3_h_ev": de_rxn_ch3_h,
                        "dft_e_act_explicit_bep_ev": dft_ea_explicit_bep,
                        "dft_coking_index_ev": coking,
                        "mlip_de_c_ev": mlip_th.map(|t| t.de_c_ev),
                        "mlip_de_h_ev": mlip_th.map(|t| t.de_h_ev),
                        "dft_residual_c_ev": res_c,
                        "dft_residual_h_ev": res_h,
                    }));
                }
            }
        }
        let mut neb_records = Vec::new();
        if run_dft_neb && !built_slabs.is_empty() {
            if let Some(neb_exe) =
                resolve_executable("neb.x", Some("QE_NEB_EXECUTABLE"), Some("qe-env"))
            {
                let max_neb = std::env::var("HYDROGEN_DFT_NEB_MAX")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(2)
                    .min(built_slabs.len());
                let owned_pairs: Vec<(String, Structure, Structure)> = built_slabs
                    .iter()
                    .take(max_neb)
                    .map(|(cid, slab)| {
                        let mut frozen = slab.clone();
                        for a in &mut frozen.atoms {
                            a.fixed = true;
                        }
                        let (init_s, final_s) = build_ch_dissociation_endpoints(&frozen);
                        (cid.clone(), init_s, final_s)
                    })
                    .collect();
                let pair_refs: Vec<(&str, &Structure, &Structure)> = owned_pairs
                    .iter()
                    .map(|(c, i, f)| (c.as_str(), i, f))
                    .collect();
                for (cid, nr) in run_dft_neb_stage(&neb_exe.display().to_string(), &dft_root, &pair_refs) {
                    neb_records.push(serde_json::json!({
                        "cid": cid,
                        "converged": nr.converged,
                        "job_done": nr.job_done,
                        "forward_barrier_ev": nr.forward_barrier_ev,
                        "reverse_barrier_ev": nr.reverse_barrier_ev,
                    }));
                }
            }
        }
        (st, en, ads_records, neb_records)
    } else {
        (
            crate::data_models::stages::DFTState {
                n_validated: 0,
                n_converged: 0,
                n_failed: 0,
            },
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    };
    let dft_ads_has_pair = dft_adsorption
        .iter()
        .any(|r| r.get("dft_de_c_ev").is_some_and(|v| !v.is_null()) && r.get("dft_de_h_ev").is_some_and(|v| !v.is_null()));
    let dft_calibrated_ok = !fast_ci_cell && !dft_energies.is_empty() && (!run_dft_ads || dft_ads_has_pair);
    let mut phase3_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&dft_state)?)?;
    if !dft_adsorption.is_empty() {
        phase3_map.insert("dft_adsorption".to_owned(), serde_json::json!(dft_adsorption));
    }
    if !dft_neb_records.is_empty() {
        phase3_map.insert("dft_neb".to_owned(), serde_json::json!(dft_neb_records));
    }
    phase3_map.insert("dft_calibrated".to_owned(), serde_json::json!(dft_calibrated_ok));
    if let Some((ref cid, e_ev)) = dft_energies.first() {
        phase3_map.insert("dft_champion_id".to_owned(), serde_json::json!(cid));
        phase3_map.insert("dft_champion_energy_ev".to_owned(), serde_json::json!(e_ev));
    }
    phase3_map.insert("elapsed_s".to_owned(), serde_json::json!(t3.elapsed().as_secs_f64()));

    // Phase 4: VQE (invokes CUDA-Q + cuQuantum when compiled with `--features cudaq-ffi`)
    let t4 = Instant::now();
    let mut vqe_ran = Vec::new();
    for (idx, w) in winners.iter().take(3).enumerate() {
        let cid = format!("{}_{}", w.material_class, w.global_index);
        let th = winner_thermos.get(idx).and_then(|t| t.as_ref());
        let vqe_de_h = th.map(|t| t.de_h_ev).unwrap_or(-0.25).clamp(-2.5, 2.5);
        let vqe_de_c = th.map(|t| t.de_c_ev).unwrap_or(0.50).clamp(-3.0, 5.0);
        let pauli_json = crate::validation::candidate_hamiltonian::render_candidate_pauli_terms_json(
            &cid,
            w.objectives.first().copied().unwrap_or(0.85),
            vqe_de_h,
            vqe_de_c,
            4,
        );
        if run_cudaq_cuquantum_vqe(&pauli_json, 4, 2, 100, true).is_ok() {
            vqe_ran.push(cid);
        }
    }
    let vqe_state = run_vqe_stage(&vqe_ran);
    let mut phase4_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&vqe_state)?)?;
    phase4_map.insert(
        "hamiltonian_kind".to_owned(),
        serde_json::json!("synthetic_proxy_4qubit"),
    );
    phase4_map.insert("elapsed_s".to_owned(), serde_json::json!(t4.elapsed().as_secs_f64()));

    // Phase 5: Dedicated PEMFC ORR Cathode Discovery (Pourbaix acid-stability gating +
    // live ONNX MLIP 4e- CHE O*/OH*/OOH* when available, falling back to d-band volcano)
    let t5 = Instant::now();
    let mut best_fc_cathode = "Pt_C_baseline".to_owned();
    let mut best_fc_comp = "Pt".to_owned();
    let mut best_fc_class: &'static str = "SolidCatalyst";
    let mut best_fc_eta = 0.2583_f64;
    let mut best_fc_membrane = "Nafion_211".to_owned();
    let mut best_fc_pourbaix_tier = "noble_acid_stable".to_owned();
    let mut best_fc_che: Option<OrrCheThermochemistry> = None;
    let mut orr_method = "d_band_heuristic_pourbaix";
    let mut best_pemfc_res: Option<crate::fuel_cell::pemfc::PEMFCResult> = None;
    let mut n_cathodes_screened = 0usize;
    let mut n_pemfc_sims = 0usize;

    // Pre-select acid-stable candidates across all PEMFC-admissible classes via Pourbaix + d-band,
    // plus the canonical Pt(111) benchmark slab so live MLIP CHE always has a calibrated anchor.
    let mut orr_candidates: Vec<(Option<u64>, String, &'static str, String, f64, String)> =
        vec![(
            None,
            "Pt_fcc111_benchmark".to_owned(),
            "SolidCatalyst",
            "Pt".to_owned(),
            0.35,
            "noble_acid_stable".to_owned(),
        )];
    let mut cls_offset = 0_u64;
    let orr_scan_per_class = samples_per_class.clamp(16, 256);
    for &cls in ALL_MATERIAL_CLASSES {
        let size = class_size(cls).unwrap_or(0);
        let limit = size.min(orr_scan_per_class);
        let mut best_for_cls: Option<(Option<u64>, String, &'static str, String, f64, String)> = None;
        for step in 0..limit {
            let local = if limit == size || limit == 0 {
                step
            } else {
                ((step as u128 * size as u128) / (limit as u128)) as u64
            };
            let gidx = cls_offset + local;
            if let Ok(g) = candidate_at(gidx) {
                if pemfc_cathode_scope(&g).status != ScopeStatus::Candidate {
                    continue;
                }
                let elems = extract_genome_elements(&g);
                let elem_refs: Vec<&str> = elems.iter().map(String::as_str).collect();
                let pb = evaluate_orr_pourbaix_stability(cls, &elem_refs);
                if !pb.acid_stable {
                    continue;
                }
                let mut d_sum = 0.0_f64;
                let mut d_cnt = 0usize;
                for sym in &elems {
                    if let Some((d_band, _, _)) = element_descriptors(sym) {
                        d_sum += d_band;
                        d_cnt += 1;
                    }
                }
                let d_avg = if d_cnt > 0 { d_sum / (d_cnt as f64) } else { -2.0 };
                // Optimal ORR d-band center near Pt (-2.25 eV) -> lowest pre-MLIP heuristic overpotential
                let eta_orr = (0.20 + 0.14 * (d_avg + 2.25).abs()).clamp(0.20, 0.55);
                let comp = if elems.is_empty() { "C-N".to_owned() } else { elems.join("-") };
                if best_for_cls.as_ref().is_none_or(|b| eta_orr < b.4) {
                    best_for_cls = Some((
                        Some(gidx),
                        format!("{cls}_{gidx}"),
                        cls,
                        comp,
                        eta_orr,
                        pb.stability_tier,
                    ));
                }
            }
        }
        if let Some(c) = best_for_cls {
            orr_candidates.push(c);
        }
        cls_offset += size;
    }

    // Upgrade shortlisted ORR candidates with live ONNX MLIP 4e- CHE (O*, OH*, OOH*) when available
    let mut orr_che_results: Vec<Option<OrrCheThermochemistry>> = vec![None; orr_candidates.len()];
    if let Some(p) = onnx_path {
        if model_supports_batching(p) && !orr_candidates.is_empty() {
            let orr_raw_slabs: Vec<Structure> = orr_candidates
                .iter()
                .map(|(gidx_opt, _, cls, _, eta, _)| {
                    if let Some(gidx) = gidx_opt {
                        let dummy = ScoredCandidate {
                            global_index: *gidx,
                            material_class: (*cls).to_owned(),
                            ood_confidence: 1.0,
                            objectives: [*eta, 0.0, 0.0, 0.0],
                            pareto_rank: 0,
                        };
                        build_candidate_structure(&dummy)
                    } else {
                        build_fcc111_slab("Pt", 2, 2, 3, 12.0).expect("Pt(111) benchmark slab")
                    }
                })
                .collect();
            let orr_cfgs = vec![
                RelaxationConfig {
                    max_steps: 8,
                    fmax_ev_a: 0.10,
                    ..RelaxationConfig::default()
                };
                orr_raw_slabs.len()
            ];
            let orr_refs: Vec<&Structure> = orr_raw_slabs.iter().collect();
            let relaxed = relax_structures_onnx_batch(p, &orr_refs, "eSen-MD-Direct", &orr_cfgs);
            let mut che_indices = Vec::new();
            let mut che_owned: Vec<(Structure, f64)> = Vec::new();
            for (idx, res) in relaxed.into_iter().enumerate() {
                if let Ok(rel) = res {
                    che_indices.push(idx);
                    che_owned.push((rel.structure, rel.final_energy_ev));
                }
            }
            if !che_owned.is_empty() {
                let che_refs: Vec<(&Structure, f64)> =
                    che_owned.iter().map(|(s, e)| (s, *e)).collect();
                if let Ok(che_list) = evaluate_orr_che_onnx_batch(p, &che_refs, "eSen-MD-Direct") {
                    orr_method = "mlip_che_pourbaix";
                    for (idx, che) in che_indices.into_iter().zip(che_list.into_iter()) {
                        if che.overpotential_v.is_finite() {
                            orr_candidates[idx].4 = che.overpotential_v;
                            orr_che_results[idx] = Some(che);
                        }
                    }
                }
            }
        }
    }

    for (idx, (_gidx_opt, cid, cls, comp, eta, pb_tier)) in orr_candidates.into_iter().enumerate() {
        if let Ok(mem_runs) = screen_cathode_across_membranes(&cid, eta, cls) {
            n_cathodes_screened += 1;
            n_pemfc_sims += mem_runs.len();
            for res in mem_runs {
                let is_better = best_pemfc_res.as_ref().is_none_or(|cur| {
                    res.peak_power_w_cm2 > cur.peak_power_w_cm2 + 1e-9
                        || ((res.peak_power_w_cm2 - cur.peak_power_w_cm2).abs() <= 1e-9
                            && eta < best_fc_eta)
                });
                if is_better {
                    best_fc_cathode = cid.clone();
                    best_fc_comp = comp.clone();
                    best_fc_class = cls;
                    best_fc_eta = eta;
                    best_fc_membrane = res.membrane.clone();
                    best_fc_pourbaix_tier = pb_tier.clone();
                    best_fc_che = orr_che_results[idx].clone();
                    best_pemfc_res = Some(res);
                }
            }
        }
    }
    let (fc_cathode, fc_class, fc_eta) = (best_fc_cathode, best_fc_class, best_fc_eta);
    let (mut fc_state, stack_res) = if let Some(ref best_cell) = best_pemfc_res {
        crate::stages::fuel_cell::summarize_fuel_cell_stage(best_cell, fc_eta)
    } else {
        run_fuel_cell_stage_for_class(&fc_cathode, fc_class, fc_eta)?
    };
    if n_cathodes_screened > 0 {
        fc_state.n_cathodes_screened = n_cathodes_screened;
        fc_state.n_pemfc_simulations = Some(n_pemfc_sims);
        fc_state.n_valid = n_cathodes_screened;
    }
    write_atomic_json(
        &results_root.join("fuel_cell").join("stack_400cell.json"),
        &stack_res,
    )?;
    let mut phase5_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_value(serde_json::to_value(&fc_state)?)?;
    phase5_map.insert("pemfc_orr_discovery".to_owned(), serde_json::json!(true));
    phase5_map.insert("orr_screening_method".to_owned(), serde_json::json!(orr_method));
    phase5_map.insert("best_cathode".to_owned(), serde_json::json!(fc_cathode));
    phase5_map.insert("best_cathode_composition".to_owned(), serde_json::json!(best_fc_comp));
    phase5_map.insert("best_membrane".to_owned(), serde_json::json!(best_fc_membrane));
    phase5_map.insert(
        "best_cathode_pourbaix_tier".to_owned(),
        serde_json::json!(best_fc_pourbaix_tier),
    );
    if let Some(ref che) = best_fc_che {
        phase5_map.insert("best_cathode_dg_oh_ev".to_owned(), serde_json::json!(che.dg_oh_ev));
        phase5_map.insert("best_cathode_dg_o_ev".to_owned(), serde_json::json!(che.dg_o_ev));
        phase5_map.insert("best_cathode_dg_ooh_ev".to_owned(), serde_json::json!(che.dg_ooh_ev));
        phase5_map.insert(
            "best_cathode_u_l_v".to_owned(),
            serde_json::json!(che.limiting_potential_v),
        );
    }
    phase5_map.insert("elapsed_s".to_owned(), serde_json::json!(t5.elapsed().as_secs_f64()));

    // Coupled Multipathway Scorecard (with post-DFT TEA calibration when `pw.x` converged)
    let has_dft_cal = dft_calibrated_ok;
    let host_melting_for = |mat_class: &str, elems: &[String]| -> Option<f64> {
        let host = if mat_class == "SAA" {
            elems.get(1).or_else(|| elems.first())
        } else {
            elems.first()
        };
        host.and_then(|s| melting_point_k(s))
    };
    let champ_lifetime_h = winners.first().map(|w| {
        let coking_idx = winner_thermos
            .first()
            .and_then(|t| t.as_ref())
            .map(|t| t.coking_index_ev)
            .unwrap_or(-w.objectives[1]);
        let elems = candidate_at(w.global_index)
            .map(|g| extract_genome_elements(&g))
            .unwrap_or_default();
        let hm = host_melting_for(&w.material_class, &elems);
        estimate_catalyst_lifetime_hours(&w.material_class, coking_idx, 1073.15, hm)
    });
    let champ_rep_ref = winners
        .first()
        .and_then(|w| {
            candidate_at(w.global_index).ok().map(|g| {
                let elems = extract_genome_elements(&g);
                let refs: Vec<&str> = elems.iter().map(String::as_str).collect();
                estimate_catalyst_replacement_ref_usd_kg_h2(&w.material_class, &refs)
            })
        })
        .unwrap_or(0.15);
    let best_of = |rows: &[crate::reactors::models::ReactorDispatchResult], rt: &str| {
        let best = rows
            .iter()
            .filter(|r| r.ch4_conversion.is_finite())
            .max_by(|a, b| a.ch4_conversion.total_cmp(&b.ch4_conversion))?;
        let dft_tea = if has_dft_cal {
            estimate_scenario_range(
                best.ch4_conversion.clamp(0.01, 0.99),
                TEAOptions {
                    temperature_k: Some(best.temperature_k),
                    solid_c_selectivity: best.solid_c_selectivity,
                    h2_selectivity: best.h2_selectivity,
                    specific_energy_kwh_kg_h2: best.specific_energy_kwh_kg_h2,
                    compression_delta_p_bar: best.ergun_delta_p_bar.unwrap_or(0.0),
                    catalyst_lifetime_h: champ_lifetime_h,
                    catalyst_replacement_usd_kg_h2_ref: champ_rep_ref,
                    reactor_type: Some(rt),
                    ..Default::default()
                },
            )
            .ok()
        } else {
            None
        };
        Some(CoupledReactorInput {
            feedstock: Some("CH4".to_owned()),
            reactor_type: Some(rt.to_owned()),
            champion_catalyst: Some(format!("{rt}:{champ_name}")),
            catalyst_name: Some(fc_cathode.clone()),
            dft_calibrated_single_pass_ch4_conversion: has_dft_cal.then_some(best.ch4_conversion),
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
            dft_calibrated_energy_input_kwh_kg_h2_base: dft_tea
                .as_ref()
                .and_then(|t| t.estimates.get("base").map(|e| e.energy_input_kwh_kg_h2)),
            ergun_delta_p_bar: best.ergun_delta_p_bar,
            dft_calibrated_tea_base_h2_usd_kg: dft_tea
                .as_ref()
                .and_then(|t| t.estimates.get("base").map(|e| e.h2_cost_usd_kg)),
            dft_calibrated_tea_optimistic_h2_usd_kg: dft_tea
                .as_ref()
                .and_then(|t| t.estimates.get("optimistic").map(|e| e.h2_cost_usd_kg)),
        })
    };
    let pathway_inputs: Vec<CoupledReactorInput> = [
        best_of(&pfr_res, "PFR"),
        best_of(&pbr_res, "PBR"),
        best_of(&fl_res, "Fluidized"),
        best_of(&mm_res, "MMBCR"),
    ]
    .into_iter()
    .flatten()
    .collect();
    let scorecard = build_multipathway_scorecard_with_options(
        &pathway_inputs,
        CouplingOptions {
            cathode_catalyst: &fc_cathode,
            orr_overpotential_v: fc_eta,
            orr_tafel_slope_mv_dec: tafel_slope_by_class(fc_class),
            n_cells: 400,
            ..Default::default()
        },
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
        temperature_k: Some(1073.15),
        pressure_pa: 101_325.0,
    })?;
    let report_path = results_root.join("reports").join("campaign_report.md");
    if let Some(parent) = report_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut md_report = render_markdown_report(&sample_summary);
    md_report.push_str(&format!(
        "\n## Dedicated PEMFC ORR Cathode Champion\n- **Cathode:** `{fc_cathode}` (`{best_fc_comp}`, `{fc_class}`)\n- **Membrane:** `{best_fc_membrane}`\n- **ORR Overpotential:** `{fc_eta:.3} V`\n- **Screened:** `{n_cathodes_screened}` cathodes across `{n_pemfc_sims}` membrane simulations\n"
    ));
    md_report.push_str("\n## Cross-Class Turquoise Hydrogen Catalyst Leaderboard\n\n");
    md_report.push_str(
        "| Rank | Class | Index | Composition | E_act (eV) | ΔE_C (eV) | ΔE_H (eV) | Coking Index (eV) | Lifetime (h) | Gross LCOH ($/kg) | Net LCOH ($/kg) | Lab Confidence |\n\
         | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    let mut leaderboard_rows = Vec::with_capacity(winners.len());
    // Evaluate equilibrium conversion at the exact same 1073.15 K as lifetime and TEA.
    let eq_conv_ref = equilibrium_ch4_conversion_tp(1073.15, 101_325.0, 0.95)
        .unwrap_or(sample_summary.equilibrium_conversion);
    let dft_res_map: std::collections::HashMap<String, (Option<f64>, Option<f64>)> = dft_adsorption
        .iter()
        .filter_map(|r| {
            let cid = r.get("cid")?.as_str()?.to_owned();
            let rc = r.get("dft_residual_c_ev").and_then(|v| v.as_f64());
            let rh = r.get("dft_residual_h_ev").and_then(|v| v.as_f64());
            Some((cid, (rc, rh)))
        })
        .collect();
    let mut dft_residual_pass_count = 0usize;
    let mut rank1_dft_passed = false;
    for (rank, w) in winners.iter().enumerate() {
        let elems = candidate_at(w.global_index)
            .map(|g| extract_genome_elements(&g))
            .unwrap_or_default();
        let elem_refs_row: Vec<&str> = elems.iter().map(String::as_str).collect();
        let comp = if elems.is_empty() {
            "C-N".to_owned()
        } else {
            elems.join("-")
        };
        let thermo = winner_thermos.get(rank).and_then(|t| t.as_ref());
        let de_c = thermo.map(|t| t.de_c_ev);
        let de_h = thermo.map(|t| t.de_h_ev);
        let dg_c = thermo.map(|t| t.dg_c_ev);
        let dg_h = thermo.map(|t| t.dg_h_ev);
        let e_act_eff = thermo
            .map(|t| sabatier_effective_barrier_ev(w.objectives[0], t.dg_h_ev, t.dg_c_ev))
            .unwrap_or(w.objectives[0]);
        let coking = thermo.map(|t| t.coking_index_ev).unwrap_or(-w.objectives[1]);
        let host_melt = host_melting_for(&w.material_class, &elems);
        let life_h = estimate_catalyst_lifetime_hours(&w.material_class, coking, 1073.15, host_melt);
        let rep_ref = estimate_catalyst_replacement_ref_usd_kg_h2(&w.material_class, &elem_refs_row);
        let reactor_for_class = if w.material_class == "MoltenMetal" {
            "MMBCR"
        } else {
            "PFR"
        };
        // Arrhenius first-order conversion at 1073.15 K using the desorption-aware Sabatier
        // effective barrier (matching analytical reactor prefactor A*tau = 1e4), strictly bounded
        // by [0, eq_conv_ref] (2nd Law of Thermodynamics).
        let k_rel = crate::utils::arrhenius_rate(1.0e4, e_act_eff, 1073.15);
        let conv_est = (eq_conv_ref * (1.0 - (-k_rel).exp())).clamp(0.0, eq_conv_ref);
        let tea_row = if conv_est >= 0.005 {
            estimate_scenario_range(
                conv_est,
                TEAOptions {
                    temperature_k: Some(1073.15),
                    catalyst_lifetime_h: Some(life_h),
                    catalyst_replacement_usd_kg_h2_ref: rep_ref,
                    reactor_type: Some(reactor_for_class),
                    ..Default::default()
                },
            )
            .ok()
        } else {
            None
        };
        let gross_lcoh = tea_row
            .as_ref()
            .and_then(|r| r.estimates.get("base").map(|e| e.gross_h2_cost_usd_kg));
        let base_lcoh = tea_row
            .as_ref()
            .and_then(|r| r.estimates.get("base").map(|e| e.h2_cost_usd_kg));
        let cid_row = format!("{}_{}", w.material_class, w.global_index);
        let dft_converged_for_row =
            !fast_ci_cell && dft_energies.iter().any(|(id, _)| id == &cid_row);
        let mlip_factor = if thermo.is_some() { 1.0 } else { 0.35 };
        let overbound_factor = if de_h.is_some_and(|h| h < -0.50) { 0.70 } else { 1.0 };
        let dft_factor = if dft_converged_for_row {
            if let Some(&(rc, rh)) = dft_res_map.get(&cid_row) {
                let err_h = rh.map(f64::abs);
                let err_c = rc.map(f64::abs);
                match (err_c, err_h) {
                    (Some(ec), Some(eh)) if ec <= 0.50 && eh <= 0.35 => {
                        dft_residual_pass_count += 1;
                        if rank == 0 {
                            rank1_dft_passed = true;
                        }
                        1.0
                    }
                    (Some(ec), Some(eh)) => {
                        let excess = (ec - 0.50).max(0.0).max((eh - 0.35).max(0.0));
                        (1.0 / (1.0 + excess / 0.50)).clamp(0.15, 0.85)
                    }
                    _ => 0.55,
                }
            } else if run_dft_ads {
                0.50
            } else {
                0.70
            }
        } else {
            0.55
        };
        let mut lab_conf = (w.ood_confidence * mlip_factor * overbound_factor * dft_factor).clamp(0.0, 1.0);
        if !dft_converged_for_row {
            lab_conf = lab_conf.min(0.50);
        }
        let fmt_opt = |v: Option<f64>| v.map_or_else(|| "—".to_owned(), |x| format!("{x:.3}"));
        let fmt_usd = |v: Option<f64>| v.map_or_else(|| "—".to_owned(), |x| format!("${x:.3}"));
        md_report.push_str(&format!(
            "| {} | {} | {} | {} | {:.3} | {} | {} | {:.3} | {:.0} | {} | {} | {:.2} |\n",
            rank + 1,
            w.material_class,
            w.global_index,
            comp,
            w.objectives[0],
            fmt_opt(de_c),
            fmt_opt(de_h),
            coking,
            life_h,
            fmt_usd(gross_lcoh),
            fmt_usd(base_lcoh),
            lab_conf
        ));
        let de_o = thermo.and_then(|t| t.de_o_ev);
        let ox_tier = de_o.map(|v| {
            if v > -0.75 {
                "tolerant"
            } else if v > -1.30 {
                "dry_feed"
            } else {
                "uhp_only"
            }
        });
        let fidelity = classify_structure_fidelity(&w.material_class, &elem_refs_row);
        let synth = evaluate_candidate_synthesizability(&w.material_class, &elem_refs_row);
        leaderboard_rows.push(serde_json::json!({
            "rank": rank + 1,
            "material_class": w.material_class,
            "global_index": w.global_index,
            "composition": comp,
            "e_act_ev": w.objectives[0],
            "e_act_eff_ev": e_act_eff,
            "de_c_ev": de_c,
            "de_h_ev": de_h,
            "de_o_ev": de_o,
            "oxidation_tier": ox_tier,
            "dg_c_ev": dg_c,
            "dg_h_ev": dg_h,
            "coking_index_ev": coking,
            "conv_est_1073k": conv_est,
            "lifetime_h": life_h,
            "replacement_ref_usd_kg_h2": rep_ref,
            "reactor_type": reactor_for_class,
            "gross_lcoh_usd_kg": gross_lcoh,
            "base_lcoh_usd_kg": base_lcoh,
            "lab_confidence": lab_conf,
            "structure_fidelity": fidelity,
            "all_metal": fidelity == "all_metal",
            "synthesizability": synth,
        }));
    }
    let leaderboard_path = results_root.join("evidence").join("cross_class_leaderboard.json");
    write_atomic_json(&leaderboard_path, &leaderboard_rows)?;
    let all_metal_rows: Vec<&serde_json::Value> = leaderboard_rows
        .iter()
        .filter(|r| r.get("structure_fidelity").and_then(|v| v.as_str()) == Some("all_metal"))
        .collect();
    let _ = write_atomic_json(
        &results_root.join("evidence").join("all_metal_leaderboard.json"),
        &all_metal_rows,
    );

    // Build an explicit Unconventional / Novelty Frontier excluding classic Ni/Fe/Co/PGM-only metals
    // so non-traditional chemistries (MAXPhase, SAC, DAC, MoltenMetal, Spinel, MetalFreeCarbon,
    // early/refractory/main-group alloys) are surfaced transparently ranked by raw MLIP E_act.
    const CONVENTIONAL_METALS: &[&str] = &["Ni", "Fe", "Co", "Pt", "Pd", "Rh", "Ir", "Ru"];
    let mut novelty_rows: Vec<&serde_json::Value> = leaderboard_rows
        .iter()
        .filter(|r| {
            let cls = r.get("material_class").and_then(|v| v.as_str()).unwrap_or("");
            let comp = r.get("composition").and_then(|v| v.as_str()).unwrap_or("");
            let non_trad_class = !matches!(cls, "SolidCatalyst" | "HEA" | "SAA");
            let has_no_conv = !comp.split('-').any(|e| CONVENTIONAL_METALS.contains(&e));
            non_trad_class || has_no_conv
        })
        .collect();
    novelty_rows.sort_by(|a, b| {
        let ea = a
            .get("e_act_eff_ev")
            .or_else(|| a.get("e_act_ev"))
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::INFINITY);
        let eb = b
            .get("e_act_eff_ev")
            .or_else(|| b.get("e_act_ev"))
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::INFINITY);
        ea.total_cmp(&eb)
    });
    let novelty_path = results_root.join("evidence").join("novelty_frontier.json");
    write_atomic_json(&novelty_path, &novelty_rows)?;
    md_report.push_str("\n## Unconventional / Novelty Discovery Frontier (Non-Traditional Classes or Non-Ni/Fe/Co/PGM)\n\n");
    md_report.push_str(
        "| Rank | Class | Index | Composition | E_act (eV) | ΔE_C (eV) | ΔE_H (eV) | Coking Index (eV) | Net LCOH ($/kg) | Fidelity | OOD Conf |\n\
         | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |\n",
    );
    for r in novelty_rows.iter().take(25) {
        let rank_n = r["rank"].as_u64().unwrap_or(0);
        let cls = r["material_class"].as_str().unwrap_or("");
        let gidx = r["global_index"].as_u64().unwrap_or(0);
        let comp = r["composition"].as_str().unwrap_or("");
        let ea = r["e_act_ev"].as_f64().unwrap_or(0.0);
        let dc = r["de_c_ev"].as_f64().map_or_else(|| "—".to_owned(), |x| format!("{x:.3}"));
        let dh = r["de_h_ev"].as_f64().map_or_else(|| "—".to_owned(), |x| format!("{x:.3}"));
        let ck = r["coking_index_ev"].as_f64().unwrap_or(0.0);
        let lcoh = r["base_lcoh_usd_kg"].as_f64().map_or_else(|| "—".to_owned(), |x| format!("${x:.3}"));
        let fid = match r["structure_fidelity"].as_str().unwrap_or("") {
            "all_metal" => "all-metal",
            "interstitial_rocksalt" => "rocksalt-B1",
            "substitutional_nonmetal_caveat" => "sub-nonmetal*",
            _ => "native",
        };
        let ood = winners
            .get((rank_n as usize).saturating_sub(1))
            .map(|w| w.ood_confidence)
            .unwrap_or(0.0);
        md_report.push_str(&format!(
            "| {rank_n} | {cls} | {gidx} | {comp} | {ea:.3} | {dc} | {dh} | {ck:.3} | {lcoh} | {fid} | {ood:.2} |\n"
        ));
    }
    std::fs::write(&report_path, md_report)?;
    let eq_1073_1atm_y95 = equilibrium_ch4_conversion_tp(1073.15, 101_325.0, 0.95).ok();
    let eq_1073_1bar_pure = equilibrium_ch4_conversion_tp(1073.15, 100_000.0, 1.0).ok();
    let eq_1100_1atm_y95 = equilibrium_ch4_conversion_tp(1100.0, 101_325.0, 0.95).ok();
    let champ_e_act = winners.first().map(|w| w.objectives[0]);
    let ni_exp = crate::validation::ni111_methane_reference::NI111_CH4_EXPERIMENTAL_BARRIER_EV;
    // Standard thermal reactor grid includes 1100.0 K (closest grid point to 1073.15 K).
    let pfr_1100 = pfr_res
        .iter()
        .filter(|r| (r.temperature_k - 1100.0).abs() < 1.0 && r.ch4_conversion.is_finite())
        .map(|r| r.ch4_conversion)
        .fold(None::<f64>, |acc, x| Some(acc.map_or(x, |a| a.max(x))));
    let pfr_max_row = pfr_res
        .iter()
        .filter(|r| r.ch4_conversion.is_finite())
        .max_by(|a, b| a.ch4_conversion.total_cmp(&b.ch4_conversion));
    let residuals_path = results_root.join("evidence").join("experimental_residuals.json");
    let residuals_doc = serde_json::json!({
        "ni111_experimental_barrier_ev": ni_exp,
        "ni111_pbe_d3_barrier_ev": crate::validation::ni111_methane_reference::NI111_CH4_PBE_D3_BARRIER_EV,
        "champion_e_act_ev": champ_e_act,
        "barrier_vs_ni111_exp_delta_ev": champ_e_act.map(|e| e - ni_exp),
        "equilibrium_ch4_1073k_1bar_pure": eq_1073_1bar_pure,
        "equilibrium_ch4_1073k_1atm_y95": eq_1073_1atm_y95,
        "equilibrium_ch4_1100k_1atm_y95": eq_1100_1atm_y95,
        "champion_pfr_conversion_1100k": pfr_1100,
        "max_grid_pfr_conversion": pfr_max_row.map(|r| r.ch4_conversion),
        "max_grid_pfr_temperature_k": pfr_max_row.map(|r| r.temperature_k),
        "dft_residual_pass_count": dft_residual_pass_count,
        "rank1_dft_passed": rank1_dft_passed,
        "phase0_controls": phase0_controls,
    });
    write_atomic_json(&residuals_path, &residuals_doc)?;
    let phase6_map = BTreeMap::from([
        ("report_path".to_owned(), serde_json::json!(report_path.display().to_string())),
        ("experimental_residuals_path".to_owned(), serde_json::json!(residuals_path.display().to_string())),
        ("elapsed_s".to_owned(), serde_json::json!(t6.elapsed().as_secs_f64())),
    ]);

    let mut evidence_errors: Vec<String> = Vec::new();
    let mut h2_failures: Vec<String> = Vec::new();
    let mut h2_warnings: Vec<String> = Vec::new();
    let champ_viable = champ_e_act.is_some_and(|e| e.is_finite() && e <= 1.80)
        && winner_thermos.first().is_some_and(|t| t.is_some());
    if !dft_calibrated_ok {
        h2_warnings.push("DFT calibration incomplete or fast-CI mode active".to_owned());
    }
    if !champ_viable {
        h2_failures.push("Champion lacks MLIP thermochemistry or exceeds 1.80 eV barrier".to_owned());
    }
    if let Some(ref ctrl) = phase0_controls {
        if !ctrl.passed {
            h2_failures.push(format!(
                "Phase 0 literature controls failed (rho={:.3}, active={:.3} eV, inert={:.3} eV)",
                ctrl.spearman_rho, ctrl.active_mean_ev, ctrl.inert_mean_ev
            ));
        }
    }
    if run_dft_ads && dft_calibrated_ok && !rank1_dft_passed {
        h2_failures.push(format!(
            "Rank 1 champion did not pass MLIP-DFT residual gate (|ΔE_C|<=0.50 eV, |ΔE_H|<=0.35 eV; {dft_residual_pass_count} other top-3 candidate(s) passed)"
        ));
    }
    if let (Some(x1100), Some(xeq)) = (pfr_1100, eq_1100_1atm_y95) {
        if x1100 > xeq + 1e-3 {
            evidence_errors.push(format!(
                "2nd-Law violation: PFR conversion at 1100 K ({x1100:.4}) exceeds X_eq ({xeq:.4})"
            ));
        }
    }
    let controls_ok = phase0_controls.as_ref().is_none_or(|c| c.passed);
    let validated_champions = dft_calibrated_ok
        && champ_viable
        && controls_ok
        && (!run_dft_ads || rank1_dft_passed);
    let six_point = assess_campaign(
        SixPointCriteriaStatus {
            complete_search: disc_state.total_evaluated > 0,
            validated_champions,
            validated_reactor: !scorecard.pathways.is_empty() && cantera_live,
            validated_pemfc: fc_state.n_valid > 0 && n_pemfc_sims > 0,
            defensible_novelty: validated_champions,
        },
        evidence_errors,
    );
    let h2_app = ApplicationReadinessReport {
        ready: validated_champions && h2_failures.is_empty(),
        failures: h2_failures,
        warnings: h2_warnings,
        prior_art_records: winners.len(),
        coverage: BTreeMap::new(),
        evidence: BTreeMap::new(),
    };
    let fc_app = ApplicationReadinessReport {
        ready: fc_state.n_valid > 0 && n_pemfc_sims > 0,
        failures: Vec::new(),
        warnings: Vec::new(),
        prior_art_records: n_cathodes_screened,
        coverage: BTreeMap::new(),
        evidence: BTreeMap::new(),
    };
    let readiness = build_readiness_report(h2_app, fc_app, six_point);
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
    let t_k = cfg.temperature_k.unwrap_or_else(|| {
        if temps.is_empty() {
            1073.15
        } else if mode_spec.name.as_str().starts_with("thermo") || mode_spec.name.as_str() == "mmbcr" {
            1073.15
        } else {
            temps[temps.len() / 2]
        }
    });

    let scope = phase_stable_at_application_t(&genome, Some(t_k), APPLICATION_PYROLYSIS);

    let elem_strings = extract_genome_elements(&genome);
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
        _ => (eq_conv * 0.85).clamp(0.0, eq_conv).max(eq_conv.min(0.01)),
    };

    let host_sym = if material_class == "SAA" {
        elem_refs.get(1).or_else(|| elem_refs.first())
    } else {
        elem_refs.first()
    };
    let host_melt_k = host_sym.and_then(|sym| melting_point_k(sym));
    let lifetime_h = estimate_catalyst_lifetime_hours(&material_class, 0.0, t_k, host_melt_k);
    let rep_ref = estimate_catalyst_replacement_ref_usd_kg_h2(&material_class, &elem_refs);
    let reactor_str = if material_class == "MoltenMetal" {
        "MMBCR"
    } else {
        mode_spec.reactor_types.first().map(|r| r.as_str()).unwrap_or("PFR")
    };
    let tea_range = estimate_scenario_range(
        conv.max(1e-4),
        TEAOptions {
            temperature_k: Some(t_k),
            feedstock: Some(feed_spec.formula.as_str()),
            catalyst_lifetime_h: Some(lifetime_h),
            catalyst_replacement_usd_kg_h2_ref: rep_ref,
            reactor_type: Some(reactor_str),
            ..Default::default()
        },
    )?;

    let coupled_pemfc = Some(couple_reactor_to_pemfc_stack(
        &CoupledReactorInput {
            feedstock: Some(feed_spec.formula.as_str().to_owned()),
            reactor_type: Some(reactor_str.to_owned()),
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
    use crate::screening::esen_ort::atomic_number;
    use crate::search::design_space::ALL_MATERIAL_CLASSES;
    use crate::search::indexed_space::class_size;

    fn make_candidate(global_index: u64, material_class: &str) -> ScoredCandidate {
        ScoredCandidate {
            global_index,
            material_class: material_class.to_owned(),
            ood_confidence: 0.9,
            objectives: [1.0; 4],
            pareto_rank: 0,
        }
    }

    #[test]
    fn test_build_candidate_structure_covers_all_14_material_classes_without_ni_fallback() {
        let mut offset: u64 = 0;
        for &cls in ALL_MATERIAL_CLASSES {
            let size = class_size(cls).expect("class_size");
            for local_idx in [0_u64, size / 2] {
                let gidx = offset + local_idx;
                let candidate = make_candidate(gidx, cls);
                let genome = candidate_at(gidx).expect("candidate_at");
                let structure = build_candidate_structure(&candidate);

                assert!(
                    !structure.atoms.is_empty(),
                    "class {cls} idx {local_idx} produced empty structure"
                );
                for atom in &structure.atoms {
                    assert!(
                        atomic_number(&atom.symbol) > 0,
                        "class {cls} idx {local_idx} produced unmapped element {}",
                        atom.symbol
                    );
                }

                let mut tokens = Vec::new();
                for el in genome.iter().skip(1) {
                    collect_genome_tokens(el, &mut tokens);
                }
                let expected_metals: Vec<&str> = tokens
                    .iter()
                    .map(String::as_str)
                    .filter(|s| lattice_constant_a(s).is_some())
                    .collect();

                if cls == "MetalFreeCarbon" {
                    assert!(
                        structure.atoms.iter().all(|a| a.symbol != "Ni"),
                        "MetalFreeCarbon must never contain Ni"
                    );
                    assert!(
                        structure.atoms.iter().any(|a| a.symbol == "C"),
                        "MetalFreeCarbon must contain carbon"
                    );
                } else if !expected_metals.is_empty() {
                    let present: std::collections::HashSet<&str> =
                        structure.atoms.iter().map(|a| a.symbol.as_str()).collect();
                    for &m in expected_metals.iter().take(4) {
                        assert!(
                            present.contains(m),
                            "class {cls} idx {local_idx}: expected genome metal {m} in structure, got {present:?}"
                        );
                    }
                    if !expected_metals.contains(&"Ni") {
                        assert!(
                            !present.contains("Ni"),
                            "class {cls} idx {local_idx} silently fell back to Ni when genome metals were {expected_metals:?}"
                        );
                    }
                }
            }
            offset += size;
        }
    }

    #[test]
    fn test_element_tables_and_genome_extraction_have_no_missing_gaps() {
        use crate::screening::objectives::element_descriptors;
        use crate::screening::surface_screener::stability_metric_ev;
        use crate::search::design_space::{
            HEA_ELEMENTS, HYDRIDE_METALS, MAX_A_ELEMENTS, MAX_M_ELEMENTS, MOLTEN_HOSTS,
            MOLTEN_PROMOTERS, PEROVSKITE_A_SITE, PEROVSKITE_B_SITE, SOLID_DOPANTS,
        };
        use crate::validation::qe_workflows::atomic_mass_amu;

        for group in [
            MOLTEN_HOSTS,
            MOLTEN_PROMOTERS,
            HEA_ELEMENTS,
            HYDRIDE_METALS,
            MAX_M_ELEMENTS,
            MAX_A_ELEMENTS,
            PEROVSKITE_A_SITE,
            PEROVSKITE_B_SITE,
            SOLID_DOPANTS,
        ] {
            for &sym in group {
                if sym == "None" {
                    continue;
                }
                assert!(atomic_number(sym) > 0, "missing atomic_number for {sym}");
                assert!(
                    element_descriptors(sym).is_some(),
                    "missing element_descriptors for {sym}"
                );
                assert!(
                    (atomic_mass_amu(sym) - 50.0).abs() > 1e-6,
                    "atomic_mass_amu fell back to 50.0 for {sym}"
                );
            }
        }

        let mut hea_offset = 0_u64;
        for &cls in ALL_MATERIAL_CLASSES {
            if cls == "HEA" {
                break;
            }
            hea_offset += class_size(cls).unwrap();
        }
        let hea_genome = candidate_at(hea_offset).expect("HEA candidate");
        let hea_elems = extract_genome_elements(&hea_genome);
        assert!(
            hea_elems.len() >= 4,
            "expected >= 4 HEA metals extracted, got {hea_elems:?}"
        );

        assert_eq!(stability_metric_ev("SolidCatalyst", -0.25, -1.5), -0.25);
        assert_eq!(stability_metric_ev("MoltenMetal", -0.25, -1.5), -0.25);
    }

    #[test]
    fn test_catalyst_lifetime_and_tea_coupling() {
        let molten_life = estimate_catalyst_lifetime_hours("MoltenMetal", -0.8, 1073.15, None);
        let coking_ni_life =
            estimate_catalyst_lifetime_hours("SolidCatalyst", -0.8, 1073.15, Some(1728.0));
        assert!(
            molten_life > coking_ni_life * 5.0,
            "molten metal ({molten_life}h) should vastly outlast fast-coking solid ({coking_ni_life}h)"
        );

        let base_tea = estimate_scenario_range(
            0.70,
            TEAOptions {
                catalyst_lifetime_h: Some(molten_life),
                ..Default::default()
            },
        )
        .unwrap();
        let short_tea = estimate_scenario_range(
            0.70,
            TEAOptions {
                catalyst_lifetime_h: Some(coking_ni_life),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            short_tea.estimates["base"].h2_cost_usd_kg > base_tea.estimates["base"].h2_cost_usd_kg,
            "shorter catalyst lifetime must raise H2 cost"
        );

        let pt_ref = estimate_catalyst_replacement_ref_usd_kg_h2("SolidCatalyst", &["Pt"]);
        let fe_ref = estimate_catalyst_replacement_ref_usd_kg_h2("SolidCatalyst", &["Fe"]);
        let sn_molten_ref = estimate_catalyst_replacement_ref_usd_kg_h2("MoltenMetal", &["Sn", "Y"]);
        assert!(pt_ref > fe_ref, "Pt ({pt_ref}) must cost more than Fe ({fe_ref})");
        assert!(pt_ref <= 0.85 && sn_molten_ref >= 0.04);

        let pfr_tea = estimate_scenario_range(
            0.80,
            TEAOptions {
                reactor_type: Some("PFR"),
                ..Default::default()
            },
        )
        .unwrap();
        let mmbcr_tea = estimate_scenario_range(
            0.80,
            TEAOptions {
                reactor_type: Some("MMBCR"),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            mmbcr_tea.estimates["base"].effective_capex_usd_kg_h2
                > pfr_tea.estimates["base"].effective_capex_usd_kg_h2,
            "MMBCR CAPEX must exceed PFR CAPEX"
        );
    }

    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    #[test]
    fn test_esen_adsorption_thermochemistry_on_ni_and_pt() {
        let onnx_path = Path::new("models/esen_sm.onnx");
        if !onnx_path.is_file() {
            return;
        }
        let ni = build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap();
        let pt = build_fcc111_slab("Pt", 2, 2, 3, 12.0).unwrap();
        let t_ni = evaluate_adsorption_thermochemistry_onnx(
            onnx_path,
            &ni,
            "SolidCatalyst",
            "eSen-MD-Direct",
        )
        .expect("Ni thermochemistry");
        let t_pt = evaluate_adsorption_thermochemistry_onnx(
            onnx_path,
            &pt,
            "SolidCatalyst",
            "eSen-MD-Direct",
        )
        .expect("Pt thermochemistry");
        assert!(t_ni.de_c_ev.is_finite() && t_ni.de_h_ev.is_finite());
        assert!(t_pt.de_c_ev.is_finite() && t_pt.de_h_ev.is_finite());
        assert!(
            (t_ni.coking_index_ev - t_pt.coking_index_ev).abs() > 1e-3,
            "Ni and Pt must yield distinct MLIP coking indices"
        );
    }
}
