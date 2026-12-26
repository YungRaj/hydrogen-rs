use hydrogen::data_models::campaigns::{ApplicationReadinessReport, SixPointCriteriaStatus};
use hydrogen::economics::tea::{
    estimate_catalyst_lifetime_hours, estimate_catalyst_replacement_ref_usd_kg_h2,
    estimate_hydrogen_cost, TEAOptions,
};
use hydrogen::evidence::campaign_status::assess_campaign;
use hydrogen::evidence::readiness::build_readiness_report;
use hydrogen::fuel_cell::pemfc::{simulate_pemfc, PEMFCConfig, RATED_VOLTAGE_V};
use hydrogen::fuel_cell::stack::{model_stack, StackConfig};
use hydrogen::reactors::carbon_accounting::{
    adiabatic_temperature_drop_k, local_tp_x_eq, pyrolysis_reaction_enthalpy_kj_mol,
};
use hydrogen::reactors::equilibrium::{
    ch4_conversion_from_argon_tracer, ch4_conversion_from_mole_fractions,
    equilibrium_ch4_conversion_tp,
};
use hydrogen::reactors::pbr::{ergun_pressure_drop, pellet_effectiveness};
use hydrogen::screening::ood::{class_confidence, element_coverage, element_coverage_score};
use hydrogen::screening::structure_builders::{
    add_adsorbate_hollow, build_ch_dissociation_endpoints, build_fcc111_slab, build_gas_molecule,
    build_hea_slab, build_max_phase_slab, build_molten_metal_slab, build_mxene_slab,
    build_pristine_graphene, build_sac_graphene, build_spinel_slab, default_magmom, Structure,
};
use hydrogen::screening::surface_screener::stability_metric_ev;
use hydrogen::search::scope::{
    melting_point_k, phase_stable_at_application_t, GenomeElement, ScopeStatus,
    APPLICATION_PYROLYSIS,
};
use hydrogen::utils::{arrhenius_rate, bep_activation_energy, tst_prefactor};
use hydrogen::validation::orr_workflows::pbc_site_centroid;
use hydrogen::validation::qe_workflows::{
    parse_neb_output, parse_pw_output, render_neb_input, NebConfig,
};

#[test]
fn test_adiabatic_delta_t_and_van_t_hoff_bounds() {
    let dh_1073 = pyrolysis_reaction_enthalpy_kj_mol(1073.15);
    assert!(dh_1073 > 74.85);
    let dt = adiabatic_temperature_drop_k(1073.15, 0.80, 60.0);
    assert!(dt > 500.0);
    let x_low = local_tp_x_eq(600.0, 100_000.0, 1.0);
    let x_high = local_tp_x_eq(1500.0, 100_000.0, 1.0);
    assert!(x_low < 0.385 && x_high >= 0.99);
}

#[test]
fn test_argon_tracer_exact_for_c2_chain() {
    let x = ch4_conversion_from_argon_tracer(0.20, 0.10, 0.80, 0.20).unwrap();
    assert!((x - 0.50).abs() < 1e-12);
}

#[test]
fn test_pbr_ergun_and_pellet_effectiveness_bounds() {
    let erg = ergun_pressure_drop(2.0, 0.002, 0.38, 0.6, 0.25, 4.0e-5);
    assert!(erg.delta_p_bar > 0.0);
    let eff_fast = pellet_effectiveness(1000.0, 0.005, 1e-6, 0.01);
    let eff_slow = pellet_effectiveness(0.1, 0.005, 1e-5, 0.1);
    assert!(eff_fast.effectiveness_factor < eff_slow.effectiveness_factor);
}

#[test]
fn test_pemfc_crossover_and_rated_point_and_radiator_guard() {
    let res = simulate_pemfc(&PEMFCConfig {
        h2_crossover_current_a_cm2: 0.005,
        ..Default::default()
    })
    .unwrap();
    assert!(res.rated_current_a_cm2.is_some());
    assert!((res.rated_power_w_cm2.unwrap() - res.rated_current_a_cm2.unwrap() * RATED_VOLTAGE_V).abs() < 1e-12);

    // Radiator delta_T guard when T_cell <= T_ambient
    let stack = model_stack(&StackConfig {
        t_cell_k: 298.15,
        t_ambient_k: 300.0,
        ..Default::default()
    });
    assert!(stack.radiator_area_m2.is_finite() && stack.radiator_area_m2 > 0.0);
}

#[test]
fn test_tea_compression_penalty_and_h2_selectivity_scaling() {
    let base = estimate_hydrogen_cost(0.80, "base", TEAOptions::default()).unwrap();
    let comp = estimate_hydrogen_cost(
        0.80,
        "base",
        TEAOptions {
            compression_delta_p_bar: 3.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(comp.energy_input_kwh_kg_h2 > base.energy_input_kwh_kg_h2);
}

#[test]
fn test_slab_stability_routing_3d_magmoms_and_pbc_centroid() {
    assert_eq!(stability_metric_ev("HEA", -0.2, -1.5), -0.2);
    assert_eq!(stability_metric_ev("MOF", -0.2, -1.5), -1.5);
    assert!(default_magmom("Fe") > 0.0 && default_magmom("Pt") == 0.0);

    let slab = build_fcc111_slab("Ni", 3, 3, 3, 12.0).unwrap();
    let c = pbc_site_centroid(&slab, &[0, 1]);
    assert!(c[0].is_finite() && c[1].is_finite() && c[2].is_finite());
}

fn min_pair_distance_2d(st: &Structure) -> f64 {
    let mut best = f64::INFINITY;
    let n = st.atoms.len();
    for i in 0..n {
        for j in i..n {
            for si in -1..=1 {
                if !st.pbc[0] && si != 0 {
                    continue;
                }
                for sj in -1..=1 {
                    if !st.pbc[1] && sj != 0 {
                        continue;
                    }
                    if i == j && si == 0 && sj == 0 {
                        continue;
                    }
                    let qx = st.atoms[j].position[0]
                        + (si as f64) * st.cell[0][0]
                        + (sj as f64) * st.cell[1][0];
                    let qy = st.atoms[j].position[1]
                        + (si as f64) * st.cell[0][1]
                        + (sj as f64) * st.cell[1][1];
                    let qz = st.atoms[j].position[2]
                        + (si as f64) * st.cell[0][2]
                        + (sj as f64) * st.cell[1][2];
                    let d = ((qx - st.atoms[i].position[0]).powi(2)
                        + (qy - st.atoms[i].position[1]).powi(2)
                        + (qz - st.atoms[i].position[2]).powi(2))
                    .sqrt();
                    if d < best {
                        best = d;
                    }
                }
            }
        }
    }
    best
}

#[test]
fn test_pristine_graphene_and_divacancy_sac_geometry() {
    let gr = build_pristine_graphene(4, 4, 15.0);
    assert_eq!(gr.atoms.len(), 32);
    assert!(gr.atoms.iter().all(|a| a.symbol == "C"));
    assert!((min_pair_distance_2d(&gr) - 1.42).abs() < 1e-6);

    let sac = build_sac_graphene("Fe", 15.0);
    assert_eq!(sac.atoms.len(), 31);
    let fe = sac.atoms.iter().find(|a| a.symbol == "Fe").unwrap();
    let n_dists: Vec<f64> = sac
        .atoms
        .iter()
        .filter(|a| a.symbol == "N")
        .map(|n| {
            ((n.position[0] - fe.position[0]).powi(2) + (n.position[1] - fe.position[1]).powi(2))
                .sqrt()
        })
        .collect();
    assert_eq!(n_dists.len(), 4);
    for d in n_dists {
        assert!((d - 1.8785).abs() < 0.01, "expected Fe-N ≈ 1.88 A, got {d}");
    }
    assert!(min_pair_distance_2d(&sac) > 1.40);
}

#[test]
fn test_hcp_bcc_hea_spinel_max_molten_no_bond_collapse() {
    // HCP Co (a = 2.507 A) and BCC Fe (a = 2.866 A -> d_nn = 2.482 A) must not be divided by sqrt(2)
    let co = build_fcc111_slab("Co", 2, 2, 3, 12.0).unwrap();
    assert!((min_pair_distance_2d(&co) - 2.507).abs() < 0.01);
    let fe = build_fcc111_slab("Fe", 2, 2, 3, 12.0).unwrap();
    assert!((min_pair_distance_2d(&fe) - 2.482).abs() < 0.01);

    // HEA must average crystal-corrected d_nn and preserve vacuum_a unscaled
    let hea = build_hea_slab(&["Fe", "Co", "Ni", "Cu"], 2, 2, 3, 12.0).unwrap();
    let d_hea = min_pair_distance_2d(&hea);
    assert!(d_hea > 2.40 && d_hea < 2.60, "HEA d_nn={d_hea}");
    let max_z = hea.atoms.iter().map(|a| a.position[2]).fold(0.0_f64, f64::max);
    assert!((hea.cell[2][2] - max_z - 12.0).abs() < 1e-6);

    // Fd-3m spinel half-cell: 4 A, 8 B, 16 O, zero overlaps (< 1.8 A)
    let sp = build_spinel_slab("Co", "Al", None, 12.0);
    assert_eq!(sp.atoms.len(), 28);
    assert_eq!(sp.atoms.iter().filter(|a| a.symbol == "Co").count(), 4);
    assert_eq!(sp.atoms.iter().filter(|a| a.symbol == "Al").count(), 8);
    assert_eq!(sp.atoms.iter().filter(|a| a.symbol == "O").count(), 16);
    assert!(min_pair_distance_2d(&sp) > 1.85, "spinel min_d={}", min_pair_distance_2d(&sp));

    // MAX phase Ti2AlC: 16 atoms (8 Ti, 4 Al, 4 C), no overlapping AA stacking
    let mx = build_max_phase_slab("Ti", "Al", "C", None, 12.0);
    assert_eq!(mx.atoms.len(), 16);
    assert!(min_pair_distance_2d(&mx) > 1.95, "max min_d={}", min_pair_distance_2d(&mx));

    // Molten metal: 4% volume expansion (1.04^(1/3)), not 12.5% (1.04^3)
    let ni_solid = build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap();
    let ni_liq = build_molten_metal_slab("Ni", None, 12.0).unwrap();
    let ratio = ni_liq.cell[0][0] / ni_solid.cell[0][0];
    assert!((ratio.powi(3) - 1.04).abs() < 1e-6);

    // Hollow site & CH4 dissociation endpoints must not clash (C-H* >= 2.2 A, H*-H >= 1.5 A)
    let hol = add_adsorbate_hollow(&ni_solid, "H", 1.00);
    assert!(min_pair_distance_2d(&hol) > 1.50);
    let (init_ch4, fin_ch3_h) = build_ch_dissociation_endpoints(&ni_solid);
    let n = ni_solid.atoms.len();
    let c_pos = fin_ch3_h.atoms[n].position;
    let h_star = fin_ch3_h.atoms[n + 1].position;
    let d_ch = ((c_pos[0] - h_star[0]).powi(2)
        + (c_pos[1] - h_star[1]).powi(2)
        + (c_pos[2] - h_star[2]).powi(2))
    .sqrt();
    assert!(d_ch >= 2.20, "dissociated C-H* too close: {d_ch}");
    for k in (n + 2)..(n + 5) {
        let hk = fin_ch3_h.atoms[k].position;
        let d_hh = ((hk[0] - h_star[0]).powi(2)
            + (hk[1] - h_star[1]).powi(2)
            + (hk[2] - h_star[2]).powi(2))
        .sqrt();
        assert!(d_hh >= 1.45, "H*-H(CH3) clash: {d_hh}");
    }
    assert_eq!(init_ch4.atoms.len(), fin_ch3_h.atoms.len());
}

#[test]
fn test_scope_ood_qe_parser_readiness_and_nan_guards() {
    use std::collections::BTreeMap;

    // Scope rejects In/Sb/Ag/Y/Hf/Zr solids, accepts Ni solid, rejects NaN & frozen MoltenMetal
    let g = |v: &[&str]| v.iter().map(|s| GenomeElement::Str((*s).to_owned())).collect::<Vec<_>>();
    assert_eq!(
        phase_stable_at_application_t(&g(&["SolidCatalyst", "Ni"]), Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::Candidate
    );
    for bad in ["Sb", "Ag", "Y", "Hf", "Zr", "Sc", "In"] {
        assert_eq!(
            phase_stable_at_application_t(&g(&["SolidCatalyst", bad]), Some(1073.15), APPLICATION_PYROLYSIS).status,
            ScopeStatus::OutOfScope,
            "{bad} should be rejected as bare solid at 1073 K"
        );
    }
    assert_eq!(
        phase_stable_at_application_t(&g(&["MoltenMetal", "Au", "None"]), Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::OutOfScope
    );
    assert_eq!(
        phase_stable_at_application_t(&g(&["SolidCatalyst", "Ni"]), Some(f64::NAN), APPLICATION_PYROLYSIS).status,
        ScopeStatus::OutOfScope
    );
    assert_eq!(
        phase_stable_at_application_t(&g(&["UnknownClass", "Ni"]), Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::Unknown
    );
    assert!(melting_point_k("Ni").unwrap() > 1700.0);

    // OOD does not penalize C/N/O/H/S/P and skips lowercase "none"
    assert_eq!(element_coverage("C"), 1.0);
    assert_eq!(element_coverage("N"), 1.0);
    assert_eq!(element_coverage("H"), 1.0);
    assert!((element_coverage_score(&["Ni", "none", ""]) - 1.0).abs() < 1e-6);
    assert!(class_confidence("Unknown") < class_confidence("COF"));

    // QE parser: sticky SCF convergence reset and ionic BFGS convergence check
    let bad_scf = "     convergence has been achieved in  10 iterations\n     convergence NOT achieved after 200 iterations\n     JOB DONE.\n";
    let p_bad = parse_pw_output(bad_scf);
    assert!(!p_bad.converged);
    let ok_relax = "     convergence has been achieved in  8 iterations\n     bfgs converged in  4 scf cycles\n     Final energy =   -123.456789 Ry\n     JOB DONE.\n";
    let p_ok = parse_pw_output(ok_relax);
    assert!(p_ok.converged && p_ok.ionic_converged && p_ok.job_done);
    assert!((p_ok.total_energy_ry.unwrap() - (-123.456789)).abs() < 1e-6);

    // Readiness fails closed when failures/errors are non-empty even if ready=true was passed
    let six = assess_campaign(
        SixPointCriteriaStatus {
            complete_search: true,
            validated_champions: true,
            validated_reactor: true,
            validated_pemfc: true,
            defensible_novelty: true,
        },
        vec![],
    );
    let app_fail = ApplicationReadinessReport {
        ready: true,
        failures: vec!["DFT residual too large".to_owned()],
        warnings: vec![],
        prior_art_records: 1,
        coverage: BTreeMap::new(),
        evidence: BTreeMap::new(),
    };
    let app_ok = ApplicationReadinessReport {
        failures: vec![],
        ..app_fail.clone()
    };
    assert!(!build_readiness_report(app_fail, app_ok, six).ready);

    // TEA lifetime: melted solid = 0 h, NaN coking does not give max 1.5x bonus; SAA weighted
    assert_eq!(estimate_catalyst_lifetime_hours("SolidCatalyst", 0.5, 1073.15, Some(903.8)), 0.0);
    assert!(estimate_catalyst_lifetime_hours("SolidCatalyst", f64::NAN, 1073.15, Some(1728.0)) < 1000.0);
    assert!(
        estimate_catalyst_replacement_ref_usd_kg_h2("SAA", &["Pt", "Cu"])
            < estimate_catalyst_replacement_ref_usd_kg_h2("SolidCatalyst", &["Pt", "Cu"])
    );

    // Equilibrium & kinetics NaN / overflow / thermodynamic lower-bound guards
    assert_eq!(equilibrium_ch4_conversion_tp(1073.15, 1e-308, 1.0).unwrap(), 1.0);
    assert_eq!(ch4_conversion_from_mole_fractions(f64::NAN, 0.5), 0.0);
    assert!(ch4_conversion_from_argon_tracer(f64::NAN, 0.1, 0.8, 0.2).is_err());
    assert!(bep_activation_energy(2.0, 0.87, 0.75, Some("MoltenMetal"), true) >= 2.0);
    assert_eq!(tst_prefactor(-10.0, 0.0), 0.0);
    assert_eq!(arrhenius_rate(1e4, f64::NAN, 1000.0), 0.0);

    // MAXPhase rejects volatile/toxic S, P, Cd, As A-elements; keeps Ti2AlC
    assert_eq!(
        phase_stable_at_application_t(&g(&["MAXPhase", "Mo", "S", "C"]), Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::OutOfScope
    );
    assert_eq!(
        phase_stable_at_application_t(&g(&["MAXPhase", "Mo", "P", "C"]), Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::OutOfScope
    );
    assert_eq!(
        phase_stable_at_application_t(&g(&["MAXPhase", "Ti", "Al", "C"]), Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::Candidate
    );
    // Spinel rejects graphene_oxide support; DAC rejects Se coordination
    assert_eq!(
        phase_stable_at_application_t(&g(&["Spinel", "Co", "Al", "None", "graphene_oxide"]), Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::OutOfScope
    );
    assert_eq!(
        phase_stable_at_application_t(&g(&["DAC", "Fe", "Co", "N3Se", "Graphene"]), Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::OutOfScope
    );

    // MXene builder: Ti2CO2 = 20 atoms (8 Ti, 4 C, 8 O), zero overlaps; gas molecules have real atom counts
    let mxene = build_mxene_slab("Ti", "C", Some("O"), None, 12.0);
    assert_eq!(mxene.atoms.len(), 20);
    assert!(min_pair_distance_2d(&mxene) > 1.90, "mxene min_d={}", min_pair_distance_2d(&mxene));
    assert_eq!(build_gas_molecule("H2O", 12.0).atoms.len(), 3);
    assert_eq!(build_gas_molecule("CO2", 12.0).atoms.len(), 3);
    assert_eq!(build_gas_molecule("CH3", 12.0).atoms.len(), 4);
    assert_eq!(build_gas_molecule("O2", 12.0).atoms.len(), 2);
    assert!(build_fcc111_slab("Ni", 2, 2, 3, 0.0).is_err());

    // neb.x input must NOT contain ATOMIC_POSITIONS outside BEGIN_POSITIONS; parse_neb_output resets on NOT achieved
    let s0 = build_fcc111_slab("Ni", 1, 1, 2, 10.0).unwrap();
    let neb_in = render_neb_input(&[s0.clone(), s0], &NebConfig::default());
    let before_pos = neb_in.split("BEGIN_POSITIONS").next().unwrap();
    assert!(!before_pos.contains("ATOMIC_POSITIONS"));
    assert!(!parse_neb_output("convergence achieved\nconvergence NOT achieved\nJOB DONE.\n").converged);

    // local_tp_x_eq below 773 K respects Le Chatelier pressure shift and rejects NaN
    assert!(local_tp_x_eq(650.0, 100_000.0, 0.95) > local_tp_x_eq(650.0, 1_000_000.0, 0.95));
    assert_eq!(local_tp_x_eq(f64::NAN, 100_000.0, 0.95), 0.0);

    // TEA NaN options do not propagate NaN
    let tea_nan = estimate_hydrogen_cost(
        0.75,
        "base",
        TEAOptions {
            temperature_k: Some(f64::NAN),
            compression_delta_p_bar: f64::NAN,
            solid_c_selectivity: f64::NAN,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tea_nan.h2_cost_usd_kg.is_finite());

    // Wave 4: C3H8O3 glycerol has n_o = 3 (nu_c = 0.0), recycle_ratio scales with r_psa,
    // and reversible Cantera mechanism uses <=> with NASA7 adsorption enthalpy offsets.
    let glyc = hydrogen::reactors::feedstocks::resolve_feedstock(Some("glycerol")).unwrap();
    assert_eq!(glyc.n_o, 3);
    assert_eq!(glyc.nu_c(), 0.0);
    let tea_norec = estimate_hydrogen_cost(
        0.50,
        "base",
        TEAOptions {
            psa_feedstock_recovery: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(tea_norec.recycle_ratio, 0.0);
    let yaml = hydrogen::reactors::mechanism_yaml::render_surface_mechanism_yaml("Ni", 0.89, -0.52, 0.83);
    assert!(yaml.contains("<=>"));
    assert!(!yaml.contains(" => "));
    assert!(yaml.contains("5.0e+38"), "4-body R1 prefactor must scale by 1/Gamma^3");
    let yaml_strong_h = hydrogen::reactors::mechanism_yaml::render_surface_mechanism_yaml("W-Pd-V", 0.69, -0.81, 0.08);
    assert!(yaml_strong_h.contains("Ea: 176.31"), "H2 desorption barrier must exceed |dH_des| + 20 kJ/mol");

    // Wave 5: refractory Zr/Hf/Sc MAX phases are admissible; round-robin branch_search gives equal class spread
    for m in ["Ti", "Zr", "Hf", "Sc"] {
        assert_eq!(
            phase_stable_at_application_t(&g(&["MAXPhase", m, "Al", "C"]), Some(1073.15), APPLICATION_PYROLYSIS).status,
            ScopeStatus::Candidate,
            "{m}2AlC MAX phase should be admissible"
        );
    }
    let rr = hydrogen::search::branch_search::run_branch_search(128, 36).unwrap();
    let distinct_classes: std::collections::HashSet<&str> =
        rr.iter().map(|c| c.material_class.as_str()).collect();
    assert!(distinct_classes.len() >= 5, "expected diverse round-robin classes, got {distinct_classes:?}");

    // Wave 5b: Sabatier desorption-aware effective barrier exposes H*/C* overbinding traps
    // without penalizing balanced catalysts.
    use hydrogen::stages::orchestration::{
        classify_structure_fidelity, sabatier_effective_barrier_ev, select_diverse_indices,
    };
    assert_eq!(classify_structure_fidelity("SolidCatalyst", &["Nb", "Mn", "V"]), "all_metal");
    assert_eq!(
        classify_structure_fidelity("SolidCatalyst", &["Nb", "C", "Mn"]),
        "interstitial_rocksalt"
    );
    assert_eq!(classify_structure_fidelity("MAXPhase", &["Ti", "Si", "C"]), "class_native");

    // Wave 6: true BCC(110) geometry and Guo et al. VEC crystal routing
    use hydrogen::screening::structure_builders::{build_bcc110_slab, prefers_bcc};
    let w_bcc = build_bcc110_slab("W", 2, 2, 3, 12.0).unwrap();
    assert_eq!(w_bcc.atoms.len(), 12);
    let a_w = hydrogen::screening::structure_builders::lattice_constant_a("W").unwrap().0;
    assert!((w_bcc.cell[0][0] - 2.0 * a_w).abs() < 1e-6);
    assert!((w_bcc.cell[2][2] - (2.0 * a_w / 2.0_f64.sqrt() + 12.0)).abs() < 1e-6);
    assert!(prefers_bcc(&["W", "Cr", "Fe"]));
    assert!(prefers_bcc(&["Nb", "Mn", "V"]));
    assert!(!prefers_bcc(&["Fe", "Co", "Ni", "Cu"]));
    // Non-metallic SolidCatalyst dopants (C/N/O/P/S/B) are excluded so they cannot drop out and
    // collapse distinct genomes onto identical metallic slabs (e.g. Mn-C-Cr == Mn-Cr-O).
    let sc_o = vec![
        GenomeElement::Str("SolidCatalyst".into()),
        GenomeElement::Str("Mn".into()),
        GenomeElement::Str("Al2O3".into()),
        GenomeElement::Str("111".into()),
        GenomeElement::Float(0.0),
        GenomeElement::List(vec![GenomeElement::Str("Cr".into()), GenomeElement::Str("O".into())]),
        GenomeElement::Int(1),
        GenomeElement::Int(0),
    ];
    assert_eq!(
        phase_stable_at_application_t(&sc_o, Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::OutOfScope
    );
    // Wave 7: C/N/P/B dopants are admissible and route to true rocksalt B1(100) slabs (6 M + 6 X).
    let mut sc_c = sc_o.clone();
    sc_c[5] = GenomeElement::List(vec![GenomeElement::Str("Cr".into()), GenomeElement::Str("C".into())]);
    assert_eq!(
        phase_stable_at_application_t(&sc_c, Some(1073.15), APPLICATION_PYROLYSIS).status,
        ScopeStatus::Candidate
    );
    let nbc = hydrogen::screening::structure_builders::build_rocksalt_100_slab("Nb", "C", Some("Mn"), 12.0);
    assert_eq!(nbc.atoms.len(), 12);
    assert_eq!(nbc.atoms.iter().filter(|a| a.symbol == "C").count(), 6);
    assert_eq!(nbc.atoms.iter().filter(|a| a.symbol == "Mn").count(), 1);
    assert!((nbc.cell[0][0] - 4.40).abs() < 0.15, "NbC B1 a ≈ 4.40 Å, got {}", nbc.cell[0][0]);
    // Ensure B/C/N/P cannot shadow a metal dopant (regression for Ta-B-Ir == Ta-B-W collision).
    let tab_ir = hydrogen::screening::structure_builders::build_rocksalt_100_slab("Ta", "B", Some("Ir"), 12.0);
    let tab_w = hydrogen::screening::structure_builders::build_rocksalt_100_slab("Ta", "B", Some("W"), 12.0);
    assert_eq!(tab_ir.atoms.iter().filter(|a| a.symbol == "Ir").count(), 1);
    assert_eq!(tab_w.atoms.iter().filter(|a| a.symbol == "W").count(), 1);
    // QE warmup restart overrides render cleanly.
    let mut qcfg = hydrogen::validation::qe_workflows::QEConfig::default();
    qcfg.disk_io = Some("low".into());
    qcfg.startingwfc = Some("file".into());
    let qinp = hydrogen::validation::qe_workflows::render_pw_input(&nbc, &qcfg);
    assert!(qinp.contains("disk_io = 'low'") && qinp.contains("startingwfc = 'file'"));
    assert!((sabatier_effective_barrier_ev(0.971, 0.157, 0.713) - 0.971).abs() < 1e-9);
    assert!((sabatier_effective_barrier_ev(0.050, -1.984, -0.882) - 3.968).abs() < 1e-9);
    assert!((sabatier_effective_barrier_ev(0.500, 0.100, -1.200) - 1.200).abs() < 1e-9);
    let picks = select_diverse_indices(&rr, distinct_classes.len());
    assert_eq!(picks[0], 0);
    let picked_classes: std::collections::HashSet<&str> =
        picks.iter().map(|&i| rr[i].material_class.as_str()).collect();
    assert_eq!(picked_classes.len(), distinct_classes.len());

    // Wave 8: Phase 2 real ΔE_H / ΔE_C coupling suppresses overbinding traps,
    // CH3* adsorbate builder adds 4 atoms cleanly, and Miedema/carburization checks work.
    use hydrogen::data_models::core::ReactorTypeName;
    use hydrogen::reactors::models::{
        dispatch_screening_reactor, dispatch_screening_reactor_with_thermo,
    };
    use hydrogen::screening::structure_builders::add_ch3_adsorbate_on_top;
    use hydrogen::screening::synthesizability::evaluate_candidate_synthesizability;

    let base_pfr = dispatch_screening_reactor(ReactorTypeName::PFR, 0.70, 1073.15, 101_325.0);
    let balanced_pfr = dispatch_screening_reactor_with_thermo(
        ReactorTypeName::PFR,
        0.70,
        -0.25,
        0.50,
        1073.15,
        101_325.0,
    );
    assert!((base_pfr.ch4_conversion - balanced_pfr.ch4_conversion).abs() < 1e-12);
    let h_poisoned_pfr = dispatch_screening_reactor_with_thermo(
        ReactorTypeName::PFR,
        0.70,
        -1.60,
        0.50,
        1073.15,
        101_325.0,
    );
    assert!(
        h_poisoned_pfr.ch4_conversion < balanced_pfr.ch4_conversion - 0.15,
        "strong H* overbinding must suppress reactor conversion by >15%: poisoned={} vs balanced={}",
        h_poisoned_pfr.ch4_conversion,
        balanced_pfr.ch4_conversion
    );

    let ni_ch3 = add_ch3_adsorbate_on_top(&build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap(), 2.00);
    assert_eq!(ni_ch3.atoms.len(), 16);
    assert!(min_pair_distance_2d(&ni_ch3) > 1.05);

    let s_silicide = evaluate_candidate_synthesizability("HEA", &["Ni", "Mo", "W", "Si"]).unwrap();
    assert_eq!(s_silicide.solid_solution_verdict, "intermetallic_or_silicide_risk");
    let s_nb = evaluate_candidate_synthesizability("HEA", &["Nb", "Mn", "V", "Fe"]).unwrap();
    assert_eq!(s_nb.carburization_tier, "bulk_carburization_risk");
    let s_fecuw = evaluate_candidate_synthesizability("SolidCatalyst", &["Fe", "Cu", "W"]).unwrap();
    assert_eq!(s_fecuw.carburization_tier, "surface_carbide_likely");

    // Wave 9: Phase 5 ORR Pourbaix acid-stability gating + OH*/OOH* adsorbate builders
    use hydrogen::screening::fc_cathode_screener::evaluate_orr_pourbaix_stability;
    use hydrogen::screening::structure_builders::{
        add_oh_adsorbate_on_top, add_ooh_adsorbate_on_top,
    };
    let pb_pt = evaluate_orr_pourbaix_stability("SolidCatalyst", &["Pt"]);
    assert!(pb_pt.acid_stable && pb_pt.stability_tier == "noble_acid_stable");
    let pb_ptni = evaluate_orr_pourbaix_stability("SolidCatalyst", &["Pt", "Ni"]);
    assert!(pb_ptni.acid_stable && pb_ptni.stability_tier == "pt_skin_protected_alloy");
    let pb_mn_bare = evaluate_orr_pourbaix_stability("SolidCatalyst", &["Mn", "Fe"]);
    assert!(!pb_mn_bare.acid_stable);
    // Alkali/alkaline-earth/lanthanide and volatile OsO4 alloys must never pass acid stability
    for bad in [
        &["Os", "Li", "Li"][..],
        &["Pt", "Na"][..],
        &["Au", "Mg"][..],
        &["Pt", "La"][..],
        &["Os"][..],
    ] {
        let pb = evaluate_orr_pourbaix_stability("SolidCatalyst", bad);
        assert!(
            !pb.acid_stable,
            "acid-unstable alloy {bad:?} falsely passed Pourbaix as {}",
            pb.stability_tier
        );
    }
    let pb_fe_sac = evaluate_orr_pourbaix_stability("SAC", &["Fe"]);
    assert!(pb_fe_sac.acid_stable && pb_fe_sac.stability_tier == "m_nx_carbon_stabilized");
    let pt_slab = build_fcc111_slab("Pt", 2, 2, 3, 12.0).unwrap();
    assert_eq!(add_oh_adsorbate_on_top(&pt_slab, 1.95).atoms.len(), 14);
    assert_eq!(add_ooh_adsorbate_on_top(&pt_slab, 1.95).atoms.len(), 15);
}
