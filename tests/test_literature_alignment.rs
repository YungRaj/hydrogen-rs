use hydrogen::data_models::core::ReactorTypeName;
use hydrogen::economics::tea::{estimate_scenario_range, TEAOptions};
use hydrogen::electrochemistry::native_models::{
    coupled_electrochemical_operating_point, coupled_ntec_operating_point,
    turquoise_reversible_voltage_v, CoupledElectrochemicalConditions, CoupledNtecConditions,
};
use hydrogen::evidence::pyrolysis_benchmark::{
    effective_barrier_ev, h2_chemical_potential_ev, roc_auc,
};
use hydrogen::fuel_cell::pemfc::{simulate_pemfc, tafel_slope_by_class, PEMFCConfig};
use hydrogen::fuel_cell::stack::{
    couple_reactor_to_pemfc_stack, CoupledReactorInput, CouplingOptions,
};
use hydrogen::reactors::equilibrium::{equilibrium_ch4_conversion_tp, interpolate_x_eq};
use hydrogen::reactors::feedstocks::{
    effective_catalyst_barrier_for_feedstock, feedstock_equilibrium_conversion, resolve_feedstock,
};
use hydrogen::reactors::fluidized_bed::kunii_levenspiel_metrics;
use hydrogen::reactors::mmbcr::mmbcr_hydrodynamics;
use hydrogen::reactors::modes::reactor_applicability;
use hydrogen::reactors::pbr::{ergun_pressure_drop, pellet_effectiveness};
use hydrogen::screening::ood::{compute_model_confidence, confidence_penalty};
use hydrogen::screening::structure_builders::build_fcc111_slab;
use hydrogen::search::scope::{
    pemfc_cathode_scope, phase_stable_at_application_t, GenomeElement, ScopeStatus,
    APPLICATION_PYROLYSIS, DIRECT_PEMFC_CATHODE_CLASSES,
};
use hydrogen::utils::{bep_activation_energy, check_element_safety, orr_overpotential};
use hydrogen::validation::qe_workflows::{atomic_mass_amu, render_pw_input, QEConfig};
use hydrogen::validation::viability::evaluate_pyrolysis_viability;

#[test]
fn test_methane_equilibrium_matches_tabulated_literature() {
    let x_773 = interpolate_x_eq(773.15).unwrap();
    let x_1000 = interpolate_x_eq(1000.0).unwrap();
    let x_1300 = interpolate_x_eq(1300.0).unwrap();
    assert!((x_773 - 0.385).abs() < 1e-6);
    assert!((x_1000 - 0.842).abs() < 1e-6);
    assert!((x_1300 - 0.985).abs() < 1e-6);

    let x_1bar = equilibrium_ch4_conversion_tp(1000.0, 100_000.0, 1.0).unwrap();
    let x_10bar = equilibrium_ch4_conversion_tp(1000.0, 1_000_000.0, 1.0).unwrap();
    assert!(x_10bar < x_1bar);
}

#[test]
fn test_pbr_ergun_fluidized_and_mmbcr_hydrodynamics() {
    let erg = ergun_pressure_drop(1.5, 0.003, 0.40, 0.5, 0.2, 4e-5);
    assert!(erg.delta_p_bar > 0.0 && erg.reynolds_particle > 0.0);

    let eff = pellet_effectiveness(5.0, 0.0015, 1e-5, 0.05);
    assert!(eff.effectiveness_factor > 0.0 && eff.effectiveness_factor <= 1.0);

    let kl = kunii_levenspiel_metrics(0.45, 0.08, 0.05);
    assert!(kl.bubble_fraction > 0.0 && kl.bubble_fraction < 0.85);

    let mm = mmbcr_hydrodynamics(0.10, 4.0);
    assert!(mm.gas_holdup_fraction > 0.0 && mm.interfacial_area_m2_m3 > 0.0);
}

#[test]
fn test_pemfc_all_12_admissible_cathode_classes_and_co_poisoning() {
    assert_eq!(DIRECT_PEMFC_CATHODE_CLASSES.len(), 12);
    for &cls in DIRECT_PEMFC_CATHODE_CLASSES {
        let g = [GenomeElement::Str(cls.to_owned()), GenomeElement::Str("Fe".to_owned())];
        assert_eq!(pemfc_cathode_scope(&g).status, ScopeStatus::Candidate);

        let tafel = tafel_slope_by_class(cls);
        let res = simulate_pemfc(&PEMFCConfig {
            cathode_catalyst: cls.to_owned(),
            orr_tafel_slope_mv_dec: tafel,
            orr_overpotential_v: 0.35,
            ..Default::default()
        })
        .unwrap();
        assert!(res.peak_power_w_cm2 > 0.0);
    }

    // CO poisoning reduces anode HOR exchange current & peak power
    let clean = simulate_pemfc(&PEMFCConfig {
        co_ppm: 0.0,
        ..Default::default()
    })
    .unwrap();
    let poisoned = simulate_pemfc(&PEMFCConfig {
        co_ppm: 50.0,
        ..Default::default()
    })
    .unwrap();
    assert!(poisoned.hydrogen_impurity_factor < clean.hydrogen_impurity_factor);
    assert!(poisoned.peak_power_w_cm2 < clean.peak_power_w_cm2);
}

#[test]
fn test_catalyst_class_reactor_applicability_and_phase_scope_matrix() {
    assert_eq!(
        reactor_applicability(ReactorTypeName::MMBCR, Some("MoltenMetal")),
        (true, None)
    );
    assert!(!reactor_applicability(ReactorTypeName::PFR, Some("MoltenMetal")).0);
    assert!(!reactor_applicability(ReactorTypeName::MMBCR, Some("SolidCatalyst")).0);

    // ADR 0001: MetalHydride, MOF, COF, MXene, Perovskite out-of-scope for pyrolysis
    for cls in ["MetalHydride", "MOF", "COF", "MXene", "Perovskite"] {
        let g = [GenomeElement::Str(cls.to_owned())];
        assert_eq!(
            phase_stable_at_application_t(&g, Some(1073.15), APPLICATION_PYROLYSIS).status,
            ScopeStatus::OutOfScope
        );
    }
}

#[test]
fn test_bio_derived_and_oxygenated_feedstocks_psa_pemfc_tea() {
    for fs in ["CH4", "C3H8", "diesel", "biomethane", "biogas", "glycerol", "biomass"] {
        let spec = resolve_feedstock(Some(fs)).unwrap();
        let x_eq = feedstock_equilibrium_conversion(1100.0, 101_325.0, spec, 0.95);
        assert!(x_eq > 0.0 && x_eq <= 0.999);
        assert!(effective_catalyst_barrier_for_feedstock(1.0, spec) <= 1.0);

        let tea = estimate_scenario_range(
            0.80,
            TEAOptions {
                temperature_k: Some(1073.15),
                feedstock: Some(fs),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(tea.min_usd_kg <= tea.max_usd_kg);

        let coupled = couple_reactor_to_pemfc_stack(
            &CoupledReactorInput {
                feedstock: Some(fs.to_owned()),
                reactor_type: Some("PFR".to_owned()),
                champion_catalyst: Some("Ni-Fe".to_owned()),
                catalyst_name: None,
                dft_calibrated_single_pass_ch4_conversion: None,
                single_pass_feedstock_conversion: Some(0.80),
                single_pass_ch4_conversion: Some(0.80),
                ch4_conversion: Some(0.80),
                h2_selectivity: Some(0.95),
                c2_carbon_selectivity: Some(0.05),
                solid_c_selectivity: Some(0.95),
                exit_x_h2: None,
                exit_x_co: None,
                exit_x_c2h4: None,
                t_k: Some(1073.15),
                specific_energy_kwh_kg_h2: None,
                dft_calibrated_energy_input_kwh_kg_h2_base: None,
                ergun_delta_p_bar: Some(0.5),
                dft_calibrated_tea_base_h2_usd_kg: None,
                dft_calibrated_tea_optimistic_h2_usd_kg: None,
            },
            CouplingOptions::default(),
        )
        .unwrap();
        assert!(coupled.stack_net_power_kw > 0.0);
        assert!(coupled.well_to_power_lhv_efficiency > 0.0);
    }
}

#[test]
fn test_electrochemical_zero_overpotential_and_ntec() {
    let e_rev = turquoise_reversible_voltage_v(823.15, 4);
    let mut zero_eta = CoupledElectrochemicalConditions::default();
    zero_eta.applied_potential_v = Some(e_rev);
    let res_zero = coupled_electrochemical_operating_point(zero_eta);
    assert!(res_zero.current_density_a_cm2.abs() < 1e-12);
    assert!(res_zero.ch4_conversion.abs() < 1e-12);

    let ntec = coupled_ntec_operating_point(CoupledNtecConditions::default()).unwrap();
    assert!(ntec.ch4_conversion > 0.0 && ntec.damkohler_number > 0.0);
}

#[test]
fn test_screening_and_descriptor_parity_benchmarks() {
    assert!((bep_activation_energy(-0.5, 0.87, 0.75, Some("SolidCatalyst"), true) - 0.495).abs() < 1e-12);
    assert!(!check_element_safety(&["Ni", "Cd"]).0);
    let (eta, _) = orr_overpotential(0.80, 1.90, 3.85);
    assert!(eta > 0.0);

    let conf = compute_model_confidence("SolidCatalyst", &["Ni", "Pt"]);
    assert!(conf > 0.9 && confidence_penalty(conf) < 0.1);

    let mu = h2_chemical_potential_ev(1000.0, 1.0).unwrap();
    assert!(mu < 0.0);
    let eff = effective_barrier_ev(&[0.6, 0.8], 1000.0).unwrap();
    assert!(eff > 0.6 && eff < 0.8);
    assert_eq!(roc_auc(&[true, false], &[0.9, 0.1]).unwrap(), 1.0);

    let slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap();
    let pw = render_pw_input(&slab, &QEConfig::default());
    assert!(pw.contains("nspin = 2"));
    assert!((atomic_mass_amu("Ni") - 58.693).abs() < 1e-6);

    assert!(evaluate_pyrolysis_viability(0.85, 0.2, 0.75, 0.95).viable);
    assert!(!evaluate_pyrolysis_viability(2.20, 0.2, 0.75, 0.95).viable);
}
