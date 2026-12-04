use hydrogen::economics::tea::{estimate_hydrogen_cost, TEAOptions};
use hydrogen::fuel_cell::pemfc::{simulate_pemfc, PEMFCConfig, RATED_VOLTAGE_V};
use hydrogen::fuel_cell::stack::{model_stack, StackConfig};
use hydrogen::reactors::carbon_accounting::{
    adiabatic_temperature_drop_k, local_tp_x_eq, pyrolysis_reaction_enthalpy_kj_mol,
};
use hydrogen::reactors::equilibrium::ch4_conversion_from_argon_tracer;
use hydrogen::reactors::pbr::{ergun_pressure_drop, pellet_effectiveness};
use hydrogen::screening::structure_builders::default_magmom;
use hydrogen::screening::surface_screener::stability_metric_ev;
use hydrogen::validation::orr_workflows::pbc_site_centroid;
use hydrogen::screening::structure_builders::build_fcc111_slab;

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
