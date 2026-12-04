use hydrogen::economics::tea::{estimate_scenario_range, TEAOptions, TEAScenarioRangeResult};
use hydrogen::fuel_cell::pemfc::{simulate_pemfc, PEMFCConfig};
use hydrogen::reactors::feedstocks::{
    effective_catalyst_barrier_for_feedstock, feedstock_equilibrium_conversion,
    feedstock_reaction_enthalpy_kj_mol, resolve_feedstock,
};
use hydrogen::search::scope::{phase_stable_at_application_t, GenomeElement, ScopeStatus};
use serde::Deserialize;

#[derive(Deserialize)]
struct FullGolden {
    feedstocks: Vec<FeedstockCase>,
    scope: Vec<ScopeCase>,
    pemfc_default: PemfcGolden,
    tea: Vec<TeaCase>,
}

#[derive(Deserialize)]
struct FeedstockCase {
    formula: String,
    kg_feed_per_kg_h2: f64,
    kg_c_per_kg_h2: f64,
    dh_1073: f64,
    x_eq_1100_1bar: f64,
    eff_barrier_1_0: f64,
}

#[derive(Deserialize)]
struct ScopeCase {
    app: String,
    genome: Vec<GenomeElement>,
    #[serde(rename = "T_K")]
    t_k: Option<f64>,
    status: String,
}

#[derive(Deserialize)]
struct PemfcGolden {
    #[serde(rename = "OCV_V")]
    ocv_v: f64,
    #[serde(rename = "OCV_wet_V")]
    ocv_wet_v: f64,
    #[serde(rename = "peak_power_W_cm2")]
    peak_power_w_cm2: f64,
    #[serde(rename = "peak_current_A_cm2")]
    peak_current_a_cm2: f64,
    #[serde(rename = "peak_voltage_V")]
    peak_voltage_v: f64,
    efficiency_at_peak: f64,
    #[serde(rename = "limiting_current_A_cm2")]
    limiting_current_a_cm2: f64,
    #[serde(rename = "R_ohmic_ohm_cm2")]
    r_ohmic_ohm_cm2: f64,
    #[serde(rename = "rated_power_W_cm2")]
    rated_power_w_cm2: Option<f64>,
}

#[derive(Deserialize)]
struct TeaCase {
    feedstock: String,
    conversion: f64,
    result: TEAScenarioRangeResult,
}

#[test]
fn full_workspace_parity_with_python() {
    let raw = include_str!("../fixtures/golden_full_parity.json");
    let golden: FullGolden = serde_json::from_str(raw).expect("valid golden_full_parity.json");

    // 1. Feedstocks
    for fc in &golden.feedstocks {
        let spec = resolve_feedstock(Some(&fc.formula)).unwrap();
        assert!((spec.kg_feed_per_kg_h2() - fc.kg_feed_per_kg_h2).abs() < 1e-12);
        assert!((spec.kg_c_per_kg_h2() - fc.kg_c_per_kg_h2).abs() < 1e-12);
        assert!((feedstock_reaction_enthalpy_kj_mol(1073.15, spec) - fc.dh_1073).abs() < 1e-12);
        assert!(
            (feedstock_equilibrium_conversion(1100.0, 100_000.0, spec, 0.95) - fc.x_eq_1100_1bar)
                .abs()
                < 1e-12
        );
        assert!(
            (effective_catalyst_barrier_for_feedstock(1.0, spec) - fc.eff_barrier_1_0).abs()
                < 1e-12
        );
    }

    // 2. Scope (ADR 0001)
    for sc in &golden.scope {
        let res = phase_stable_at_application_t(&sc.genome, sc.t_k, &sc.app);
        let status_str = match res.status {
            ScopeStatus::Candidate => "candidate",
            ScopeStatus::OutOfScope => "out_of_scope",
            ScopeStatus::Unknown => "unknown",
        };
        assert_eq!(status_str, sc.status, "scope mismatch for {:?}", sc.genome);
    }

    // 3. PEMFC single-cell polarization
    let mut cfg = PEMFCConfig::default();
    cfg.cathode_catalyst = "Pt_C".to_owned();
    cfg.orr_overpotential_v = 0.35;
    let pemfc = simulate_pemfc(&cfg).unwrap();
    assert!((pemfc.ocv_v - golden.pemfc_default.ocv_v).abs() < 1e-12);
    assert!((pemfc.ocv_wet_v - golden.pemfc_default.ocv_wet_v).abs() < 1e-12);
    assert!((pemfc.peak_power_w_cm2 - golden.pemfc_default.peak_power_w_cm2).abs() < 1e-12);
    assert!((pemfc.peak_current_a_cm2 - golden.pemfc_default.peak_current_a_cm2).abs() < 1e-12);
    assert!((pemfc.peak_voltage_v - golden.pemfc_default.peak_voltage_v).abs() < 1e-12);
    assert!((pemfc.efficiency_at_peak - golden.pemfc_default.efficiency_at_peak).abs() < 1e-12);
    assert!((pemfc.limiting_current_a_cm2 - golden.pemfc_default.limiting_current_a_cm2).abs() < 1e-12);
    assert!((pemfc.r_ohmic_ohm_cm2 - golden.pemfc_default.r_ohmic_ohm_cm2).abs() < 1e-12);
    assert!(
        (pemfc.rated_power_w_cm2.unwrap() - golden.pemfc_default.rated_power_w_cm2.unwrap()).abs()
            < 1e-12
    );

    // 4. TEA
    for tc in &golden.tea {
        let opts = TEAOptions {
            temperature_k: Some(1073.15),
            feedstock: Some(&tc.feedstock),
            compression_delta_p_bar: 1.5,
            ..Default::default()
        };
        let res = estimate_scenario_range(tc.conversion, opts).unwrap();
        assert!((res.min_usd_kg - tc.result.min_usd_kg).abs() < 1e-12);
        assert!((res.max_usd_kg - tc.result.max_usd_kg).abs() < 1e-12);
        for (name, est) in &res.estimates {
            let py_est = &tc.result.estimates[name];
            assert!((est.h2_cost_usd_kg - py_est.h2_cost_usd_kg).abs() < 1e-12);
            assert!((est.gross_h2_cost_usd_kg - py_est.gross_h2_cost_usd_kg).abs() < 1e-12);
            assert!(
                (est.energy_input_kwh_kg_h2 - py_est.energy_input_kwh_kg_h2).abs() < 1e-12,
                "energy mismatch for {} conv={} scen={}",
                tc.feedstock,
                tc.conversion,
                name
            );
        }
    }
}
