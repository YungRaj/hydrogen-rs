//! DFT-anchored Cantera 3.2 + TEA + 400-cell PEMFC operating-temperature comparison.
//!
//! Feeds converged 50 Ry spin-polarized QE DFT `(Ea_TS, ΔE_H, ΔE_C)` for our top zero-PGM
//! and Re finalists plus pure-metal controls (`Ru`, `Fe`, `Ni`, `Co`) into the live Cantera
//! C++ FFI PFR/PBR reactors and TEA model across `773–1173 K`.

use hydrogen::data_models::core::ReactorTypeName;
use hydrogen::economics::tea::{
    estimate_catalyst_lifetime_hours, estimate_catalyst_replacement_ref_usd_kg_h2,
    estimate_scenario_range, TEAOptions,
};
use hydrogen::reactors::models::dispatch_screening_reactor_with_thermo;
use hydrogen::screening::synthesizability::evaluate_candidate_synthesizability;
use hydrogen::search::scope::melting_point_k;
use serde::Serialize;

#[derive(Serialize)]
struct TempPoint {
    t_k: f64,
    t_c: f64,
    ch4_conversion: f64,
    h2_selectivity: f64,
    solid_c_selectivity: f64,
    net_lcoh_usd_kg: Option<f64>,
}

#[derive(Serialize)]
struct CatalystCurveReport {
    name: String,
    material_class: String,
    elements: Vec<String>,
    ea_ts_dft_ev: f64,
    de_c_dft_ev: f64,
    de_h_dft_ev: f64,
    de_o_dft_ev: f64,
    t50_k: Option<f64>,
    t80_k: Option<f64>,
    conv_923k: f64,
    conv_1023k: f64,
    conv_1073k: f64,
    lifetime_h_1073k: f64,
    gross_lcoh_1073k_usd_kg: Option<f64>,
    net_lcoh_1073k_usd_kg: Option<f64>,
    solid_solution_verdict: String,
    curve: Vec<TempPoint>,
}

fn interpolate_t_for_conv(pts: &[TempPoint], target: f64) -> Option<f64> {
    for w in pts.windows(2) {
        if w[0].ch4_conversion <= target && w[1].ch4_conversion >= target {
            let dx = w[1].ch4_conversion - w[0].ch4_conversion;
            if dx.abs() < 1e-12 {
                return Some(w[0].t_k);
            }
            let f = (target - w[0].ch4_conversion) / dx;
            return Some(w[0].t_k + f * (w[1].t_k - w[0].t_k));
        }
    }
    if pts.first().is_some_and(|p| p.ch4_conversion >= target) {
        return Some(pts[0].t_k);
    }
    None
}

fn main() {
    // Converged 50 Ry spin-polarized QE DFT parameters: (name, class, elems, Ea_TS, dEC, dEH, dEO)
    let systems: &[(&str, &str, &[&str], f64, f64, f64, f64)] = &[
        ("Fe-Co-Ni-Mo", "HEA", &["Fe", "Co", "Ni", "Mo"], 0.941, 1.330, -0.477, -0.436),
        ("Co-Cr-Fe", "SolidCatalyst", &["Co", "Cr", "Fe"], 0.926, 0.893, -0.578, -0.439),
        ("Re-Co-Fe", "SolidCatalyst", &["Re", "Co", "Fe"], 0.960, 1.122, -0.476, -0.045),
        ("W-Co-Re", "SolidCatalyst", &["W", "Co", "Re"], 1.020, 1.228, -0.528, -0.308),
        ("Ru(0001)", "SolidCatalyst", &["Ru"], 0.852, 1.087, -0.479, 0.124),
        ("Fe(110)", "SolidCatalyst", &["Fe"], 0.955, 0.660, -0.558, -0.571),
        ("Ni(111)", "SolidCatalyst", &["Ni"], 1.160, 1.559, -0.428, 0.620),
        ("Co(111)", "SolidCatalyst", &["Co"], 1.245, 1.255, -0.347, 0.183),
    ];

    let temps_k: Vec<f64> = (0..=16).map(|i| 773.15 + (i as f64) * 25.0).collect(); // 500 C -> 900 C
    let mut reports = Vec::new();

    eprintln!(
        "{:<14} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7}",
        "Catalyst", "Ea_TS", "T50(C)", "T80(C)", "X@650C", "X@750C", "X@800C", "Life(h)", "LCOH($)"
    );
    eprintln!("{}", "-".repeat(92));

    for &(name, cls, elems, ea_ts, dec, deh, deo) in systems {
        let coking = dec - 2.0 * deh;
        let hm = elems.first().and_then(|e| melting_point_k(e));
        let life_h = estimate_catalyst_lifetime_hours(cls, coking, 1073.15, hm);
        let rep_ref = estimate_catalyst_replacement_ref_usd_kg_h2(cls, elems);
        let synth = evaluate_candidate_synthesizability(cls, elems)
            .map(|s| s.solid_solution_verdict)
            .unwrap_or_else(|| "unknown".to_owned());

        let mut curve = Vec::with_capacity(temps_k.len());
        for &t_k in &temps_k {
            let r = dispatch_screening_reactor_with_thermo(
                ReactorTypeName::PBR,
                ea_ts,
                deh,
                dec,
                t_k,
                101_325.0,
            );
            let lcoh = if r.ch4_conversion >= 0.02 {
                estimate_scenario_range(
                    r.ch4_conversion.clamp(0.02, 0.99),
                    TEAOptions {
                        temperature_k: Some(t_k),
                        solid_c_selectivity: r.solid_c_selectivity,
                        h2_selectivity: r.h2_selectivity,
                        compression_delta_p_bar: r.ergun_delta_p_bar.unwrap_or(0.0),
                        catalyst_lifetime_h: Some(life_h),
                        catalyst_replacement_usd_kg_h2_ref: rep_ref,
                        reactor_type: Some("PBR"),
                        ..Default::default()
                    },
                )
                .ok()
                .and_then(|s| s.estimates.get("base").map(|e| e.h2_cost_usd_kg))
            } else {
                None
            };
            curve.push(TempPoint {
                t_k,
                t_c: t_k - 273.15,
                ch4_conversion: r.ch4_conversion,
                h2_selectivity: r.h2_selectivity,
                solid_c_selectivity: r.solid_c_selectivity,
                net_lcoh_usd_kg: lcoh,
            });
        }

        let t50 = interpolate_t_for_conv(&curve, 0.50);
        let t80 = interpolate_t_for_conv(&curve, 0.80);
        let at = |tc: f64| {
            curve
                .iter()
                .min_by(|a, b| (a.t_c - tc).abs().total_cmp(&(b.t_c - tc).abs()))
                .map(|p| p.ch4_conversion)
                .unwrap_or(0.0)
        };
        let c650 = at(650.0);
        let c750 = at(750.0);
        let c800 = at(800.0);
        let tea800 = estimate_scenario_range(
            c800.clamp(0.02, 0.99),
            TEAOptions {
                temperature_k: Some(1073.15),
                catalyst_lifetime_h: Some(life_h),
                catalyst_replacement_usd_kg_h2_ref: rep_ref,
                reactor_type: Some("PBR"),
                ..Default::default()
            },
        )
        .ok();
        let gross800 = tea800
            .as_ref()
            .and_then(|s| s.estimates.get("base").map(|e| e.gross_h2_cost_usd_kg));
        let net800 = tea800
            .as_ref()
            .and_then(|s| s.estimates.get("base").map(|e| e.h2_cost_usd_kg));

        let fmt_t = |v: Option<f64>| v.map_or_else(|| "  >900".to_owned(), |k| format!("{:6.1}", k - 273.15));
        let fmt_l = |v: Option<f64>| v.map_or_else(|| "      -".to_owned(), |x| format!("${x:6.3}"));
        eprintln!(
            "{:<14} | {:6.3} | {} | {} | {:5.1}% | {:6.1}% | {:6.1}% | {:7.0} | {}",
            name,
            ea_ts,
            fmt_t(t50),
            fmt_t(t80),
            c650 * 100.0,
            c750 * 100.0,
            c800 * 100.0,
            life_h,
            fmt_l(net800)
        );
        reports.push(CatalystCurveReport {
            name: name.to_owned(),
            material_class: cls.to_owned(),
            elements: elems.iter().map(|s| (*s).to_owned()).collect(),
            ea_ts_dft_ev: ea_ts,
            de_c_dft_ev: dec,
            de_h_dft_ev: deh,
            de_o_dft_ev: deo,
            t50_k: t50,
            t80_k: t80,
            conv_923k: c650,
            conv_1023k: c750,
            conv_1073k: c800,
            lifetime_h_1073k: life_h,
            gross_lcoh_1073k_usd_kg: gross800,
            net_lcoh_1073k_usd_kg: net800,
            solid_solution_verdict: synth,
            curve,
        });
    }

    println!("{}", serde_json::to_string_pretty(&reports).unwrap());
}
