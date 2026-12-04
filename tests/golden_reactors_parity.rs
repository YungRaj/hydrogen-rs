use hydrogen::data_models::core::ReactorTypeName;
use hydrogen::reactors::equilibrium::{
    ch4_conversion_from_argon_tracer, ch4_conversion_from_mole_fractions,
    equilibrium_ch4_conversion_tp, interpolate_x_eq,
};
use hydrogen::reactors::modes::{
    reactor_applicability, reactor_temperatures_for_mode, reactor_types_for_mode,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct GoldenFixture {
    equilibrium_tp: Vec<EqCase>,
    mole_fractions: Vec<MoleFractionCase>,
    argon_tracer: Vec<ArgonTracerCase>,
    modes: Vec<ModeCase>,
    applicability: Vec<ApplicabilityCase>,
}

#[derive(Deserialize)]
struct EqCase {
    #[serde(rename = "T_K")]
    t_k: f64,
    #[serde(rename = "P_Pa")]
    p_pa: f64,
    y_ch4_0: f64,
    x1_1bar: f64,
    x_eq_tp: f64,
}

#[derive(Deserialize)]
struct MoleFractionCase {
    x_ch4: f64,
    x_h2: f64,
    val: f64,
}

#[derive(Deserialize)]
struct ArgonTracerCase {
    x_ch4: f64,
    x_ar: f64,
    x_ch4_feed: f64,
    x_ar_feed: f64,
    val: f64,
}

#[derive(Deserialize)]
struct ModeCase {
    mode: String,
    reactor_types: Vec<String>,
    temperatures_k: Vec<f64>,
}

#[derive(Deserialize)]
struct ApplicabilityCase {
    reactor_type: String,
    material_class: Option<String>,
    ok: bool,
    reason: Option<String>,
}

#[test]
fn parity_with_python_golden_fixtures() {
    let raw = include_str!("../fixtures/golden_reactors_parity.json");
    let fixture: GoldenFixture = serde_json::from_str(raw).expect("valid golden fixture JSON");

    for c in &fixture.equilibrium_tp {
        let x1 = interpolate_x_eq(c.t_k).unwrap();
        assert!(
            (x1 - c.x1_1bar).abs() < 1e-12,
            "x1 mismatch at T={}: rust={} py={}",
            c.t_k,
            x1,
            c.x1_1bar
        );
        let x_tp = equilibrium_ch4_conversion_tp(c.t_k, c.p_pa, c.y_ch4_0).unwrap();
        assert!(
            (x_tp - c.x_eq_tp).abs() < 1e-12,
            "x_eq_tp mismatch at T={}, P={}, y0={}: rust={} py={}",
            c.t_k,
            c.p_pa,
            c.y_ch4_0,
            x_tp,
            c.x_eq_tp
        );
    }

    for c in &fixture.mole_fractions {
        let val = ch4_conversion_from_mole_fractions(c.x_ch4, c.x_h2);
        assert!((val - c.val).abs() < 1e-12);
    }

    for c in &fixture.argon_tracer {
        let val = ch4_conversion_from_argon_tracer(c.x_ch4, c.x_ar, c.x_ch4_feed, c.x_ar_feed)
            .unwrap();
        assert!((val - c.val).abs() < 1e-12);
    }

    for c in &fixture.modes {
        let rts: Vec<&str> = reactor_types_for_mode(Some(&c.mode))
            .unwrap()
            .iter()
            .map(|r| r.as_str())
            .collect();
        assert_eq!(rts, c.reactor_types);
        let temps = reactor_temperatures_for_mode(Some(&c.mode)).unwrap();
        assert_eq!(temps, c.temperatures_k.as_slice());
    }

    for c in &fixture.applicability {
        let rt = ReactorTypeName::parse(&c.reactor_type).unwrap();
        let (ok, reason) = reactor_applicability(rt, c.material_class.as_deref());
        assert_eq!(ok, c.ok);
        assert_eq!(reason, c.reason);
    }
}
