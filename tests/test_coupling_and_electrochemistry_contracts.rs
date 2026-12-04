use hydrogen::data_models::core::{PathwayModeName, ReactorTypeName};
use hydrogen::electrochemistry::native_models::{
    coupled_electrochemical_operating_point, coupled_ntec_operating_point,
    turquoise_reversible_voltage_v, CoupledElectrochemicalConditions, CoupledNtecConditions,
};
use hydrogen::reactors::models::dispatch_screening_reactor;
use hydrogen::reactors::modes::resolve_pathway_mode;

#[test]
fn test_native_ntec_and_electrochemical_operating_points() {
    let ntec = coupled_ntec_operating_point(CoupledNtecConditions::default()).unwrap();
    assert!(ntec.ch4_conversion > 0.0 && ntec.ch4_conversion <= 1.0);
    assert!(ntec.h2_selectivity > 0.5 && ntec.h2_selectivity <= 1.0);
    assert!(ntec.specific_energy_kwh_kg_h2 > 0.0 && ntec.specific_energy_kwh_kg_h2.is_finite());
    assert!(ntec.damkohler_number > 0.0);

    let echem =
        coupled_electrochemical_operating_point(CoupledElectrochemicalConditions::default());
    assert!(echem.ch4_conversion > 0.0 && echem.ch4_conversion <= 1.0);
    assert!(echem.faradaic_efficiency_h2 > 0.5 && echem.faradaic_efficiency_h2 <= 1.0);
    assert!(echem.cell_voltage_v > 0.0);

    let v_low = turquoise_reversible_voltage_v(400.0, 4);
    let v_high = turquoise_reversible_voltage_v(1000.0, 4);
    assert!(v_high < v_low);
}

#[test]
fn test_pathway_modes_and_reactor_dispatch_parity() {
    let therm = resolve_pathway_mode(Some("thermocatalytic")).unwrap();
    assert_eq!(therm.name, PathwayModeName::Thermocatalytic);
    let ntec_mode = resolve_pathway_mode(Some("ntec")).unwrap();
    assert_eq!(ntec_mode.name, PathwayModeName::Ntec);

    for rt in [
        ReactorTypeName::PFR,
        ReactorTypeName::PBR,
        ReactorTypeName::Fluidized,
        ReactorTypeName::MMBCR,
        ReactorTypeName::NTEC,
        ReactorTypeName::Electrochemical,
    ] {
        let out = dispatch_screening_reactor(rt, 0.85, 1073.15, 101_325.0);
        assert!(out.ch4_conversion >= 0.0 && out.ch4_conversion <= 1.0);
        assert!(out.h2_selectivity > 0.0 && out.h2_selectivity <= 1.0);
    }
}
