use hydrogen::electrochemistry::native_models::{
    coupled_electrochemical_operating_point, coupled_ntec_operating_point,
    CoupledElectrochemicalConditions, CoupledElectrochemicalResult, CoupledNtecConditions,
    CoupledNtecResult,
};
use hydrogen::fuel_cell::stack::{
    couple_reactor_to_pemfc_stack, model_stack, CoupledReactorInput, CoupledReactorPEMFCResult,
    CouplingOptions, StackConfig, StackResult,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct StackElectrochemGolden {
    stack_default: StackResult,
    coupled_reactor_pemfc: CoupledReactorPEMFCResult,
    ntec_default: CoupledNtecResult,
    ec_molten: CoupledElectrochemicalResult,
    ec_aqueous: CoupledElectrochemicalResult,
}

#[test]
fn parity_stack_and_electrochemistry() {
    let raw = include_str!("../fixtures/golden_stack_electrochem_parity.json");
    let g: StackElectrochemGolden = serde_json::from_str(raw).expect("valid golden json");

    let s = model_stack(&StackConfig::default());
    assert!((s.net_power_kw - g.stack_default.net_power_kw).abs() < 1e-12);
    assert!((s.system_efficiency - g.stack_default.system_efficiency).abs() < 1e-12);
    assert!((s.cost_per_kw - g.stack_default.cost_per_kw).abs() < 1e-12);

    let coupled = couple_reactor_to_pemfc_stack(
        &CoupledReactorInput {
            feedstock: Some("CH4".to_owned()),
            reactor_type: Some("PFR".to_owned()),
            champion_catalyst: Some("Ni-Fe".to_owned()),
            catalyst_name: None,
            dft_calibrated_single_pass_ch4_conversion: None,
            single_pass_feedstock_conversion: None,
            single_pass_ch4_conversion: Some(0.78),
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
            ergun_delta_p_bar: Some(0.8),
            dft_calibrated_tea_base_h2_usd_kg: None,
            dft_calibrated_tea_optimistic_h2_usd_kg: None,
        },
        CouplingOptions::default(),
    )
    .unwrap();
    assert_eq!(coupled, g.coupled_reactor_pemfc);

    let ntec = coupled_ntec_operating_point(CoupledNtecConditions::default()).unwrap();
    assert!((ntec.ch4_conversion - g.ntec_default.ch4_conversion).abs() < 1e-12);
    assert!(
        (ntec.specific_energy_kwh_kg_h2 - g.ntec_default.specific_energy_kwh_kg_h2).abs() < 1e-12
    );
    assert!((ntec.damkohler_number - g.ntec_default.damkohler_number).abs() < 1e-12);

    let ec_molten = coupled_electrochemical_operating_point(CoupledElectrochemicalConditions::default());
    assert!((ec_molten.ch4_conversion - g.ec_molten.ch4_conversion).abs() < 1e-12);
    assert!((ec_molten.cell_voltage_v - g.ec_molten.cell_voltage_v).abs() < 1e-12);
    assert!(
        (ec_molten.specific_energy_kwh_kg_h2 - g.ec_molten.specific_energy_kwh_kg_h2).abs()
            < 1e-12
    );

    let mut aq_cond = CoupledElectrochemicalConditions::default();
    aq_cond.temperature_k = 353.15;
    let ec_aq = coupled_electrochemical_operating_point(aq_cond);
    assert_eq!(ec_aq.electrolyte_phase, "aqueous");
    assert!((ec_aq.ch4_conversion - g.ec_aqueous.ch4_conversion).abs() < 1e-12);
    assert!((ec_aq.cell_voltage_v - g.ec_aqueous.cell_voltage_v).abs() < 1e-12);
    assert!(
        (ec_aq.specific_energy_kwh_kg_h2 - g.ec_aqueous.specific_energy_kwh_kg_h2).abs() < 1e-12
    );
}
