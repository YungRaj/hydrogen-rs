use hydrogen::fuel_cell::pemfc::tafel_slope_by_class;
use hydrogen::screening::fc_cathode_screener::{screen_cathode_across_membranes, MEMBRANE_TYPES};
use hydrogen::screening::structure_builders::build_sac_graphene;

#[test]
fn test_orr_membrane_screening_and_pgm_free_loading() {
    assert_eq!(MEMBRANE_TYPES.len(), 4);
    let sac_res = screen_cathode_across_membranes("Fe-N4-C", 0.30, "SAC").unwrap();
    assert_eq!(sac_res.len(), 4);
    assert!(sac_res.iter().all(|r| r.peak_power_w_cm2 > 0.5));
    assert!(tafel_slope_by_class("SAC") > 0.0);

    let sac_struct = build_sac_graphene("Fe", 15.0);
    assert!(sac_struct.atoms.iter().any(|a| a.symbol == "Fe"));
    assert!(sac_struct.atoms.iter().any(|a| a.symbol == "N"));
}
