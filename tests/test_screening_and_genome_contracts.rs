use hydrogen::screening::objectives::{ORR_OBJECTIVES, TURQUOISE_OBJECTIVES};
use hydrogen::screening::supported_nanoparticle::dispersion_fraction;
use hydrogen::utils::{
    arrhenius_rate, bep_activation_energy, check_element_safety, finite_float, orr_overpotential,
    tst_prefactor,
};

#[test]
fn test_objectives_specs_and_directions() {
    assert_eq!(TURQUOISE_OBJECTIVES.len(), 4);
    assert!(TURQUOISE_OBJECTIVES.iter().all(|o| o.direction == "minimize" && o.active));
    assert_eq!(ORR_OBJECTIVES.len(), 4);
    assert!(ORR_OBJECTIVES.iter().all(|o| o.direction == "minimize" && o.active));
}

#[test]
fn test_supported_nanoparticle_dispersion_monotonic_and_bounded() {
    assert!((dispersion_fraction(0.0) - 1.0).abs() < 1e-12);
    assert!((dispersion_fraction(1.0) - 0.9).abs() < 1e-12);
    assert!(dispersion_fraction(2.0) > dispersion_fraction(5.0));
    assert!(dispersion_fraction(5.0) > dispersion_fraction(20.0));
    assert!((dispersion_fraction(1000.0) - 0.02).abs() < 1e-12);
}

#[test]
fn test_volcano_orr_overpotential_and_bep_contracts() {
    let (eta_opt, _rds_opt) = orr_overpotential(0.95, 2.15, 3.85);
    let (eta_over, _) = orr_overpotential(0.20, 1.00, 2.80);
    let (eta_under, _) = orr_overpotential(1.40, 3.10, 4.70);
    assert!(eta_opt < eta_over);
    assert!(eta_opt < eta_under);

    let e_unclamped = bep_activation_energy(-2.0, 1.0, 0.8, None, false);
    assert!((e_unclamped - (-0.6)).abs() < 1e-12);
    let e_clamped = bep_activation_energy(-2.0, 1.0, 0.8, None, true);
    assert!((e_clamped - 0.01).abs() < 1e-12);

    let (safe, msg) = check_element_safety(&["Ni", "Pt", "Fe"]);
    assert!(safe, "unexpected unsafe: {msg}");
    let (unsafe_flag, _) = check_element_safety(&["Ni", "Cd"]);
    assert!(!unsafe_flag);
    assert!(finite_float(1.23, "test").is_ok());
    assert!(finite_float(f64::NAN, "test").is_err());
    assert_eq!(arrhenius_rate(1e13, 0.8, 0.0), 0.0);
    assert!(tst_prefactor(1000.0, 0.0) > 1e13);
}
