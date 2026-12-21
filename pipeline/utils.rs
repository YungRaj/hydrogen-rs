//! Shared physical constants, kinetics, ORR CHE overpotential, and element safety filters.

/// Ideal gas constant in `J/(mol*K)`.
pub const R_J_MOL_K: f64 = 8.314462618;
/// Boltzmann constant in `eV/K`.
pub const K_B_EV_K: f64 = 8.617333262e-5;
/// Planck constant in `eV*s`.
pub const H_EV_S: f64 = 4.135667696e-15;
/// Faraday constant in `C/mol`.
pub const FARADAY_C_MOL: f64 = 96485.33212;
/// Lower heating value of molecular hydrogen in `kWh/kg`.
pub const LHV_H2_KWH_KG: f64 = 33.33;

/// Element symbols excluded due to toxicity or radioactivity concerns.
pub const TOXIC_ELEMENTS: &[&str] = &["Os", "Tl", "Po", "Tc", "Pm", "Cd", "Hg", "Be", "As"];

/// Validate that `value` is finite, returning an error message labeled with `label` otherwise.
pub fn finite_float(value: f64, label: &str) -> Result<f64, String> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("{label} must be finite, got {value}"))
    }
}

/// Check whether all element symbols in `elements` pass the toxic/radioactive filter.
pub fn check_element_safety(elements: &[&str]) -> (bool, String) {
    let toxic: Vec<&str> = elements
        .iter()
        .copied()
        .filter(|e| TOXIC_ELEMENTS.contains(e))
        .collect();
    if toxic.is_empty() {
        (true, "OK".to_owned())
    } else {
        (
            false,
            format!("Contains toxic/radioactive elements: {}", toxic.join(", ")),
        )
    }
}

/// Evaluate the Arrhenius rate constant from prefactor `a`, activation energy `e_act_ev` (`[eV]`), and temperature `t_k` (`[K]`).
pub fn arrhenius_rate(a: f64, e_act_ev: f64, t_k: f64) -> f64 {
    if !a.is_finite() || !e_act_ev.is_finite() || !t_k.is_finite() || t_k <= 0.0 || a <= 0.0 {
        return 0.0;
    }
    a * (-e_act_ev.max(0.0) / (K_B_EV_K * t_k)).exp()
}

/// Compute the Eyring transition-state theory prefactor at temperature `t_k` (`[K]`) with optional activation entropy `delta_s_ev_k` (`[eV/K]`).
pub fn tst_prefactor(t_k: f64, delta_s_ev_k: f64) -> f64 {
    if !t_k.is_finite() || !delta_s_ev_k.is_finite() || t_k <= 0.0 {
        return 0.0;
    }
    let mut a_tst = (K_B_EV_K * t_k) / H_EV_S;
    if delta_s_ev_k != 0.0 {
        a_tst *= (delta_s_ev_k / K_B_EV_K).exp();
    }
    a_tst
}

/// Estimate activation energy (`[eV]`) via Brønsted-Evans-Polanyi scaling for `material_class` (or fallback `alpha`, `beta`).
pub fn bep_activation_energy(
    delta_e_rxn: f64,
    alpha: f64,
    beta: f64,
    material_class: Option<&str>,
    clamp: bool,
) -> f64 {
    let (a, b) = match material_class {
        Some("SolidCatalyst") | Some("SupportedNanoparticle") => (0.87, 0.75),
        Some("HEA") => (0.90, 0.78),
        Some("MoltenMetal") => (0.50, 0.60),
        Some("SAC") => (0.95, 0.70),
        Some("DAC") => (0.92, 0.72),
        Some("Perovskite") => (1.50, 0.55),
        Some("MAXPhase") => (1.00, 0.70),
        Some("MetalHydride") => (0.80, 0.65),
        Some("MOF") | Some("COF") => (2.00, 0.40),
        Some("Spinel") => (1.40, 0.58),
        Some("MXene") => (1.05, 0.68),
        Some("SAA") => (0.85, 0.76),
        Some("MetalFreeCarbon") => (2.20, 0.35),
        _ => (alpha, beta),
    };
    if !delta_e_rxn.is_finite() {
        return f64::NAN;
    }
    let e_act = a + b * delta_e_rxn;
    if clamp {
        e_act.max(delta_e_rxn).clamp(0.01, 5.0)
    } else {
        e_act
    }
}

/// Compute 4-electron CHE ORR overpotential and rate-determining step.
pub fn orr_overpotential(dg_oh: f64, dg_o: f64, dg_ooh: f64) -> (f64, &'static str) {
    let steps = [
        (dg_ooh - 4.92, "O2 -> OOH*"),
        (dg_o - dg_ooh, "OOH* -> O*"),
        (dg_oh - dg_o, "O* -> OH*"),
        (-dg_oh, "OH* -> H2O"),
    ];
    let (max_dg, rds) = steps
        .into_iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    let u_l = -max_dg;
    ((1.229 - u_l).max(0.0), rds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safety_bep_and_orr_che() {
        assert!(!check_element_safety(&["Ni", "Os"]).0);
        assert!(check_element_safety(&["Ni", "Fe"]).0);
        assert!((bep_activation_energy(-0.5, 0.87, 0.75, Some("MoltenMetal"), true) - 0.2).abs() < 1e-12);
        let (eta, _) = orr_overpotential(0.75, 1.80, 3.70);
        assert!(eta > 0.0);
    }
}
