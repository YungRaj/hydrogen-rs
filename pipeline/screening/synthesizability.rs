//! Hume-Rothery / Miedema solid-solution synthesizability and CH4 carburization diagnostics.
//!
//! Evaluates multi-component metallic alloys against:
//! - Zhang et al. (2008) solid-solution criteria (`delta <= 6.6%`, `Omega >= 1.1`, `-11.6 <= dH_mix <= +3.2 kJ/mol`)
//! - Takeuchi & Inoue (2005) binary liquid mixing enthalpies (`Mater. Trans. 46(12), 2817-2829`)
//! - Guo et al. (2011) valence electron concentration (`VEC`) phase predictor
//! - Barin / JANAF standard metal-carbide formation free energies at 1073 K (`M + CH4 -> MC + 2 H2`)
//!
//! All diagnostics are strictly informational (they do not exclude elements from raw-physics discovery).

use crate::search::scope::melting_point_k;
use serde::{Deserialize, Serialize};

const R_GAS_J_MOL_K: f64 = 8.314_462_618;

/// Consolidated Hume-Rothery / Miedema solid-solution and carburization diagnostic report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlloySynthesizabilityReport {
    /// Atomic size mismatch parameter `delta` `[%]` (Zhang et al., 2008).
    pub delta_pct: f64,
    /// Miedema binary-summed enthalpy of mixing `ΔH_mix` `[kJ/mol]`.
    pub dh_mix_kj_mol: f64,
    /// Ideal configurational entropy of mixing `ΔS_mix` `[J/(mol·K)]`.
    pub ds_mix_j_mol_k: f64,
    /// Composition-weighted melting temperature `T_m` `[K]`.
    pub t_melt_k: f64,
    /// Solid-solution stability parameter `Ω = T_m ΔS_mix / (1000 |ΔH_mix|)` (`999.0` if `ΔH_mix == 0`).
    pub omega: f64,
    /// Valence electron concentration `VEC` (Guo et al., 2011: `< 6.87` BCC, `>= 8.0` FCC).
    pub vec: f64,
    /// Solid-solution verdict (`single_phase_solid_solution`, `entropy_stabilized_segregation_risk`,
    /// `intermetallic_or_silicide_risk`, `phase_separation_risk`, or `pure_element`).
    pub solid_solution_verdict: String,
    /// Most negative carbide formation free energy `ΔG_f°(MC, 1073 K)` among constituent metals `[kJ/mol C]`.
    pub min_carbide_dg_1073k_kj_mol: f64,
    /// Composition-weighted average carbide formation free energy at 1073 K `[kJ/mol C]`.
    pub mean_carbide_dg_1073k_kj_mol: f64,
    /// Carburization risk tier under flowing `CH4` at 1073 K (`metallic_stable`,
    /// `surface_carbide_likely`, or `bulk_carburization_risk`).
    pub carburization_tier: String,
}

/// Metallic atomic radius `[Angstrom]` (Senkov/Miracle/Takeuchi compilation).
pub fn metallic_radius_ang(sym: &str) -> Option<f64> {
    match sym {
        "Ti" => Some(1.462), "Zr" => Some(1.603), "Hf" => Some(1.578), "Sc" => Some(1.641),
        "V" => Some(1.316),  "Nb" => Some(1.429), "Ta" => Some(1.430),
        "Cr" => Some(1.249), "Mo" => Some(1.363), "W" => Some(1.367),
        "Mn" => Some(1.350), "Re" => Some(1.375),
        "Fe" => Some(1.241), "Ru" => Some(1.338), "Os" => Some(1.352),
        "Co" => Some(1.251), "Rh" => Some(1.345), "Ir" => Some(1.357),
        "Ni" => Some(1.246), "Pd" => Some(1.375), "Pt" => Some(1.387),
        "Cu" => Some(1.278), "Ag" => Some(1.445), "Au" => Some(1.442),
        "Al" => Some(1.432), "Si" => Some(1.153), "Ge" => Some(1.240),
        "Ga" => Some(1.392), "In" => Some(1.659), "Sn" => Some(1.620),
        "Bi" => Some(1.700), "Pb" => Some(1.750), "Zn" => Some(1.395),
        "Mg" => Some(1.601), "B" => Some(0.820),  "C" => Some(0.770),
        "N" => Some(0.750),  "P" => Some(1.060),
        _ => None,
    }
}

/// Valence electron concentration `VEC` for element `sym` (Guo et al., 2011).
pub fn element_vec(sym: &str) -> Option<f64> {
    match sym {
        "Sc" | "Y" | "La" | "Al" | "Ga" | "In" | "B" => Some(3.0),
        "Ti" | "Zr" | "Hf" | "Si" | "Ge" | "Sn" | "Pb" | "C" => Some(4.0),
        "V" | "Nb" | "Ta" | "Bi" | "Sb" | "N" | "P" => Some(5.0),
        "Cr" | "Mo" | "W" => Some(6.0),
        "Mn" | "Re" => Some(7.0),
        "Fe" | "Ru" | "Os" => Some(8.0),
        "Co" | "Rh" | "Ir" => Some(9.0),
        "Ni" | "Pd" | "Pt" => Some(10.0),
        "Cu" | "Ag" | "Au" => Some(11.0),
        "Zn" | "Cd" => Some(12.0),
        "Mg" => Some(2.0),
        _ => None,
    }
}

/// Standard Gibbs free energy of metal-carbide formation `ΔG_f°` per mol C at `1073 K` `[kJ/mol C]`
/// (Barin / JANAF / Ellingham tables; negative = carbide thermodynamically favored vs. graphite).
pub fn carbide_dg_1073k_kj_mol(sym: &str) -> f64 {
    match sym {
        "Hf" => -195.0,
        "Zr" => -185.0,
        "Ti" => -170.0,
        "Ta" => -140.0,
        "Nb" => -135.0,
        "Sc" | "Y" | "La" => -120.0,
        "V" => -95.0,
        "Cr" => -82.0,
        "Si" => -62.0,
        "Mo" => -44.0,
        "W" => -36.0,
        "Mn" => -24.0,
        "Al" => -52.0,
        "Fe" => 5.0,
        "Co" => 12.0,
        "Ni" => 20.0,
        "Re" => 25.0,
        "Ru" | "Rh" | "Pd" | "Ir" | "Pt" | "Os" | "Cu" | "Ag" | "Au" => 40.0,
        _ => 15.0,
    }
}

/// Symmetric Miedema binary liquid enthalpy of mixing `ΔH_mix(A, B)` `[kJ/mol]`
/// (Takeuchi & Inoue, *Mater. Trans.* 46(12), 2817–2829, 2005).
pub fn miedema_binary_dh_kj_mol(a: &str, b: &str) -> f64 {
    if a == b {
        return 0.0;
    }
    let (x, y) = if a < b { (a, b) } else { (b, a) };
    match (x, y) {
        // 3d-3d transition metals
        ("Co", "Fe") => -1.0,  ("Fe", "Ni") => -2.0,  ("Co", "Ni") => 0.0,
        ("Cu", "Fe") => 13.0,  ("Co", "Cu") => 6.0,   ("Cu", "Ni") => 4.0,
        ("Cr", "Fe") => -1.0,  ("Co", "Cr") => -4.0,  ("Cr", "Ni") => -7.0,  ("Cr", "Cu") => 12.0,
        ("Fe", "Mn") => 0.0,   ("Co", "Mn") => -5.0,  ("Mn", "Ni") => -8.0,  ("Cu", "Mn") => 4.0,
        ("Cr", "Mn") => 2.0,
        ("Fe", "V") => -7.0,   ("Co", "V") => -14.0,  ("Ni", "V") => -18.0,  ("Cu", "V") => 5.0,
        ("Cr", "V") => -2.0,   ("Mn", "V") => -1.0,
        ("Fe", "Ti") => -17.0, ("Co", "Ti") => -28.0, ("Ni", "Ti") => -35.0, ("Cu", "Ti") => -9.0,
        ("Cr", "Ti") => -7.0,  ("Mn", "Ti") => -8.0,  ("Ti", "V") => -2.0,

        // Refractory BCC metals (Nb, Ta, Mo, W, Re) with 3d & each other
        ("Fe", "Nb") => -16.0, ("Co", "Nb") => -25.0, ("Nb", "Ni") => -30.0, ("Cu", "Nb") => 3.0,
        ("Cr", "Nb") => -7.0,  ("Mn", "Nb") => -4.0,  ("Nb", "V") => -1.0,   ("Nb", "Ti") => 2.0,
        ("Fe", "Ta") => -15.0, ("Co", "Ta") => -24.0, ("Ni", "Ta") => -29.0, ("Cu", "Ta") => 2.0,
        ("Cr", "Ta") => -7.0,  ("Mn", "Ta") => -4.0,  ("Ta", "V") => -1.0,   ("Ta", "Ti") => 1.0,
        ("Nb", "Ta") => 0.0,
        ("Fe", "Mo") => -2.0,  ("Co", "Mo") => -5.0,  ("Mo", "Ni") => -7.0,  ("Cu", "Mo") => 19.0,
        ("Cr", "Mo") => 0.0,   ("Mn", "Mo") => 5.0,   ("Mo", "V") => 0.0,    ("Mo", "Ti") => -4.0,
        ("Mo", "Nb") => -6.0,  ("Mo", "Ta") => -5.0,
        ("Fe", "W") => 0.0,    ("Co", "W") => -1.0,   ("Ni", "W") => -3.0,   ("Cu", "W") => 22.0,
        ("Cr", "W") => 1.0,    ("Mn", "W") => 6.0,    ("V", "W") => -1.0,    ("Ti", "W") => -6.0,
        ("Nb", "W") => -8.0,   ("Ta", "W") => -7.0,   ("Mo", "W") => 0.0,
        ("Fe", "Re") => 0.0,   ("Co", "Re") => 2.0,   ("Ni", "Re") => 2.0,   ("Cu", "Re") => 18.0,
        ("Cr", "Re") => -4.0,  ("Mn", "Re") => 1.0,   ("Re", "V") => -11.0,  ("Re", "Ti") => -22.0,
        ("Nb", "Re") => -26.0, ("Re", "Ta") => -24.0, ("Mo", "Re") => -7.0,  ("Re", "W") => -4.0,

        // PGMs (Ru, Rh, Pd, Ir, Pt) & coinage (Ag, Au)
        ("Fe", "Ru") => -5.0,  ("Co", "Ru") => -1.0,  ("Ni", "Ru") => 0.0,   ("Cu", "Ru") => 7.0,
        ("Cr", "Ru") => -12.0, ("Mn", "Ru") => -11.0, ("Ru", "V") => -21.0,  ("Ru", "Ti") => -42.0,
        ("Nb", "Ru") => -32.0, ("Ru", "Ta") => -30.0, ("Mo", "Ru") => -14.0, ("Ru", "W") => -10.0,
        ("Re", "Ru") => -1.0,
        ("Fe", "Rh") => -5.0,  ("Co", "Rh") => -2.0,  ("Ni", "Rh") => -1.0,  ("Cu", "Rh") => -2.0,
        ("Cr", "Rh") => -13.0, ("Mn", "Rh") => -16.0, ("Rh", "V") => -26.0,  ("Rh", "Ti") => -47.0,
        ("Nb", "Rh") => -45.0, ("Rh", "Ta") => -45.0, ("Mo", "Rh") => -15.0, ("Rh", "W") => -9.0,
        ("Re", "Rh") => 1.0,   ("Rh", "Ru") => 1.0,
        ("Fe", "Pd") => -4.0,  ("Co", "Pd") => -1.0,  ("Ni", "Pd") => 0.0,   ("Cu", "Pd") => -14.0,
        ("Cr", "Pd") => -15.0, ("Mn", "Pd") => -23.0, ("Pd", "V") => -35.0,  ("Pd", "Ti") => -65.0,
        ("Nb", "Pd") => -53.0, ("Pd", "Ta") => -52.0, ("Mo", "Pd") => -15.0, ("Pd", "W") => -6.0,
        ("Pd", "Re") => 6.0,   ("Pd", "Ru") => 6.0,   ("Pd", "Rh") => 2.0,
        ("Fe", "Ir") => -9.0,  ("Co", "Ir") => -4.0,  ("Ir", "Ni") => -2.0,  ("Cu", "Ir") => 0.0,
        ("Cr", "Ir") => -19.0, ("Ir", "Mn") => -20.0, ("Ir", "V") => -33.0,  ("Ir", "Ti") => -58.0,
        ("Ir", "Nb") => -53.0, ("Ir", "Ta") => -52.0, ("Ir", "Mo") => -22.0, ("Ir", "W") => -16.0,
        ("Ir", "Re") => -3.0,  ("Ir", "Ru") => -1.0,  ("Ir", "Rh") => 0.0,   ("Ir", "Pd") => 6.0,
        ("Fe", "Pt") => -13.0, ("Co", "Pt") => -7.0,  ("Ni", "Pt") => -5.0,  ("Cu", "Pt") => -12.0,
        ("Cr", "Pt") => -23.0, ("Mn", "Pt") => -28.0, ("Pt", "V") => -44.0,  ("Pt", "Ti") => -74.0,
        ("Nb", "Pt") => -67.0, ("Pt", "Ta") => -66.0, ("Mo", "Pt") => -28.0, ("Pt", "W") => -20.0,
        ("Pt", "Re") => -4.0,  ("Pt", "Ru") => -1.0,  ("Pt", "Rh") => -2.0,  ("Pd", "Pt") => 2.0,
        ("Ir", "Pt") => 0.0,
        ("Ag", "Cu") => 2.0,   ("Ag", "Pd") => -7.0,  ("Ag", "Ir") => 16.0,  ("Ag", "Ni") => 15.0,
        ("Ag", "Fe") => 28.0,  ("Ag", "Co") => 19.0,  ("Ag", "Pt") => -1.0,  ("Ag", "Au") => -6.0,
        ("Au", "Cu") => -9.0,  ("Au", "Ni") => 7.0,   ("Au", "Fe") => 8.0,   ("Au", "Co") => 7.0,
        ("Au", "Pd") => 0.0,   ("Au", "Pt") => 4.0,

        // Metalloids (Si, Al, B) — strong intermetallic/silicide/aluminide formers
        ("Fe", "Si") => -35.0, ("Co", "Si") => -38.0, ("Ni", "Si") => -40.0, ("Cu", "Si") => -19.0,
        ("Cr", "Si") => -37.0, ("Mn", "Si") => -45.0, ("Si", "V") => -48.0,  ("Si", "Ti") => -66.0,
        ("Nb", "Si") => -56.0, ("Si", "Ta") => -56.0, ("Mo", "Si") => -35.0, ("Si", "W") => -31.0,
        ("Re", "Si") => -30.0, ("Ru", "Si") => -46.0, ("Rh", "Si") => -54.0, ("Pd", "Si") => -55.0,
        ("Ir", "Si") => -51.0, ("Pt", "Si") => -53.0,
        ("Al", "Fe") => -11.0, ("Al", "Co") => -19.0, ("Al", "Ni") => -22.0, ("Al", "Cu") => -1.0,
        ("Al", "Cr") => -10.0, ("Al", "Mn") => -19.0, ("Al", "V") => -16.0,  ("Al", "Ti") => -30.0,
        ("Al", "Nb") => -18.0, ("Al", "Ta") => -19.0, ("Al", "Mo") => -5.0,  ("Al", "W") => -2.0,
        ("Al", "Re") => -9.0,  ("Al", "Ru") => -21.0, ("Al", "Pt") => -44.0, ("Al", "Pd") => -46.0,
        ("B", "Fe") => -26.0,  ("B", "Co") => -24.0,  ("B", "Ni") => -24.0,  ("B", "Cr") => -31.0,
        ("B", "Mo") => -34.0,  ("B", "W") => -31.0,   ("B", "V") => -42.0,   ("B", "Ti") => -58.0,
        ("B", "Nb") => -54.0,  ("B", "Ta") => -54.0,  ("B", "Re") => -26.0,  ("B", "Ru") => -24.0,

        // Conservative Miedema estimate fallback when pair is unlisted
        _ => 0.0,
    }
}

/// Evaluate Hume-Rothery / Miedema solid-solution synthesizability and `CH4` carburization
/// risk for an alloy specified by `(element_symbol, atomic_fraction)` pairs.
pub fn evaluate_alloy_synthesizability(
    composition: &[(&str, f64)],
) -> Option<AlloySynthesizabilityReport> {
    let valid: Vec<(&str, f64, f64, f64, f64)> = composition
        .iter()
        .filter(|&&(_, c)| c.is_finite() && c > 0.0)
        .filter_map(|&(sym, c)| {
            let r = metallic_radius_ang(sym)?;
            let v = element_vec(sym).unwrap_or(8.0);
            let tm = melting_point_k(sym).unwrap_or(1800.0);
            Some((sym, c, r, v, tm))
        })
        .collect();
    if valid.is_empty() {
        return None;
    }
    let c_tot: f64 = valid.iter().map(|x| x.1).sum();
    if c_tot <= 0.0 {
        return None;
    }
    let norm: Vec<(&str, f64, f64, f64, f64)> = valid
        .into_iter()
        .map(|(s, c, r, v, tm)| (s, c / c_tot, r, v, tm))
        .collect();

    let r_bar: f64 = norm.iter().map(|x| x.1 * x.2).sum();
    let delta_var: f64 = norm
        .iter()
        .map(|x| x.1 * (1.0 - x.2 / r_bar).powi(2))
        .sum();
    let delta_pct = 100.0 * delta_var.sqrt();

    let vec: f64 = norm.iter().map(|x| x.1 * x.3).sum();
    let t_melt_k: f64 = norm.iter().map(|x| x.1 * x.4).sum();
    let ds_mix_j_mol_k: f64 = -R_GAS_J_MOL_K
        * norm
            .iter()
            .filter(|x| x.1 > 0.0)
            .map(|x| x.1 * x.1.ln())
            .sum::<f64>();

    let mut dh_mix_kj_mol = 0.0_f64;
    for i in 0..norm.len() {
        for j in (i + 1)..norm.len() {
            dh_mix_kj_mol +=
                4.0 * norm[i].1 * norm[j].1 * miedema_binary_dh_kj_mol(norm[i].0, norm[j].0);
        }
    }
    let omega = if norm.len() == 1 {
        999.0
    } else if dh_mix_kj_mol.abs() < 1e-6 {
        999.0
    } else {
        (t_melt_k * ds_mix_j_mol_k / (1000.0 * dh_mix_kj_mol.abs())).min(999.0)
    };

    let solid_solution_verdict = if norm.len() == 1 {
        "pure_element"
    } else if delta_pct > 6.6 || dh_mix_kj_mol < -11.6 {
        "intermetallic_or_silicide_risk"
    } else if omega >= 1.1 && dh_mix_kj_mol <= 3.2 {
        "single_phase_solid_solution"
    } else if omega >= 1.1 && dh_mix_kj_mol > 3.2 {
        "entropy_stabilized_segregation_risk"
    } else {
        "phase_separation_risk"
    };

    let min_carbide_dg = norm
        .iter()
        .map(|x| carbide_dg_1073k_kj_mol(x.0))
        .fold(f64::INFINITY, f64::min);
    let mean_carbide_dg: f64 = norm
        .iter()
        .map(|x| x.1 * carbide_dg_1073k_kj_mol(x.0))
        .sum();
    let strong_carbide_frac: f64 = norm
        .iter()
        .filter(|x| carbide_dg_1073k_kj_mol(x.0) <= -80.0)
        .map(|x| x.1)
        .sum();
    let carburization_tier = if mean_carbide_dg <= -50.0 || strong_carbide_frac >= 0.45 {
        "bulk_carburization_risk"
    } else if min_carbide_dg <= -20.0 || mean_carbide_dg <= -5.0 {
        "surface_carbide_likely"
    } else {
        "metallic_stable"
    };

    Some(AlloySynthesizabilityReport {
        delta_pct,
        dh_mix_kj_mol,
        ds_mix_j_mol_k,
        t_melt_k,
        omega,
        vec,
        solid_solution_verdict: solid_solution_verdict.to_owned(),
        min_carbide_dg_1073k_kj_mol: min_carbide_dg,
        mean_carbide_dg_1073k_kj_mol: mean_carbide_dg,
        carburization_tier: carburization_tier.to_owned(),
    })
}

/// Convenience wrapper for an equiatomic alloy (or dilute 1 at% SAA when `material_class == "SAA"`).
pub fn evaluate_candidate_synthesizability(
    material_class: &str,
    elements: &[&str],
) -> Option<AlloySynthesizabilityReport> {
    if !matches!(
        material_class,
        "SolidCatalyst" | "HEA" | "SAA" | "SupportedNanoparticle"
    ) || elements.is_empty()
    {
        return None;
    }
    if material_class == "SAA" && elements.len() >= 2 {
        return evaluate_alloy_synthesizability(&[(elements[0], 0.01), (elements[1], 0.99)]);
    }
    let frac = 1.0 / (elements.len() as f64);
    let pairs: Vec<(&str, f64)> = elements.iter().map(|&e| (e, frac)).collect();
    evaluate_alloy_synthesizability(&pairs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_published_lab_synthesis_plan_miedema_anchors() {
        let ru_fe = evaluate_candidate_synthesizability("SAA", &["Ru", "Fe"]).unwrap();
        assert!((ru_fe.dh_mix_kj_mol - (-0.198)).abs() < 0.02);
        assert_eq!(ru_fe.solid_solution_verdict, "single_phase_solid_solution");
        assert_eq!(ru_fe.carburization_tier, "metallic_stable");

        let fe_co_ni_cu =
            evaluate_candidate_synthesizability("HEA", &["Fe", "Co", "Ni", "Cu"]).unwrap();
        assert!((fe_co_ni_cu.dh_mix_kj_mol - 5.0).abs() < 1e-6);
        assert!(fe_co_ni_cu.omega > 3.5);
        assert_eq!(
            fe_co_ni_cu.solid_solution_verdict,
            "entropy_stabilized_segregation_risk"
        );
        assert_eq!(fe_co_ni_cu.carburization_tier, "metallic_stable");

        let ni_mo_w_si =
            evaluate_candidate_synthesizability("HEA", &["Ni", "Mo", "W", "Si"]).unwrap();
        assert!((ni_mo_w_si.dh_mix_kj_mol - (-29.0)).abs() < 1e-6);
        assert!(ni_mo_w_si.delta_pct > 6.6);
        assert_eq!(
            ni_mo_w_si.solid_solution_verdict,
            "intermetallic_or_silicide_risk"
        );

        let nb_mn_v = evaluate_candidate_synthesizability("SolidCatalyst", &["Nb", "Mn", "V"]).unwrap();
        assert_eq!(nb_mn_v.carburization_tier, "bulk_carburization_risk");
    }
}
