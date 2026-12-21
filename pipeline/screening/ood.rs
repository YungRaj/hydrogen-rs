//! Out-of-Distribution (OOD) detection and confidence scoring for GNN screening.

/// Prior model confidence score in `[0.0, 1.0]` for a catalyst `material_class`.
pub fn class_confidence(material_class: &str) -> f64 {
    match material_class {
        "SolidCatalyst" | "SupportedNanoparticle" => 0.95,
        "HEA" | "SAA" => 0.85,
        "Spinel" => 0.60,
        "Perovskite" | "MAXPhase" => 0.55,
        "MXene" => 0.50,
        "MoltenMetal" => 0.45,
        "SAC" => 0.40,
        "DAC" => 0.35,
        "MOF" | "MetalHydride" => 0.20,
        "COF" | "MetalFreeCarbon" => 0.15,
        _ => 0.10,
    }
}

const TIER1_ELEMENTS: &[&str] = &[
    "H", "C", "N", "O", "P", "S", "Pt", "Pd", "Ni", "Cu", "Au", "Ag", "Rh", "Ir", "Ru", "Co", "Fe",
    "Mn", "Mo", "W", "Re", "Ti", "Zr", "V", "Cr", "Nb", "Ta", "Hf", "Os", "Zn", "Al", "Si", "Ga",
    "Ge", "Sn", "Sb", "In", "Bi", "Sc", "Y",
];

const TIER2_ELEMENTS: &[&str] = &[
    "La", "Ce", "Pr", "Nd", "Sm", "Ca", "Sr", "Ba", "Mg", "Li", "Na", "K", "Pb", "Te", "Se", "Cd",
    "Rb", "Cs", "Eu", "Gd", "Dy", "Er", "Yb",
];

/// Element-level training-set coverage score (`1.0` for tier-1, `0.6` for tier-2, `0.1` otherwise).
pub fn element_coverage(symbol: &str) -> f64 {
    if TIER1_ELEMENTS.contains(&symbol) {
        1.0
    } else if TIER2_ELEMENTS.contains(&symbol) {
        0.6
    } else {
        0.1
    }
}

/// Geometric mean of element coverage scores across unique `elements`, ignoring `"None"`/`"none"`/`""`.
pub fn element_coverage_score(elements: &[&str]) -> f64 {
    let mut sum_ln = 0.0_f64;
    let mut seen: Vec<&str> = Vec::with_capacity(elements.len());
    for &el in elements {
        if matches!(el, "None" | "none" | "") || seen.contains(&el) {
            continue;
        }
        seen.push(el);
        sum_ln += (element_coverage(el) + 1e-10).ln();
    }
    if seen.is_empty() {
        return 0.1;
    }
    (sum_ln / (seen.len() as f64)).exp()
}

/// Combined OOD model confidence in `[0.0, 1.0]` weighted across `material_class` and `elements`.
pub fn compute_model_confidence(material_class: &str, elements: &[&str]) -> f64 {
    let cls_conf = class_confidence(material_class);
    let elem_conf = element_coverage_score(elements);
    (0.65 * cls_conf + 0.35 * elem_conf).clamp(0.0, 1.0)
}

/// Convert a confidence score in `[0.0, 1.0]` into an additive penalty `1.0 - confidence`.
pub fn confidence_penalty(confidence: f64) -> f64 {
    1.0 - confidence
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ood_confidence_ordering() {
        let solid_ni = compute_model_confidence("SolidCatalyst", &["Ni", "Al"]);
        let mof_la = compute_model_confidence("MOF", &["La", "N"]);
        assert!(solid_ni > 0.9);
        assert!(mof_la < 0.45);
        assert!(element_coverage("C") == 1.0 && element_coverage("N") == 1.0 && element_coverage("H") == 1.0);
        assert!((confidence_penalty(0.8) - 0.2).abs() < 1e-12);
    }
}
