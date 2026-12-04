//! Out-of-Distribution (OOD) detection and confidence scoring for GNN screening.

pub fn class_confidence(material_class: &str) -> f64 {
    match material_class {
        "SolidCatalyst" => 0.95,
        "HEA" | "SAA" => 0.85,
        "Spinel" => 0.60,
        "Perovskite" | "MAXPhase" => 0.55,
        "MXene" => 0.50,
        "MoltenMetal" => 0.45,
        "SAC" => 0.40,
        "DAC" => 0.35,
        "MOF" | "MetalHydride" => 0.20,
        "COF" | "MetalFreeCarbon" => 0.15,
        _ => 0.30,
    }
}

const TIER1_ELEMENTS: &[&str] = &[
    "Pt", "Pd", "Ni", "Cu", "Au", "Ag", "Rh", "Ir", "Ru", "Co", "Fe", "Mn", "Mo", "W", "Re", "Ti",
    "Zr", "V", "Cr", "Nb", "Ta", "Hf", "Os", "Zn", "Al", "Si", "Ga", "Ge", "Sn", "Sb", "In", "Bi",
    "Sc", "Y",
];

const TIER2_ELEMENTS: &[&str] = &[
    "La", "Ce", "Pr", "Nd", "Sm", "Ca", "Sr", "Ba", "Mg", "Li", "Na", "K", "Pb", "Te", "Se", "Cd",
    "Rb", "Cs", "Eu", "Gd", "Dy", "Er", "Yb",
];

pub fn element_coverage(symbol: &str) -> f64 {
    if TIER1_ELEMENTS.contains(&symbol) {
        1.0
    } else if TIER2_ELEMENTS.contains(&symbol) {
        0.6
    } else {
        0.1
    }
}

pub fn element_coverage_score(elements: &[&str]) -> f64 {
    let mut sum_ln = 0.0_f64;
    let mut count = 0usize;
    for &el in elements {
        if el == "None" {
            continue;
        }
        sum_ln += (element_coverage(el) + 1e-10).ln();
        count += 1;
    }
    if count == 0 {
        return 0.5;
    }
    (sum_ln / (count as f64)).exp()
}

pub fn compute_model_confidence(material_class: &str, elements: &[&str]) -> f64 {
    let cls_conf = class_confidence(material_class);
    let elem_conf = element_coverage_score(elements);
    (0.65 * cls_conf + 0.35 * elem_conf).clamp(0.0, 1.0)
}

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
        assert!(mof_la < 0.4);
        assert!((confidence_penalty(0.8) - 0.2).abs() < 1e-12);
    }
}
