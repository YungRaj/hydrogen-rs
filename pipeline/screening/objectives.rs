//! Explicit multi-objective specifications and element descriptors.

use serde::{Deserialize, Serialize};

/// Specification of a single screening optimization objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectiveSpec {
    /// Machine-readable objective name.
    pub name: &'static str,
    /// Optimization direction (`"minimize"` or `"maximize"`).
    pub direction: &'static str,
    /// Underlying descriptor or formula identifier.
    pub source: &'static str,
    /// Physical unit string (e.g., `"eV"`, `"V"`, `"dimensionless"`).
    pub unit: &'static str,
    /// Whether the objective is predicted by an ML/surrogate model.
    pub model_predicted: bool,
    /// Whether the objective specification has been validated against reference protocols.
    pub validated: bool,
    /// Whether the objective is active in multi-objective ranking.
    pub active: bool,
}

/// Four-objective specification vector for turquoise methane pyrolysis screening.
pub const TURQUOISE_OBJECTIVES: &[ObjectiveSpec] = &[
    ObjectiveSpec {
        name: "activation_barrier_eV",
        direction: "minimize",
        source: "E_act",
        unit: "eV",
        model_predicted: true,
        validated: true,
        active: true,
    },
    ObjectiveSpec {
        name: "coking_susceptibility_eV",
        direction: "minimize",
        source: "-coking_index",
        unit: "eV",
        model_predicted: true,
        validated: true,
        active: true,
    },
    ObjectiveSpec {
        name: "desorption_overbinding_penalty_eV",
        direction: "minimize",
        source: "max(-2*dE_H,-dE_C,0)",
        unit: "eV",
        model_predicted: true,
        validated: true,
        active: true,
    },
    ObjectiveSpec {
        name: "abundance_cost_penalty",
        direction: "minimize",
        source: "-abundance_cost_penalty",
        unit: "dimensionless",
        model_predicted: false,
        validated: true,
        active: true,
    },
];

/// Four-objective specification vector for PEMFC cathode ORR screening.
pub const ORR_OBJECTIVES: &[ObjectiveSpec] = &[
    ObjectiveSpec {
        name: "orr_overpotential_V",
        direction: "minimize",
        source: "orr_overpotential_V",
        unit: "V",
        model_predicted: true,
        validated: true,
        active: true,
    },
    ObjectiveSpec {
        name: "fenton_degradation_risk",
        direction: "minimize",
        source: "-fenton_stability",
        unit: "risk_index",
        model_predicted: false,
        validated: true,
        active: true,
    },
    ObjectiveSpec {
        name: "abundance_cost_penalty",
        direction: "minimize",
        source: "-abundance_cost_penalty",
        unit: "dimensionless",
        model_predicted: false,
        validated: true,
        active: true,
    },
    ObjectiveSpec {
        name: "oxide_overbinding_penalty_eV",
        direction: "minimize",
        source: "binding_strength",
        unit: "eV",
        model_predicted: true,
        validated: true,
        active: true,
    },
];

/// Hammer-Norskov d-band center (eV), Pauling electronegativity, covalent radius (A).
pub fn element_descriptors(symbol: &str) -> Option<(f64, f64, f64)> {
    match symbol {
        "H" => Some((-4.50, 2.20, 0.31)),
        "Li" => Some((-3.90, 0.98, 1.28)),
        "Be" => Some((-3.60, 1.57, 0.96)),
        "B" => Some((-3.10, 2.04, 0.84)),
        "C" => Some((-3.40, 2.55, 0.76)),
        "N" => Some((-3.80, 3.04, 0.71)),
        "O" => Some((-4.20, 3.44, 0.66)),
        "F" => Some((-4.80, 3.98, 0.57)),
        "Na" => Some((-3.95, 0.93, 1.66)),
        "Mg" => Some((-3.50, 1.31, 1.41)),
        "Al" => Some((-3.20, 1.61, 1.21)),
        "Si" => Some((-3.30, 1.90, 1.11)),
        "P" => Some((-3.45, 2.19, 1.07)),
        "S" => Some((-3.60, 2.58, 1.05)),
        "Cl" => Some((-4.40, 3.16, 1.02)),
        "K" => Some((-4.00, 0.82, 2.03)),
        "Ca" => Some((-3.55, 1.00, 1.76)),
        "Sc" => Some((-0.50, 1.36, 1.70)),
        "Ti" => Some((-0.95, 1.54, 1.60)),
        "V" => Some((-1.15, 1.63, 1.53)),
        "Cr" => Some((-1.30, 1.66, 1.39)),
        "Mn" => Some((-1.60, 1.55, 1.39)),
        "Fe" => Some((-1.45, 1.83, 1.32)),
        "Co" => Some((-1.65, 1.88, 1.26)),
        "Ni" => Some((-1.85, 1.91, 1.24)),
        "Cu" => Some((-2.67, 1.90, 1.32)),
        "Zn" => Some((-4.50, 1.65, 1.22)),
        "Ga" => Some((-3.80, 1.81, 1.22)),
        "Ge" => Some((-3.55, 2.01, 1.20)),
        "As" => Some((-3.45, 2.18, 1.19)),
        "Se" => Some((-3.50, 2.55, 1.20)),
        "Br" => Some((-4.30, 2.96, 1.20)),
        "Rb" => Some((-4.05, 0.82, 2.20)),
        "Sr" => Some((-3.60, 0.95, 1.95)),
        "Y" => Some((-0.60, 1.22, 1.90)),
        "Zr" => Some((-1.05, 1.33, 1.75)),
        "Nb" => Some((-1.20, 1.60, 1.64)),
        "Mo" => Some((-1.40, 2.16, 1.54)),
        "Ru" => Some((-1.60, 2.20, 1.46)),
        "Rh" => Some((-1.75, 2.28, 1.42)),
        "Pd" => Some((-1.95, 2.20, 1.39)),
        "Ag" => Some((-4.30, 1.93, 1.45)),
        "Cd" => Some((-4.60, 1.69, 1.44)),
        "In" => Some((-3.90, 1.78, 1.42)),
        "Sn" => Some((-3.60, 1.96, 1.39)),
        "Sb" => Some((-3.40, 2.05, 1.39)),
        "Te" => Some((-3.30, 2.10, 1.38)),
        "I" => Some((-4.20, 2.66, 1.39)),
        "Cs" => Some((-4.10, 0.79, 2.44)),
        "Ba" => Some((-3.65, 0.89, 2.15)),
        "La" => Some((-0.40, 1.10, 2.07)),
        "Ce" => Some((-0.45, 1.12, 2.04)),
        "Pr" => Some((-0.48, 1.13, 2.03)),
        "Nd" => Some((-0.50, 1.14, 2.01)),
        "Sm" => Some((-0.55, 1.17, 1.98)),
        "Eu" => Some((-0.60, 1.20, 1.98)),
        "Gd" => Some((-0.58, 1.20, 1.96)),
        "Dy" => Some((-0.62, 1.22, 1.92)),
        "Er" => Some((-0.65, 1.24, 1.89)),
        "Yb" => Some((-0.70, 1.10, 1.87)),
        "Hf" => Some((-1.10, 1.30, 1.75)),
        "Ta" => Some((-1.25, 1.50, 1.70)),
        "W" => Some((-1.45, 2.36, 1.62)),
        "Re" => Some((-1.55, 1.90, 1.51)),
        "Os" => Some((-1.70, 2.20, 1.44)),
        "Ir" => Some((-2.10, 2.20, 1.41)),
        "Pt" => Some((-2.25, 2.28, 1.36)),
        "Au" => Some((-3.56, 2.54, 1.36)),
        "Tl" => Some((-3.85, 1.62, 1.45)),
        "Pb" => Some((-3.75, 2.33, 1.46)),
        "Bi" => Some((-3.70, 2.02, 1.48)),
        _ => None,
    }
}
