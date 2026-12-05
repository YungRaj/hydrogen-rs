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
        "Y" => Some((-0.60, 1.22, 1.90)),
        "Zr" => Some((-1.05, 1.33, 1.75)),
        "Nb" => Some((-1.20, 1.60, 1.64)),
        "Mo" => Some((-1.40, 2.16, 1.54)),
        "Ru" => Some((-1.60, 2.20, 1.46)),
        "Rh" => Some((-1.75, 2.28, 1.42)),
        "Pd" => Some((-1.95, 2.20, 1.39)),
        "Ag" => Some((-4.30, 1.93, 1.45)),
        "Hf" => Some((-1.10, 1.30, 1.75)),
        "Ta" => Some((-1.25, 1.50, 1.70)),
        "W" => Some((-1.45, 2.36, 1.62)),
        "Re" => Some((-1.55, 1.90, 1.51)),
        "Os" => Some((-1.70, 2.20, 1.44)),
        "Ir" => Some((-2.10, 2.20, 1.41)),
        "Pt" => Some((-2.25, 2.28, 1.36)),
        "Au" => Some((-3.56, 2.54, 1.36)),
        "Ga" => Some((-3.80, 1.81, 1.22)),
        "In" => Some((-3.90, 1.78, 1.42)),
        "Sn" => Some((-3.60, 1.96, 1.39)),
        "Bi" => Some((-3.70, 2.02, 1.48)),
        "Sb" => Some((-3.40, 2.05, 1.39)),
        "Te" => Some((-3.30, 2.10, 1.38)),
        "Pb" => Some((-3.75, 2.33, 1.46)),
        "Al" => Some((-3.20, 1.61, 1.21)),
        "Mg" => Some((-3.50, 1.31, 1.41)),
        "La" => Some((-0.40, 1.10, 2.07)),
        "Ce" => Some((-0.45, 1.12, 2.04)),
        "Sr" => Some((-3.60, 0.95, 1.95)),
        "Ca" => Some((-3.55, 1.00, 1.76)),
        _ => None,
    }
}
