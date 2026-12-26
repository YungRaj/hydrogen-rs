//! PEMFC cathode membrane & catalyst screening registry.

use crate::fuel_cell::pemfc::{simulate_pemfc, tafel_slope_by_class, PEMFCConfig, PEMFCError, PEMFCResult};
use serde::{Deserialize, Serialize};

/// Proton-exchange membrane specification for PEMFC cathode screening.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MembraneSpec {
    /// Commercial or standard membrane identifier.
    pub name: &'static str,
    /// Membrane thickness `[um]`.
    pub thickness_um: f64,
    /// Proton conductivity `[S/cm]`.
    pub conductivity_s_cm: f64,
    /// Estimated membrane areal cost `[USD/cm^2]`.
    pub cost_usd_cm2: f64,
}

/// Registered baseline proton-exchange membranes evaluated during cathode screening.
pub const MEMBRANE_TYPES: &[MembraneSpec] = &[
    MembraneSpec { name: "Nafion_211", thickness_um: 25.4, conductivity_s_cm: 0.10, cost_usd_cm2: 0.020 },
    MembraneSpec { name: "Nafion_212", thickness_um: 50.8, conductivity_s_cm: 0.10, cost_usd_cm2: 0.025 },
    MembraneSpec { name: "Nafion_115", thickness_um: 127.0, conductivity_s_cm: 0.10, cost_usd_cm2: 0.045 },
    MembraneSpec { name: "Aquivion_E87", thickness_um: 30.0, conductivity_s_cm: 0.14, cost_usd_cm2: 0.025 },
];

/// Simulate `cathode_name` with ORR overpotential `orr_eta_v` `[V]` across all `MEMBRANE_TYPES`.
pub fn screen_cathode_across_membranes(
    cathode_name: &str,
    orr_eta_v: f64,
    material_class: &str,
) -> Result<Vec<PEMFCResult>, PEMFCError> {
    let tafel = tafel_slope_by_class(material_class);
    let pgm_loading = match material_class {
        "SAC" | "DAC" | "MOF" | "COF" | "MetalFreeCarbon" | "Perovskite" | "Spinel"
        | "MAXPhase" | "MXene" | "MoltenMetal" | "MetalHydride" => 0.0,
        "SolidCatalyst" | "HEA" | "SAA" => 0.1,
        _ => 0.1,
    };
    let mut results = Vec::with_capacity(MEMBRANE_TYPES.len());
    for mem in MEMBRANE_TYPES {
        let cfg = PEMFCConfig {
            cathode_catalyst: cathode_name.to_owned(),
            cathode_loading_mg_cm2: pgm_loading,
            membrane_name: mem.name.to_owned(),
            membrane_thickness_m: mem.thickness_um * 1e-6,
            membrane_conductivity_s_m: mem.conductivity_s_cm * 100.0,
            orr_overpotential_v: orr_eta_v,
            orr_tafel_slope_mv_dec: tafel,
            ..Default::default()
        };
        results.push(simulate_pemfc(&cfg)?);
    }
    Ok(results)
}

/// Acidic PEMFC cathode Pourbaix dissolution stability assessment (`pH = 0, U = 0.90 V vs RHE`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrrPourbaixAssessment {
    /// Lowest standard aqueous dissolution potential `E°(M/M^{n+})` `[V vs SHE]` among metals.
    pub min_dissolution_v: f64,
    /// Mean standard aqueous dissolution potential `[V vs SHE]` across constituent metals.
    pub mean_dissolution_v: f64,
    /// Whether the cathode is considered viable against rapid acidic leaching at `0.90 V vs RHE`.
    pub acid_stable: bool,
    /// Stability classification (`noble_acid_stable`, `pt_skin_protected_alloy`,
    /// `m_nx_carbon_stabilized`, `oxide_passivated`, or `acid_unstable_leaches`).
    pub stability_tier: String,
}

/// Standard aqueous dissolution potential `E°(M -> M^{n+} + n e-)` `[V vs SHE]` at `pH = 0`.
pub fn standard_dissolution_potential_v(sym: &str) -> Option<f64> {
    match sym {
        "Au" => Some(1.50),
        "Pt" => Some(1.18),
        "Ir" => Some(1.16),
        "Pd" => Some(0.95),
        "Hg" => Some(0.85),
        "Ag" => Some(0.80),
        "Rh" => Some(0.76),
        "Os" => Some(0.85), // Note: forms volatile OsO4 above ~0.85 V in acid
        "Se" => Some(0.74),
        "Te" => Some(0.59),
        "Ru" => Some(0.46),
        "Cu" => Some(0.34),
        "Bi" => Some(0.31),
        "Re" => Some(0.30),
        "As" => Some(0.24),
        "Sb" => Some(0.21),
        "Ge" => Some(0.12),
        "W" => Some(-0.09),
        "Pb" => Some(-0.13),
        "Sn" => Some(-0.14),
        "Mo" => Some(-0.20),
        "Ni" => Some(-0.26),
        "Co" => Some(-0.28),
        "In" => Some(-0.34),
        "Tl" => Some(-0.34),
        "Cd" => Some(-0.40),
        "Fe" => Some(-0.44),
        "Ga" => Some(-0.53),
        "Ta" => Some(-0.60),
        "Cr" => Some(-0.74),
        "Zn" => Some(-0.76),
        "Si" => Some(-0.86),
        "Nb" => Some(-1.10),
        "V" => Some(-1.18),
        "Mn" => Some(-1.18),
        "Zr" => Some(-1.45),
        "Hf" => Some(-1.55),
        "Ti" => Some(-1.63),
        "Al" => Some(-1.66),
        "Be" => Some(-1.85),
        "Sc" => Some(-2.08),
        "Ce" => Some(-2.34),
        "Y" => Some(-2.37),
        "Mg" => Some(-2.37),
        "La" => Some(-2.38),
        "Na" => Some(-2.71),
        "Ca" => Some(-2.87),
        "Sr" => Some(-2.89),
        "Ba" => Some(-2.91),
        "K" => Some(-2.93),
        "Rb" => Some(-2.98),
        "Cs" => Some(-3.03),
        "Li" => Some(-3.04),
        _ => None,
    }
}

/// Assess acidic PEMFC cathode Pourbaix stability (`pH = 0, U = 0.90 V vs RHE`).
pub fn evaluate_orr_pourbaix_stability(
    material_class: &str,
    elements: &[&str],
) -> OrrPourbaixAssessment {
    const NON_METAL_SCAFFOLD: &[&str] = &["C", "N", "O", "H", "F", "B", "P", "S"];
    let potentials: Vec<f64> = elements
        .iter()
        .filter(|e| !NON_METAL_SCAFFOLD.contains(e))
        .map(|e| standard_dissolution_potential_v(e).unwrap_or(-1.50))
        .collect();
    if potentials.is_empty() {
        return OrrPourbaixAssessment {
            min_dissolution_v: 0.90,
            mean_dissolution_v: 0.90,
            acid_stable: material_class == "MetalFreeCarbon",
            stability_tier: if material_class == "MetalFreeCarbon" {
                "carbon_matrix_stable".to_owned()
            } else {
                "unknown".to_owned()
            },
        };
    }
    let min_v = potentials.iter().copied().fold(f64::INFINITY, f64::min);
    let mean_v = potentials.iter().sum::<f64>() / (potentials.len() as f64);
    let has_pt_group_anchor = elements
        .iter()
        .any(|e| matches!(*e, "Pt" | "Ir" | "Au" | "Pd" | "Rh"));
    let has_volatile_os = elements.contains(&"Os");

    let (acid_stable, tier) = match material_class {
        "SAC" | "DAC" => {
            // M-N4-C / M1M2-N6-C sites are stabilized by pyridinic N coordination up to ~0.9 V,
            // excluding strongly oxophilic/leaching early transition or alkali metals (E° < -1.20 V).
            let ok = min_v >= -1.20 && !has_volatile_os;
            (ok, if ok { "m_nx_carbon_stabilized" } else { "acid_unstable_leaches" })
        }
        "MetalFreeCarbon" => (true, "carbon_matrix_stable"),
        "Spinel" | "Perovskite" => {
            let ok = min_v >= -0.80 && mean_v >= -0.30 && !has_volatile_os;
            (ok, if ok { "oxide_passivated" } else { "acid_unstable_leaches" })
        }
        _ => {
            if min_v >= 0.90 && !has_volatile_os {
                (true, "noble_acid_stable")
            } else if has_pt_group_anchor && mean_v >= 0.25 && min_v >= -0.80 && !has_volatile_os {
                (true, "pt_skin_protected_alloy")
            } else {
                (false, "acid_unstable_leaches")
            }
        }
    };

    OrrPourbaixAssessment {
        min_dissolution_v: min_v,
        mean_dissolution_v: mean_v,
        acid_stable,
        stability_tier: tier.to_owned(),
    }
}
