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
