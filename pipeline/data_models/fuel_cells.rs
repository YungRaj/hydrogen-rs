//! Explicit records crossing cathode, PEMFC, stack, and reporting boundaries.

use serde::{Deserialize, Serialize};

/// Acidic Pourbaix dissolution stability metrics for an ORR electrocatalyst.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PourbaixStabilityRecord {
    /// Electrochemical dissolution onset potential versus RHE (`[V]`).
    #[serde(rename = "pourbaix_dissolution_onset_V")]
    pub pourbaix_dissolution_onset_v: f64,
    /// Stability margin relative to the 0.80 V operating threshold (`[V]`).
    #[serde(rename = "pourbaix_dissolution_margin_V")]
    pub pourbaix_dissolution_margin_v: f64,
    /// Whether the catalyst remains stable under acidic ORR conditions (`margin >= 0`).
    pub pourbaix_acid_stable: bool,
}

/// Grand-canonical oxygen reduction reaction (ORR) and Pourbaix stability metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrandCanonicalORRRecord {
    /// Electrochemical dissolution onset potential versus RHE (`[V]`).
    #[serde(rename = "pourbaix_dissolution_onset_V")]
    pub pourbaix_dissolution_onset_v: f64,
    /// Stability margin relative to the 0.80 V operating threshold (`[V]`).
    #[serde(rename = "pourbaix_dissolution_margin_V")]
    pub pourbaix_dissolution_margin_v: f64,
    /// Whether the catalyst remains stable under acidic ORR conditions (`margin >= 0`).
    pub pourbaix_acid_stable: bool,
    /// Grand-canonical `*OH` adsorption free energy (`[eV]`).
    #[serde(rename = "dG_OH_gc_eV")]
    pub dg_oh_gc_ev: f64,
    /// Grand-canonical `*O` adsorption free energy (`[eV]`).
    #[serde(rename = "dG_O_gc_eV")]
    pub dg_o_gc_ev: f64,
    /// Grand-canonical `*OOH` adsorption free energy (`[eV]`).
    #[serde(rename = "dG_OOH_gc_eV")]
    pub dg_ooh_gc_ev: f64,
    /// Grand-canonical theoretical ORR overpotential (`[V]`).
    #[serde(rename = "orr_overpotential_gc_V")]
    pub orr_overpotential_gc_v: f64,
    /// Grand-canonical limiting potential versus RHE (`[V]`).
    #[serde(rename = "limiting_potential_gc_V")]
    pub limiting_potential_gc_v: f64,
    /// Label of the thermodynamic rate-determining step under grand-canonical conditions.
    pub rate_determining_step_gc: String,
}
