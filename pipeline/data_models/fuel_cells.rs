//! Explicit records crossing cathode, PEMFC, stack, and reporting boundaries.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PourbaixStabilityRecord {
    #[serde(rename = "pourbaix_dissolution_onset_V")]
    pub pourbaix_dissolution_onset_v: f64,
    #[serde(rename = "pourbaix_dissolution_margin_V")]
    pub pourbaix_dissolution_margin_v: f64,
    pub pourbaix_acid_stable: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrandCanonicalORRRecord {
    #[serde(rename = "pourbaix_dissolution_onset_V")]
    pub pourbaix_dissolution_onset_v: f64,
    #[serde(rename = "pourbaix_dissolution_margin_V")]
    pub pourbaix_dissolution_margin_v: f64,
    pub pourbaix_acid_stable: bool,
    #[serde(rename = "dG_OH_gc_eV")]
    pub dg_oh_gc_ev: f64,
    #[serde(rename = "dG_O_gc_eV")]
    pub dg_o_gc_ev: f64,
    #[serde(rename = "dG_OOH_gc_eV")]
    pub dg_ooh_gc_ev: f64,
    #[serde(rename = "orr_overpotential_gc_V")]
    pub orr_overpotential_gc_v: f64,
    #[serde(rename = "limiting_potential_gc_V")]
    pub limiting_potential_gc_v: f64,
    pub rate_determining_step_gc: String,
}
