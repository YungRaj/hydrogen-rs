//! Readable data shapes shared by mode-specific reactor implementations.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PBRPelletEffectivenessMetrics {
    pub effectiveness_factor: f64,
    pub thiele_modulus: f64,
    pub external_damkohler: f64,
    pub pore_diffusion_m2_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PBRErgunDiagnosticsSummary {
    pub delta_p_bar: f64,
    pub superficial_velocity_m_s: f64,
    pub reynolds_particle: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MMBCRHydrodynamicsResult {
    pub bubble_diameter_mm: f64,
    pub rise_velocity_m_s: f64,
    pub gas_holdup_fraction: f64,
    pub interfacial_area_m2_m3: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KuniiLevenspielExchangeMetrics {
    pub u_mf_m_s: f64,
    pub bubble_fraction: f64,
    pub k_be_1_s: f64,
    pub bypass_fraction: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolidsScorecard {
    pub n_candidates: usize,
    pub mean_conversion: f64,
    pub max_conversion: f64,
    pub mean_h2_selectivity: f64,
}
