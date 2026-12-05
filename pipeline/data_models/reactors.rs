//! Readable data shapes shared by mode-specific reactor implementations.

use serde::{Deserialize, Serialize};

/// Internal and external diffusion-effectiveness metrics for a packed-bed catalyst pellet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PBRPelletEffectivenessMetrics {
    /// Combined internal and external catalyst effectiveness factor.
    pub effectiveness_factor: f64,
    /// Dimensionless Thiele modulus characterizing pore-diffusion limitation.
    pub thiele_modulus: f64,
    /// External mass-transfer Damkohler number.
    pub external_damkohler: f64,
    /// Effective pore diffusivity in `[m^2/s]`.
    pub pore_diffusion_m2_s: f64,
}

/// Ergun equation pressure-drop and flow diagnostics for a packed-bed reactor (PBR).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PBRErgunDiagnosticsSummary {
    /// Bed pressure drop in `[bar]`.
    pub delta_p_bar: f64,
    /// Superficial gas velocity in `[m/s]`.
    pub superficial_velocity_m_s: f64,
    /// Particle Reynolds number based on pellet diameter.
    pub reynolds_particle: f64,
}

/// Hydrodynamic metrics for a Molten Metal Bubble Column Reactor (MMBCR).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MMBCRHydrodynamicsResult {
    /// Mean gas bubble diameter in `[mm]`.
    pub bubble_diameter_mm: f64,
    /// Terminal bubble rise velocity in `[m/s]`.
    pub rise_velocity_m_s: f64,
    /// Volumetric gas holdup fraction in the column.
    pub gas_holdup_fraction: f64,
    /// Gas-liquid interfacial area per unit volume in `[m^2/m^3]`.
    pub interfacial_area_m2_m3: f64,
}

/// Kunii-Levenspiel bubbling fluidized-bed phase-exchange metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KuniiLevenspielExchangeMetrics {
    /// Minimum fluidization superficial velocity in `[m/s]`.
    pub u_mf_m_s: f64,
    /// Volume fraction of the bed occupied by bubbles.
    pub bubble_fraction: f64,
    /// Bubble-to-emulsion mass-transfer coefficient in `[1/s]`.
    pub k_be_1_s: f64,
    /// Fraction of gas bypassing the emulsion phase.
    pub bypass_fraction: f64,
}

/// Aggregate performance scorecard across solid-catalyst reactor candidates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolidsScorecard {
    /// Number of evaluated solid-catalyst candidates.
    pub n_candidates: usize,
    /// Mean reactant conversion across candidates.
    pub mean_conversion: f64,
    /// Maximum reactant conversion observed across candidates.
    pub max_conversion: f64,
    /// Mean hydrogen selectivity across candidates.
    pub mean_h2_selectivity: f64,
}
