//! Core dependency-free scientific boundary types for the Hydrogen pipeline.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Unique identifier for a catalyst/material candidate.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CandidateId(pub String);

impl CandidateId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CandidateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for CandidateId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<String> for CandidateId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

/// Highest evidence actually supporting a reported scientific value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceLevel {
    Enumerated,
    Surrogate,
    Dft,
    Multiphysics,
    Experimental,
}

impl EvidenceLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Enumerated => "enumerated",
            Self::Surrogate => "surrogate",
            Self::Dft => "dft",
            Self::Multiphysics => "multiphysics",
            Self::Experimental => "experimental",
        }
    }
}

impl fmt::Display for EvidenceLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Explicit convergence state; absence is never interpreted as success.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvergenceStatus {
    NotRun,
    Pending,
    Converged,
    NotConverged,
    Failed,
}

impl ConvergenceStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotRun => "not_run",
            Self::Pending => "pending",
            Self::Converged => "converged",
            Self::NotConverged => "not_converged",
            Self::Failed => "failed",
        }
    }
}

impl fmt::Display for ConvergenceStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution/validation status of a reactor simulation result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReactorStatus {
    Complete,
    Partial,
    Failed,
    ValidationRequired,
    NotApplicable,
}

impl ReactorStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Partial => "partial",
            Self::Failed => "failed",
            Self::ValidationRequired => "validation_required",
            Self::NotApplicable => "not_applicable",
        }
    }
}

impl fmt::Display for ReactorStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical reactor implementation identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReactorTypeName {
    PFR,
    PBR,
    Fluidized,
    MMBCR,
    NTEC,
    Electrochemical,
}

impl ReactorTypeName {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PFR => "PFR",
            Self::PBR => "PBR",
            Self::Fluidized => "Fluidized",
            Self::MMBCR => "MMBCR",
            Self::NTEC => "NTEC",
            Self::Electrochemical => "Electrochemical",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "PFR" => Some(Self::PFR),
            "PBR" => Some(Self::PBR),
            "Fluidized" => Some(Self::Fluidized),
            "MMBCR" => Some(Self::MMBCR),
            "NTEC" => Some(Self::NTEC),
            "Electrochemical" => Some(Self::Electrochemical),
            _ => None,
        }
    }
}

impl fmt::Display for ReactorTypeName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical methane-conversion pathway modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PathwayModeName {
    Thermocatalytic,
    ThermocatalyticPfr,
    ThermocatalyticPbr,
    ThermocatalyticFluidized,
    Mmbcr,
    Ntec,
    Electrochemical,
}

impl PathwayModeName {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Thermocatalytic => "thermocatalytic",
            Self::ThermocatalyticPfr => "thermocatalytic_pfr",
            Self::ThermocatalyticPbr => "thermocatalytic_pbr",
            Self::ThermocatalyticFluidized => "thermocatalytic_fluidized",
            Self::Mmbcr => "mmbcr",
            Self::Ntec => "ntec",
            Self::Electrochemical => "electrochemical",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "thermocatalytic" => Some(Self::Thermocatalytic),
            "thermocatalytic_pfr" => Some(Self::ThermocatalyticPfr),
            "thermocatalytic_pbr" => Some(Self::ThermocatalyticPbr),
            "thermocatalytic_fluidized" => Some(Self::ThermocatalyticFluidized),
            "mmbcr" => Some(Self::Mmbcr),
            "ntec" => Some(Self::Ntec),
            "electrochemical" => Some(Self::Electrochemical),
            _ => None,
        }
    }
}

impl fmt::Display for PathwayModeName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical feedstock identifiers across pyrolysis and reforming pathways.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum FeedstockName {
    CH4,
    ASSOC_GAS,
    C2H6,
    C3H8,
    C4H10,
    C5H12,
    C6H14,
    C6H12,
    C8H18,
    C12H26,
    C16H34,
    C10H20_PE,
    BIOMETHANE,
    BIOGAS,
    C18H34O2_LIPID,
    C3H8O3_GLYCEROL,
    C6H10O2_BIOOIL,
    C6H10O4_BIOMASS,
}

impl FeedstockName {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CH4 => "CH4",
            Self::ASSOC_GAS => "ASSOC_GAS",
            Self::C2H6 => "C2H6",
            Self::C3H8 => "C3H8",
            Self::C4H10 => "C4H10",
            Self::C5H12 => "C5H12",
            Self::C6H14 => "C6H14",
            Self::C6H12 => "C6H12",
            Self::C8H18 => "C8H18",
            Self::C12H26 => "C12H26",
            Self::C16H34 => "C16H34",
            Self::C10H20_PE => "C10H20_PE",
            Self::BIOMETHANE => "BIOMETHANE",
            Self::BIOGAS => "BIOGAS",
            Self::C18H34O2_LIPID => "C18H34O2_LIPID",
            Self::C3H8O3_GLYCEROL => "C3H8O3_GLYCEROL",
            Self::C6H10O2_BIOOIL => "C6H10O2_BIOOIL",
            Self::C6H10O4_BIOMASS => "C6H10O4_BIOMASS",
        }
    }
}

/// Canonical feedstock categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedstockCategory {
    NaturalGas,
    LightAlkane,
    LiquidHydrocarbon,
    CycloalkaneOlefin,
    WastePlastic,
    BiomassBiogenic,
}

/// Explicit selectivity, yield, C2 mole-fraction, and H2 rate metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct H2C2SelectivityRateMetrics {
    #[serde(rename = "H2_selectivity")]
    pub h2_selectivity: f64,
    #[serde(rename = "H2_atom_balance")]
    pub h2_atom_balance: f64,
    #[serde(rename = "H2_yield")]
    pub h2_yield: f64,
    #[serde(rename = "solid_C_selectivity")]
    pub solid_c_selectivity: f64,
    #[serde(rename = "C2_carbon_selectivity")]
    pub c2_carbon_selectivity: f64,
    pub exit_x_feedstock: f64,
    #[serde(rename = "exit_x_CH4")]
    pub exit_x_ch4: f64,
    #[serde(rename = "exit_x_C2H6")]
    pub exit_x_c2h6: f64,
    #[serde(rename = "exit_x_C2H4")]
    pub exit_x_c2h4: f64,
    #[serde(rename = "exit_x_C2H2")]
    pub exit_x_c2h2: f64,
    pub feedstock_conversion_rate_mol_m3_s: f64,
    pub ch4_conversion_rate_mol_m3_s: f64,
    pub h2_production_rate_mol_m3_s: f64,
    pub h2_production_rate_kg_m3_h: f64,
    pub h2_turnover_frequency_1_s: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serde_matches_python_string_enums() {
        assert_eq!(
            serde_json::to_string(&EvidenceLevel::Multiphysics).unwrap(),
            "\"multiphysics\""
        );
        assert_eq!(
            serde_json::to_string(&ConvergenceStatus::NotConverged).unwrap(),
            "\"not_converged\""
        );
        assert_eq!(
            serde_json::to_string(&ReactorStatus::ValidationRequired).unwrap(),
            "\"validation_required\""
        );
        assert_eq!(
            serde_json::to_string(&ReactorTypeName::Fluidized).unwrap(),
            "\"Fluidized\""
        );
        assert_eq!(
            serde_json::to_string(&PathwayModeName::ThermocatalyticPfr).unwrap(),
            "\"thermocatalytic_pfr\""
        );
    }
}
