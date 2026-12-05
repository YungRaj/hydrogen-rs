//! Fail-closed configuration contract for electrochemical methane conversion.

use serde::{Deserialize, Serialize};

/// Critical temperature of water in kelvin (`[K]`).
pub const WATER_CRITICAL_TEMPERATURE_K: f64 = 647.096;

/// Measured operating conditions and provenance for electrochemical methane conversion.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ElectrochemicalConditions {
    /// Electrolyte phase identifier (`"aqueous"` or `"molten"`).
    pub electrolyte_phase: Option<String>,
    /// Chemical identity of the electrolyte medium.
    pub electrolyte_identity: Option<String>,
    /// Applied cell potential in volts (`[V]`).
    #[serde(rename = "applied_potential_V")]
    pub applied_potential_v: Option<f64>,
    /// Operating current density in `[A/cm^2]`.
    #[serde(rename = "current_density_A_cm2")]
    pub current_density_a_cm2: Option<f64>,
    /// Faradaic efficiency toward hydrogen in `[0, 1]`.
    #[serde(rename = "faradaic_efficiency_H2")]
    pub faradaic_efficiency_h2: Option<f64>,
    /// Fractional methane conversion in `[0, 1]`.
    pub methane_conversion: Option<f64>,
    /// Operating temperature in kelvin (`[K]`).
    #[serde(rename = "temperature_K")]
    pub temperature_k: Option<f64>,
    /// Operating pressure in pascals (`[Pa]`).
    #[serde(rename = "pressure_Pa")]
    pub pressure_pa: Option<f64>,
    /// Citation or identifier for the experimental measurement source.
    pub measurement_source: Option<String>,
    /// Citation or identifier for the paired control experiment.
    pub paired_control_source: Option<String>,
}

/// Fail-closed validation outcome for [`ElectrochemicalConditions`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElectrochemicalEvidenceResult {
    /// Evidence classification (`"unknown"`, `"invalid"`, or `"measured_paired_control"`).
    pub status: String,
    /// Names of required condition fields that were absent.
    pub missing: Vec<String>,
    /// Echoed operating conditions evaluated by the contract.
    pub conditions: ElectrochemicalConditions,
    /// Explanation when `status` is `"invalid"`.
    #[serde(default)]
    pub reason: Option<String>,
    /// Assigned evidence tier when conditions pass all checks.
    #[serde(default)]
    pub evidence_level: Option<String>,
}

/// Load [`ElectrochemicalConditions`] from `ELECTROCHEMICAL_CONDITIONS_JSON`, or return defaults.
pub fn conditions_from_environment() -> ElectrochemicalConditions {
    std::env::var("ELECTROCHEMICAL_CONDITIONS_JSON")
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

/// Evaluate fail-closed electrochemical evidence status for `conditions`.
pub fn electrochemical_evidence(conditions: &ElectrochemicalConditions) -> ElectrochemicalEvidenceResult {
    let phase = conditions
        .electrolyte_phase
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !phase.is_empty() && phase != "aqueous" && phase != "molten" {
        return ElectrochemicalEvidenceResult {
            status: "invalid".to_owned(),
            missing: Vec::new(),
            conditions: conditions.clone(),
            reason: Some("electrolyte_phase must be aqueous or molten".to_owned()),
            evidence_level: None,
        };
    }

    let numeric = [
        conditions.applied_potential_v,
        conditions.current_density_a_cm2,
        conditions.faradaic_efficiency_h2,
        conditions.methane_conversion,
        conditions.temperature_k,
        conditions.pressure_pa,
    ];
    if numeric.iter().any(|v| v.is_some_and(|x| !x.is_finite())) {
        return ElectrochemicalEvidenceResult {
            status: "invalid".to_owned(),
            missing: Vec::new(),
            conditions: conditions.clone(),
            reason: Some("all numerical conditions must be finite".to_owned()),
            evidence_level: None,
        };
    }

    let mut missing = Vec::new();
    if conditions.electrolyte_phase.is_none() {
        missing.push("electrolyte_phase".to_owned());
    }
    if conditions.electrolyte_identity.is_none() {
        missing.push("electrolyte_identity".to_owned());
    }
    if conditions.applied_potential_v.is_none() {
        missing.push("applied_potential_V".to_owned());
    }
    if conditions.current_density_a_cm2.is_none() {
        missing.push("current_density_A_cm2".to_owned());
    }
    if conditions.faradaic_efficiency_h2.is_none() {
        missing.push("faradaic_efficiency_H2".to_owned());
    }
    if conditions.methane_conversion.is_none() {
        missing.push("methane_conversion".to_owned());
    }
    if conditions.temperature_k.is_none() {
        missing.push("temperature_K".to_owned());
    }
    if conditions.pressure_pa.is_none() {
        missing.push("pressure_Pa".to_owned());
    }
    if conditions.measurement_source.is_none() {
        missing.push("measurement_source".to_owned());
    }
    if conditions.paired_control_source.is_none() {
        missing.push("paired_control_source".to_owned());
    }

    if !missing.is_empty() {
        return ElectrochemicalEvidenceResult {
            status: "unknown".to_owned(),
            missing,
            conditions: conditions.clone(),
            reason: None,
            evidence_level: None,
        };
    }

    let fe_h2 = conditions.faradaic_efficiency_h2.unwrap();
    let ch4_conv = conditions.methane_conversion.unwrap();
    let j = conditions.current_density_a_cm2.unwrap();
    let t_k = conditions.temperature_k.unwrap();
    let p_pa = conditions.pressure_pa.unwrap();

    if !(0.0..=1.0).contains(&fe_h2) || !(0.0..=1.0).contains(&ch4_conv) {
        return ElectrochemicalEvidenceResult {
            status: "invalid".to_owned(),
            missing: Vec::new(),
            conditions: conditions.clone(),
            reason: Some("efficiency and conversion must lie in [0, 1]".to_owned()),
            evidence_level: None,
        };
    }
    if j < 0.0 || t_k <= 0.0 || p_pa <= 0.0 {
        return ElectrochemicalEvidenceResult {
            status: "invalid".to_owned(),
            missing: Vec::new(),
            conditions: conditions.clone(),
            reason: Some("current density must be nonnegative and T/P positive".to_owned()),
            evidence_level: None,
        };
    }
    if phase == "aqueous" && t_k >= WATER_CRITICAL_TEMPERATURE_K {
        return ElectrochemicalEvidenceResult {
            status: "invalid".to_owned(),
            missing: Vec::new(),
            conditions: conditions.clone(),
            reason: Some("aqueous electrolyte temperature_K must be below 647.096 K".to_owned()),
            evidence_level: None,
        };
    }

    ElectrochemicalEvidenceResult {
        status: "measured_paired_control".to_owned(),
        missing: Vec::new(),
        conditions: conditions.clone(),
        reason: None,
        evidence_level: Some("measured_operating_point".to_owned()),
    }
}
