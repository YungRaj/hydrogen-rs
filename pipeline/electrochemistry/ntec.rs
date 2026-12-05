//! Paired-control-calibrated NTEC process assistance model.

use serde::{Deserialize, Serialize};

/// Paired-control measurements and process parameters for NTEC assistance.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NTECConditions {
    /// Applied shear rate in inverse seconds (`[1/s]`).
    pub shear_rate_s: Option<f64>,
    /// Interfacial electric field strength in volts per meter (`[V/m]`).
    #[serde(rename = "interfacial_field_V_m")]
    pub interfacial_field_v_m: Option<f64>,
    /// Specific mechanical power input in watts per kilogram (`[W/kg]`).
    #[serde(rename = "mechanical_power_W_kg")]
    pub mechanical_power_w_kg: Option<f64>,
    /// Measured fraction of deposited carbon detached in `[0, 1]`.
    pub carbon_detachment_fraction: Option<f64>,
    /// Provenance identifier for interfacial field measurements.
    pub field_measurement_source: Option<String>,
    /// Provenance identifier for paired control runs.
    pub paired_control_source: Option<String>,
    /// Number of paired control replicates supporting the transfer model.
    pub paired_control_count: Option<i64>,
    /// Measured activation barrier reduction in electronvolts (`[eV]`).
    #[serde(rename = "measured_barrier_reduction_eV")]
    pub measured_barrier_reduction_ev: Option<f64>,
    /// Measured coking-resistance delta in electronvolts (`[eV]`).
    #[serde(rename = "measured_coking_delta_eV")]
    pub measured_coking_delta_ev: Option<f64>,
}

/// Calibrated NTEC assistance outcome evaluated from [`NTECConditions`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NTECAssistanceResult {
    /// Calibration status (`"unknown"`, `"invalid"`, or `"paired_control_calibrated"`).
    pub status: String,
    /// Effective activation barrier reduction in electronvolts (`[eV]`).
    #[serde(rename = "barrier_reduction_eV")]
    pub barrier_reduction_ev: f64,
    /// Effective coking resistance bonus in electronvolts (`[eV]`).
    pub coking_bonus: f64,
    /// Missing required field names when `status` is `"unknown"`.
    pub missing: Vec<String>,
    /// Echoed NTEC operating conditions.
    pub conditions: NTECConditions,
    /// Whether additional paired-control calibration is still required.
    #[serde(default)]
    pub calibration_required: Option<bool>,
    /// Evidence tier assigned to calibrated results.
    #[serde(default)]
    pub evidence_level: Option<String>,
}

/// Load [`NTECConditions`] from `NTEC_CONDITIONS_JSON`, or return defaults.
pub fn conditions_from_environment() -> NTECConditions {
    std::env::var("NTEC_CONDITIONS_JSON")
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

/// Evaluate calibrated NTEC barrier reduction and coking bonus from paired controls.
pub fn ntec_assistance(conditions: &NTECConditions) -> NTECAssistanceResult {
    let mut missing = Vec::new();
    let checks: [(&str, Option<f64>); 7] = [
        ("shear_rate_s", conditions.shear_rate_s),
        ("interfacial_field_V_m", conditions.interfacial_field_v_m),
        ("mechanical_power_W_kg", conditions.mechanical_power_w_kg),
        ("carbon_detachment_fraction", conditions.carbon_detachment_fraction),
        (
            "paired_control_count",
            conditions.paired_control_count.map(|v| v as f64),
        ),
        (
            "measured_barrier_reduction_eV",
            conditions.measured_barrier_reduction_ev,
        ),
        ("measured_coking_delta_eV", conditions.measured_coking_delta_ev),
    ];
    for (name, val) in checks {
        if val.is_none() {
            missing.push(name.to_owned());
        }
    }
    if !missing.is_empty() {
        return NTECAssistanceResult {
            status: "unknown".to_owned(),
            barrier_reduction_ev: 0.0,
            coking_bonus: 0.0,
            missing,
            conditions: conditions.clone(),
            calibration_required: None,
            evidence_level: None,
        };
    }
    if conditions
        .field_measurement_source
        .as_deref()
        .is_none_or(str::is_empty)
    {
        return NTECAssistanceResult {
            status: "unknown".to_owned(),
            barrier_reduction_ev: 0.0,
            coking_bonus: 0.0,
            missing: vec!["field_measurement_source".to_owned()],
            conditions: conditions.clone(),
            calibration_required: None,
            evidence_level: None,
        };
    }
    if conditions
        .paired_control_source
        .as_deref()
        .is_none_or(str::is_empty)
    {
        return NTECAssistanceResult {
            status: "unknown".to_owned(),
            barrier_reduction_ev: 0.0,
            coking_bonus: 0.0,
            missing: vec!["paired_control_source".to_owned()],
            conditions: conditions.clone(),
            calibration_required: None,
            evidence_level: None,
        };
    }

    if checks
        .iter()
        .any(|(_, v)| v.is_some_and(|x| !x.is_finite() || x < 0.0))
        || conditions.paired_control_count.unwrap_or(0) < 1
    {
        return NTECAssistanceResult {
            status: "invalid".to_owned(),
            barrier_reduction_ev: 0.0,
            coking_bonus: 0.0,
            missing: Vec::new(),
            conditions: conditions.clone(),
            calibration_required: None,
            evidence_level: None,
        };
    }

    let shear = (conditions.shear_rate_s.unwrap() / 1e4).min(1.0);
    let field = (conditions.interfacial_field_v_m.unwrap() / 1e8).min(1.0);
    let power = (conditions.mechanical_power_w_kg.unwrap() / 1e3).min(1.0);
    let detach = conditions.carbon_detachment_fraction.unwrap().clamp(0.0, 1.0);
    let support = shear.min(field).min(power);

    NTECAssistanceResult {
        status: "paired_control_calibrated".to_owned(),
        barrier_reduction_ev: conditions.measured_barrier_reduction_ev.unwrap().min(0.25) * support,
        coking_bonus: conditions.measured_coking_delta_ev.unwrap().min(3.0) * support * detach,
        missing: Vec::new(),
        conditions: conditions.clone(),
        calibration_required: Some(false),
        evidence_level: Some("paired_control_transfer_model".to_owned()),
    }
}
