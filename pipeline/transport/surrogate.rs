//! Portable, fail-closed surrogates for validated multiphysics artifacts.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use thiserror::Error;

pub const MODEL_SCHEMA_VERSION: u32 = 1;

pub fn transport_closure_targets(reactor_type: &str) -> Option<&'static [&'static str]> {
    match reactor_type {
        "Fluidized" => Some(&["gas_velocity_m_s", "u_mf_m_s", "bubble_fraction"]),
        "MMBCR" => Some(&["gas_velocity_m_s", "gas_holdup_fraction", "bubble_diameter_mm"]),
        _ => None,
    }
}

pub fn physical_closure(
    reactor: &str,
    predictions: &BTreeMap<String, f64>,
    features: &BTreeMap<String, f64>,
) -> bool {
    match reactor {
        "Fluidized" => {
            let velocity = predictions.get("gas_velocity_m_s").copied();
            let minimum = predictions.get("u_mf_m_s").copied();
            let fraction = predictions.get("bubble_fraction").copied();
            if velocity.is_some_and(|v| v <= 0.0) {
                return false;
            }
            if minimum.is_some_and(|m| m <= 0.0) {
                return false;
            }
            if let (Some(v), Some(m)) = (velocity, minimum) {
                if v <= m {
                    return false;
                }
            }
            if fraction.is_some_and(|f| f <= 0.0 || f >= 1.0) {
                return false;
            }
            true
        }
        "MMBCR" => {
            let velocity = predictions.get("gas_velocity_m_s").copied();
            let holdup = predictions.get("gas_holdup_fraction").copied();
            let diameter_mm = predictions.get("bubble_diameter_mm").copied();
            if velocity.is_some_and(|v| v <= 0.0) {
                return false;
            }
            if holdup.is_some_and(|h| h <= 0.0 || h >= 1.0) {
                return false;
            }
            if diameter_mm.is_some_and(|d| d <= 0.0) {
                return false;
            }
            let column_m = features.get("geometry.column_diameter_m").copied();
            if let (Some(d_mm), Some(col_m)) = (diameter_mm, column_m) {
                if d_mm / 1000.0 >= col_m {
                    return false;
                }
            }
            true
        }
        _ => true,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransportSurrogate {
    pub schema_version: u32,
    pub pathway_mode: String,
    pub reactor_type: String,
    pub feature_names: Vec<String>,
    pub target_names: Vec<String>,
    pub center: Vec<f64>,
    pub scale: Vec<f64>,
    pub feature_min: Vec<f64>,
    pub feature_max: Vec<f64>,
    pub coefficients: Vec<Vec<Vec<f64>>>,
    pub validation_rmse: Vec<f64>,
    pub uncertainty_limits: Vec<f64>,
    pub training_case_ids: Vec<String>,
    pub validation_case_ids: Vec<String>,
    pub scope: String,
    pub candidate_exclusion_authorized: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransportPrediction {
    pub usable: bool,
    pub decision: String,
    pub reason: Option<String>,
    pub predictions: Option<BTreeMap<String, f64>>,
    pub uncertainty_1sigma: Option<BTreeMap<String, f64>>,
    pub validation_rmse: Option<BTreeMap<String, f64>>,
    pub candidate_exclusion_authorized: bool,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SurrogateError {
    #[error("transport surrogate identity is required")]
    MissingIdentity,
    #[error("model feature and target schemas must be nonempty and unique")]
    InvalidSchema,
    #[error("serialized model contains unsupported transport targets")]
    UnsupportedTargets,
    #[error("model {0} has an invalid shape or value")]
    InvalidArray(&'static str),
    #[error("model scales, domains, and errors must be physical")]
    NonPhysicalMetadata,
    #[error("model case identities must be unique and split-disjoint")]
    InvalidCaseSplit,
    #[error("unsupported surrogate document header")]
    UnsupportedDocument,
}

impl TransportSurrogate {
    pub fn validate(&self) -> Result<(), SurrogateError> {
        if self.schema_version != MODEL_SCHEMA_VERSION
            || self.scope != "transport_closure_only"
            || self.candidate_exclusion_authorized
        {
            return Err(SurrogateError::UnsupportedDocument);
        }
        if self.pathway_mode.is_empty() || self.reactor_type.is_empty() {
            return Err(SurrogateError::MissingIdentity);
        }
        let d = self.feature_names.len();
        let t = self.target_names.len();
        let unique_f: HashSet<&str> = self.feature_names.iter().map(String::as_str).collect();
        let unique_t: HashSet<&str> = self.target_names.iter().map(String::as_str).collect();
        if d == 0 || t == 0 || unique_f.len() != d || unique_t.len() != t {
            return Err(SurrogateError::InvalidSchema);
        }
        let allowed = transport_closure_targets(&self.reactor_type).unwrap_or(&[]);
        if self
            .target_names
            .iter()
            .any(|name| !allowed.contains(&name.as_str()))
        {
            return Err(SurrogateError::UnsupportedTargets);
        }
        let check_vec = |v: &[f64], expected: usize, label: &'static str| {
            if v.len() != expected || v.iter().any(|x| !x.is_finite()) {
                Err(SurrogateError::InvalidArray(label))
            } else {
                Ok(())
            }
        };
        check_vec(&self.center, d, "center")?;
        check_vec(&self.scale, d, "scale")?;
        check_vec(&self.feature_min, d, "feature_min")?;
        check_vec(&self.feature_max, d, "feature_max")?;
        check_vec(&self.validation_rmse, t, "validation_rmse")?;
        check_vec(&self.uncertainty_limits, t, "uncertainty_limits")?;

        let design_size = 1 + 2 * d;
        if self.coefficients.len() < 2
            || self.coefficients.iter().any(|member| {
                member.len() != design_size
                    || member
                        .iter()
                        .any(|row| row.len() != t || row.iter().any(|x| !x.is_finite()))
            })
        {
            return Err(SurrogateError::InvalidArray("coefficients"));
        }

        if self.scale.iter().any(|&s| s <= 0.0)
            || self
                .feature_min
                .iter()
                .zip(&self.feature_max)
                .any(|(&lo, &hi)| lo > hi)
            || self.validation_rmse.iter().any(|&r| r < 0.0)
            || self.uncertainty_limits.iter().any(|&u| u < 0.0)
        {
            return Err(SurrogateError::NonPhysicalMetadata);
        }

        let train: HashSet<&str> = self.training_case_ids.iter().map(String::as_str).collect();
        let val: HashSet<&str> = self.validation_case_ids.iter().map(String::as_str).collect();
        if train.is_empty()
            || val.is_empty()
            || train.len() != self.training_case_ids.len()
            || val.len() != self.validation_case_ids.len()
            || train.intersection(&val).next().is_some()
        {
            return Err(SurrogateError::InvalidCaseSplit);
        }
        Ok(())
    }

    pub fn predict(&self, features: &BTreeMap<String, f64>) -> TransportPrediction {
        let fail = |reason: &str| TransportPrediction {
            usable: false,
            decision: "full_physics_required".to_owned(),
            reason: Some(reason.to_owned()),
            predictions: None,
            uncertainty_1sigma: None,
            validation_rmse: None,
            candidate_exclusion_authorized: false,
        };

        if features.len() != self.feature_names.len()
            || self.feature_names.iter().any(|f| !features.contains_key(f))
            || features.values().any(|v| !v.is_finite())
        {
            return fail("feature schema does not match the trained model");
        }

        let d = self.feature_names.len();
        let t = self.target_names.len();
        let mut raw = Vec::with_capacity(d);
        let mut z = Vec::with_capacity(d);
        let mut design = Vec::with_capacity(1 + 2 * d);
        design.push(1.0);

        for (i, name) in self.feature_names.iter().enumerate() {
            let val = features[name];
            raw.push(val);
            let zi = (val - self.center[i]) / self.scale[i];
            z.push(zi);
        }
        design.extend(z.iter().copied());
        design.extend(z.iter().map(|&zi| zi * zi));

        let m = self.coefficients.len() as f64;
        let mut ensemble = Vec::with_capacity(self.coefficients.len());
        for member in &self.coefficients {
            let mut pred = vec![0.0_f64; t];
            for (row_idx, &phi) in design.iter().enumerate() {
                for (col_idx, slot) in pred.iter_mut().enumerate() {
                    *slot += member[row_idx][col_idx] * phi;
                }
            }
            ensemble.push(pred);
        }

        let mut mean = vec![0.0_f64; t];
        for pred in &ensemble {
            for (j, &v) in pred.iter().enumerate() {
                mean[j] += v / m;
            }
        }
        let mut std_dev = vec![0.0_f64; t];
        for pred in &ensemble {
            for (j, &v) in pred.iter().enumerate() {
                let diff = v - mean[j];
                std_dev[j] += (diff * diff) / m;
            }
        }
        for s in &mut std_dev {
            *s = s.sqrt();
        }

        let mut prediction_map = BTreeMap::new();
        let mut uncertainty_map = BTreeMap::new();
        let mut rmse_map = BTreeMap::new();
        for (j, name) in self.target_names.iter().enumerate() {
            prediction_map.insert(name.clone(), mean[j]);
            uncertainty_map.insert(name.clone(), std_dev[j]);
            rmse_map.insert(name.clone(), self.validation_rmse[j]);
        }

        let z_rms = (z.iter().map(|&zi| zi * zi).sum::<f64>() / (d as f64)).sqrt();
        let outside = raw
            .iter()
            .enumerate()
            .any(|(i, &r)| r < self.feature_min[i] || r > self.feature_max[i])
            || z_rms > 3.5;
        let uncertain = std_dev
            .iter()
            .enumerate()
            .any(|(j, &u)| u > self.uncertainty_limits[j]);
        let finite =
            mean.iter().all(|v| v.is_finite()) && std_dev.iter().all(|v| v.is_finite());
        let physical = finite && physical_closure(&self.reactor_type, &prediction_map, features);
        let usable = finite && physical && !outside && !uncertain;

        let reason = if usable {
            None
        } else if outside {
            Some("outside_calibrated_domain".to_owned())
        } else if uncertain {
            Some("ensemble_uncertainty_exceeded".to_owned())
        } else if !physical {
            Some("nonphysical_closure".to_owned())
        } else {
            Some("nonfinite_prediction".to_owned())
        };

        TransportPrediction {
            usable,
            decision: if usable {
                "surrogate_closure"
            } else {
                "full_physics_required"
            }
            .to_owned(),
            reason,
            predictions: Some(prediction_map),
            uncertainty_1sigma: Some(uncertainty_map),
            validation_rmse: Some(rmse_map),
            candidate_exclusion_authorized: false,
        }
    }
}
