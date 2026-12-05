//! Transport closure provider routing between surrogate and full-physics evidence.

use crate::data_models::transport::{ClosureSource, ReactorClosure};
use crate::io::hashing::canonical_json_sha256;
use crate::transport::surrogate::TransportSurrogate;
use std::collections::BTreeMap;

/// Resolve reactor transport closure using an optional calibrated surrogate, failing closed to full physics.
pub fn resolve_transport_closure(
    surrogate: Option<&TransportSurrogate>,
    features: &BTreeMap<String, f64>,
) -> ReactorClosure {
    let Some(model) = surrogate else {
        return ReactorClosure {
            available: false,
            source: ClosureSource::FullPhysicsRequired,
            candidate_exclusion_authorized: false,
            reason: Some("no_calibrated_transport_surrogate".to_owned()),
            outputs: None,
            uncertainty_1sigma: None,
            validation_rmse: None,
            model_sha256: None,
            training_case_ids: None,
            validation_case_ids: None,
            surrogate_prediction: None,
            full_physics: None,
            evidence: None,
        };
    };

    let pred = model.predict(features);
    let model_sha = canonical_json_sha256(model).ok();
    if pred.usable {
        ReactorClosure {
            available: true,
            source: ClosureSource::CalibratedTransportSurrogate,
            candidate_exclusion_authorized: false,
            reason: None,
            outputs: pred.predictions.clone(),
            uncertainty_1sigma: pred.uncertainty_1sigma.clone(),
            validation_rmse: pred.validation_rmse.clone(),
            model_sha256: model_sha,
            training_case_ids: Some(model.training_case_ids.clone()),
            validation_case_ids: Some(model.validation_case_ids.clone()),
            surrogate_prediction: Some(pred),
            full_physics: None,
            evidence: None,
        }
    } else {
        ReactorClosure {
            available: false,
            source: ClosureSource::FullPhysicsRequired,
            candidate_exclusion_authorized: false,
            reason: pred.reason.clone(),
            outputs: pred.predictions.clone(),
            uncertainty_1sigma: pred.uncertainty_1sigma.clone(),
            validation_rmse: pred.validation_rmse.clone(),
            model_sha256: model_sha,
            training_case_ids: Some(model.training_case_ids.clone()),
            validation_case_ids: Some(model.validation_case_ids.clone()),
            surrogate_prediction: Some(pred),
            full_physics: None,
            evidence: None,
        }
    }
}
