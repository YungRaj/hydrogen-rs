//! MOOSE <-> Cantera iterative interface coupling exchange.

use crate::data_models::artifacts::{
    CouplingStepState, FeedbackArtifactDigest, InterfaceExchangeFeedback,
};
use crate::io::hashing::canonical_json_sha256;
use crate::io::json::write_atomic_json;
use std::collections::BTreeMap;
use std::path::Path;
use thiserror::Error;

/// Errors produced while writing or hashing Cantera coupling exchange artifacts.
#[derive(Debug, Error)]
pub enum CanteraCouplingError {
    /// Filesystem I/O failure while persisting feedback JSON.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    /// Serialization or canonical-hashing failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Persist an interface exchange feedback step and compute its relative residual.
pub fn exchange_interface_step(
    case_dir: &Path,
    candidate_id: &str,
    reactor_type: &str,
    temperature_k: f64,
    iteration: u32,
    computed: BTreeMap<String, f64>,
    moose_values_used: BTreeMap<String, f64>,
    tolerance_relative: f64,
) -> Result<CouplingStepState, CanteraCouplingError> {
    let feedback = InterfaceExchangeFeedback {
        schema_version: 1,
        iteration,
        computed: computed.clone(),
        moose_values_used: moose_values_used.clone(),
        moose_parameters: computed.clone(),
    };
    let fb_path = case_dir.join(format!("hydrogen_coupling_feedback_iter_{iteration}.json"));
    write_atomic_json(&fb_path, &feedback)?;
    let fb_sha = canonical_json_sha256(&feedback)?;

    let mut max_rel = 0.0_f64;
    for (k, &v) in &computed {
        if let Some(&prev) = moose_values_used.get(k) {
            let rel = (v - prev).abs() / v.abs().max(1e-12);
            max_rel = max_rel.max(rel);
        } else {
            max_rel = 1.0;
        }
    }

    Ok(CouplingStepState {
        schema_version: 1,
        candidate_id: candidate_id.to_owned(),
        reactor_type: reactor_type.to_owned(),
        temperature_k,
        iteration,
        residual_relative: max_rel,
        tolerance_relative,
        converged: max_rel <= tolerance_relative,
        feedback_artifact: FeedbackArtifactDigest {
            path: fb_path.display().to_string(),
            sha256: fb_sha,
        },
    })
}
