//! Campaign provenance, manifest verification, prior-art novelty, and pilot audit helpers.

use crate::data_models::campaigns::SixPointCriteriaStatus;
use crate::io::hashing::{bytes_sha256, canonical_json_sha256, file_sha256};
use crate::search::indexed_space::{total_size, ADMISSIBILITY_POLICY_VERSION};
use serde::Serialize;
use std::path::Path;

/// Return `true` when `candidate_key` is not present in `prior_art_keys`.
pub fn is_novel_against_prior_art(candidate_key: &str, prior_art_keys: &[&str]) -> bool {
    !prior_art_keys.contains(&candidate_key)
}

/// Compute the canonical JSON SHA-256 hex digest of an evidence `record`.
pub fn record_provenance_sha256<T: Serialize>(record: &T) -> serde_json::Result<String> {
    canonical_json_sha256(record)
}

/// Compute the SHA-256 provenance digest from the admissibility policy version and total space size.
pub fn design_space_provenance_id() -> String {
    let payload = format!("{ADMISSIBILITY_POLICY_VERSION}:{}", total_size());
    bytes_sha256(payload.as_bytes())
}

/// Verify that every `(path, expected_sha256)` entry exists and matches its SHA-256 digest, returning any error messages.
pub fn verify_manifest_entries(entries: &[(&Path, &str)]) -> Vec<String> {
    let mut errors = Vec::new();
    for &(path, expected_sha) in entries {
        match file_sha256(path) {
            Ok(actual) if actual == expected_sha => {}
            Ok(actual) => errors.push(format!(
                "{}: sha mismatch ({actual} != {expected_sha})",
                path.display()
            )),
            Err(err) => errors.push(format!("{}: {err}", path.display())),
        }
    }
    errors
}

/// Return `true` when all five boolean criteria in `criteria` are satisfied.
pub fn is_campaign_qualified(criteria: &SixPointCriteriaStatus) -> bool {
    criteria.complete_search
        && criteria.validated_champions
        && criteria.validated_reactor
        && criteria.validated_pemfc
        && criteria.defensible_novelty
}

/// Compute the fraction `passed / total`, returning `0.0` when `total == 0`.
pub fn pilot_pass_rate(passed: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        (passed as f64) / (total as f64)
    }
}

/// Compute the enrichment factor `hit_rate_policy / hit_rate_random`, returning `0.0` if `hit_rate_random <= 0.0`.
pub fn policy_enrichment_ratio(hit_rate_policy: f64, hit_rate_random: f64) -> f64 {
    if hit_rate_random <= 0.0 {
        0.0
    } else {
        hit_rate_policy / hit_rate_random
    }
}
