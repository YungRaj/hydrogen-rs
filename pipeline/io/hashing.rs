//! Shared file-integrity helpers.

use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::Path;

pub fn bytes_sha256(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

pub fn file_sha256(path: impl AsRef<Path>) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(bytes_sha256(&bytes))
}

pub fn canonical_json_sha256<T: Serialize>(payload: &T) -> serde_json::Result<String> {
    let encoded = serde_json::to_vec(payload)?;
    Ok(bytes_sha256(&encoded))
}
