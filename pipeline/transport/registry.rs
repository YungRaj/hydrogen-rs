//! Content-addressed transport surrogate registry.

use crate::io::hashing::canonical_json_sha256;
use crate::io::json::write_atomic_json;
use crate::transport::surrogate::{SurrogateError, TransportSurrogate};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Manifest metadata indexing a published content-addressed transport surrogate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistryManifest {
    /// Registry manifest schema version.
    pub schema_version: u32,
    /// Reactor pathway mode key (e.g., `"thermal"`).
    pub pathway_mode: String,
    /// Reactor type identifier (e.g., `"Fluidized"` or `"MMBCR"`).
    pub reactor_type: String,
    /// Canonical JSON SHA-256 digest of the published surrogate.
    pub model_sha256: String,
    /// Filesystem path to the serialized surrogate artifact.
    pub model_path: String,
}

/// Errors raised when validating or publishing a transport surrogate to the registry.
#[derive(Debug, Error)]
pub enum RegistryError {
    /// Surrogate validation failed prior to publication.
    #[error(transparent)]
    Surrogate(#[from] SurrogateError),
    /// Filesystem I/O failure writing the surrogate or manifest.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization or canonical-hashing failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Validate and atomically publish `model` and its manifest under `root`.
pub fn publish_surrogate(
    root: &Path,
    model: &TransportSurrogate,
) -> Result<(RegistryManifest, PathBuf), RegistryError> {
    model.validate()?;
    let sha = canonical_json_sha256(model)?;
    let dir = root.join(&model.pathway_mode).join(&model.reactor_type);
    let model_path = dir.join(format!("{sha}.json"));
    let manifest_path = dir.join("manifest.json");
    write_atomic_json(&model_path, model)?;
    let manifest = RegistryManifest {
        schema_version: 1,
        pathway_mode: model.pathway_mode.clone(),
        reactor_type: model.reactor_type.clone(),
        model_sha256: sha,
        model_path: model_path.display().to_string(),
    };
    write_atomic_json(&manifest_path, &manifest)?;
    Ok((manifest, manifest_path))
}
