//! Content-addressed transport surrogate registry.

use crate::io::hashing::canonical_json_sha256;
use crate::io::json::write_atomic_json;
use crate::transport::surrogate::{SurrogateError, TransportSurrogate};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistryManifest {
    pub schema_version: u32,
    pub pathway_mode: String,
    pub reactor_type: String,
    pub model_sha256: String,
    pub model_path: String,
}

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error(transparent)]
    Surrogate(#[from] SurrogateError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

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
