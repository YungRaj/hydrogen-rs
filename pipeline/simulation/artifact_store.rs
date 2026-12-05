//! Content-verified artifact persistence for multiphysics solver runs.

use crate::data_models::artifacts::ExternalSolverArtifact;
use crate::io::json::write_atomic_json;
use std::path::Path;

/// Persist an [`ExternalSolverArtifact`] atomically as JSON at `path`.
pub fn persist_validated_artifact(
    path: &Path,
    artifact: &ExternalSolverArtifact,
) -> std::io::Result<()> {
    write_atomic_json(path, artifact)
}

/// Load and deserialize an [`ExternalSolverArtifact`] from a JSON file at `path`.
pub fn load_validated_artifact(path: &Path) -> Result<ExternalSolverArtifact, Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(path)?;
    let artifact: ExternalSolverArtifact = serde_json::from_str(&raw)?;
    Ok(artifact)
}
