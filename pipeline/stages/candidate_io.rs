//! Candidate JSON/CSV I/O helpers.

use crate::io::json::write_atomic_json;
use crate::search::exhaustive_search::ScoredCandidate;
use std::path::Path;

/// Atomically serialize and write scored `candidates` as JSON to `path`.
pub fn save_candidates(path: &Path, candidates: &[ScoredCandidate]) -> std::io::Result<()> {
    write_atomic_json(path, &candidates)
}

/// Load and deserialize scored candidates from the JSON file at `path`.
pub fn load_candidates(path: &Path) -> Result<Vec<ScoredCandidate>, Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(&raw)?)
}
