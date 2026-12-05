//! Solver case directory preparation for OpenFOAM and MOOSE.

use crate::data_models::artifacts::PhysicalCaseDocument;
use crate::io::json::write_atomic_json;
use std::path::{Path, PathBuf};

/// Create `case_dir` if missing and write `physical_case.json` inside it, returning the written path.
pub fn prepare_case_directory(
    case_dir: &Path,
    physical_case: &PhysicalCaseDocument,
) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(case_dir)?;
    let case_path = case_dir.join("physical_case.json");
    write_atomic_json(&case_path, physical_case)?;
    Ok(case_path)
}
