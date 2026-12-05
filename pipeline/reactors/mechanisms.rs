//! Gas-only and catalytic surface mechanism generation helpers.

use crate::reactors::mechanism_yaml::write_surface_mechanism_yaml;
use std::path::{Path, PathBuf};

/// Write an uncatalyzed gas-only `gas_only.yaml` mechanism into `dir` and return its path.
pub fn write_gas_only_mechanism(dir: &Path) -> std::io::Result<PathBuf> {
    let path = dir.join("gas_only.yaml");
    write_surface_mechanism_yaml(&path, "gas_only", 3.68, 0.0, 0.0)?;
    Ok(path)
}
