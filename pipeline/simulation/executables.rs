//! Executable discovery for MOOSE, OpenFOAM, and Quantum ESPRESSO without Python.

use std::path::{Path, PathBuf};

/// Resolve a solver executable path via `env_var`, `/opt/envs/<conda_env>/bin`, or `PATH`.
pub fn resolve_executable(
    name: &str,
    env_var: Option<&str>,
    conda_env: Option<&str>,
) -> Option<PathBuf> {
    if let Some(var) = env_var {
        if let Ok(val) = std::env::var(var) {
            let p = PathBuf::from(val);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Some(env_name) = conda_env {
        let opt_bin = Path::new("/opt/envs").join(env_name).join("bin").join(name);
        if opt_bin.is_file() {
            return Some(opt_bin);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}
