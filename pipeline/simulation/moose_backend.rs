//! MOOSE (`moose-opt`) executable resolution, CLI command construction, and parameters.

use crate::simulation::executables::resolve_executable;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Resolve the `moose-opt` binary using `MOOSE_EXECUTABLE`, `moose-env`, or `PATH`.
pub fn resolve_moose_executable() -> Option<PathBuf> {
    resolve_executable("moose-opt", Some("MOOSE_EXECUTABLE"), Some("moose-env"))
}

/// Return the default MOOSE input deck relative path for the given `reactor_type`.
pub fn default_moose_input(reactor_type: &str) -> &'static str {
    match reactor_type {
        "NTEC" => "moose/ntec/ntec_coupled.i",
        "Electrochemical" => "moose/electrochemical/cell_coupled.i",
        _ => "moose/default.i",
    }
}

/// Build the CLI argument vector for invoking `moose-opt` with an input file and `key=value` overrides.
pub fn build_moose_command(
    executable: &Path,
    input_file: &Path,
    parameters: &BTreeMap<String, String>,
) -> Vec<String> {
    let mut cmd = vec![
        executable.display().to_string(),
        "-i".to_owned(),
        input_file.display().to_string(),
    ];
    for (k, v) in parameters {
        cmd.push(format!("{k}={v}"));
    }
    cmd
}
