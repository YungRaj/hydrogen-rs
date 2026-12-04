//! Subprocess-based external solver runner for MOOSE, OpenFOAM, and Quantum ESPRESSO.

use crate::simulation::result_contract::{
    verify_numerics, verify_physical_outputs, ConvergenceInput,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RunnerError {
    #[error("required solver executable not found: {0}")]
    MissingExecutable(String),
    #[error("required solver output is missing: {0}")]
    MissingOutput(String),
    #[error("solver exited with status {code}: {stderr}")]
    SolverFailed { code: i32, stderr: String },
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone)]
pub struct ExternalRunOutput {
    pub stdout: String,
    pub stderr: String,
    pub outputs: BTreeMap<String, f64>,
    pub convergence: ConvergenceInput,
}

/// Run an external solver binary (`moose-opt`, `multiphaseEulerFoam`, `pw.x`)
/// inside `case_dir` without shell interpolation, then read and verify
/// `hydrogen_outputs.json` and `hydrogen_convergence.json`.
pub fn run_external_solver(
    executable: &str,
    args: &[&str],
    case_dir: &Path,
    reactor_type: &str,
) -> Result<(ExternalRunOutput, Vec<&'static str>, bool), RunnerError> {
    let output = Command::new(executable)
        .args(args)
        .current_dir(case_dir)
        .output()?;

    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        return Err(RunnerError::SolverFailed {
            code: output.status.code().unwrap_or(-1),
            stderr,
        });
    }

    let out_path = case_dir.join("hydrogen_outputs.json");
    let conv_path = case_dir.join("hydrogen_convergence.json");
    if !out_path.is_file() {
        return Err(RunnerError::MissingOutput(out_path.display().to_string()));
    }
    if !conv_path.is_file() {
        return Err(RunnerError::MissingOutput(conv_path.display().to_string()));
    }

    let outputs: BTreeMap<String, f64> = serde_json::from_str(&std::fs::read_to_string(&out_path)?)?;
    let convergence: ConvergenceInput =
        serde_json::from_str(&std::fs::read_to_string(&conv_path)?)?;

    let num = verify_numerics(&convergence, Some(reactor_type));
    let failed_checks = verify_physical_outputs(reactor_type, &outputs, None);
    let ok = num.mesh_independent && num.conservation_satisfied && failed_checks.is_empty();

    Ok((
        ExternalRunOutput {
            stdout,
            stderr,
            outputs,
            convergence,
        },
        failed_checks,
        ok,
    ))
}
