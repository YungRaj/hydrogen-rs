//! Subprocess-based external solver runner for MOOSE, OpenFOAM, and Quantum ESPRESSO.

use crate::simulation::result_contract::{
    verify_numerics, verify_physical_outputs, ConvergenceInput,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use thiserror::Error;

/// Errors returned when invoking or validating an external multiphysics solver.
#[derive(Debug, Error)]
pub enum RunnerError {
    /// Required solver binary could not be located.
    #[error("required solver executable not found: {0}")]
    MissingExecutable(String),
    /// Expected solver output file was not produced.
    #[error("required solver output is missing: {0}")]
    MissingOutput(String),
    /// External solver subprocess exited with a non-zero status.
    #[error("solver exited with status {code}: {stderr}")]
    SolverFailed {
        /// Process exit code (or `-1` if terminated by signal).
        code: i32,
        /// Captured standard error output from the solver process.
        stderr: String,
    },
    /// Filesystem or process I/O failure.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON deserialization failure for solver output or convergence files.
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Captured outputs and convergence metadata from an external solver invocation.
#[derive(Debug, Clone)]
pub struct ExternalRunOutput {
    /// Standard output captured from the solver process.
    pub stdout: String,
    /// Standard error captured from the solver process.
    pub stderr: String,
    /// Scalar physical outputs parsed from `hydrogen_outputs.json`.
    pub outputs: BTreeMap<String, f64>,
    /// Mesh convergence and conservation budget data parsed from `hydrogen_convergence.json`.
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

/// Build a default [`crate::data_models::quantum::SolverExecution`] descriptor clamped to at least 1 MPI rank and 1 OpenMP thread.
pub fn default_solver_execution(
    mpi_ranks: usize,
    omp_threads: usize,
) -> crate::data_models::quantum::SolverExecution {
    crate::data_models::quantum::SolverExecution {
        mpi_ranks: mpi_ranks.max(1),
        omp_threads: omp_threads.max(1),
        kpoint_pools: 1,
        image_groups: 1,
        require_gpu: true,
    }
}

/// Compute the lowercase hexadecimal SHA-256 digest of `bytes`.
pub fn sha256(bytes: &[u8]) -> String {
    crate::io::hashing::bytes_sha256(bytes)
}

/// Verify that `residual_relative` is finite and within positive `tolerance_relative`.
pub fn validate_coupling_state(residual_relative: f64, tolerance_relative: f64) -> bool {
    residual_relative.is_finite()
        && tolerance_relative.is_finite()
        && tolerance_relative > 0.0
        && residual_relative <= tolerance_relative
}
