//! Full-physics campaign execution loop over designed cases.

use crate::data_models::multifidelity::DesignedCase;
use crate::simulation::external_runner::{run_external_solver, RunnerError};
use std::path::Path;

/// Execute an external full-physics solver for `case` and report whether it succeeded.
pub fn execute_designed_case(
    executable: &str,
    case: &DesignedCase,
) -> Result<bool, RunnerError> {
    let dir = Path::new(case.case_dir.as_deref().unwrap_or("."));
    let rt = case.reactor_type.as_deref().unwrap_or("Fluidized");
    let (_, _, ok) = run_external_solver(executable, &[], dir, rt)?;
    Ok(ok)
}
