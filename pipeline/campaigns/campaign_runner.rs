//! Campaign CLI defaults and full-physics external solver execution.

use crate::data_models::multifidelity::DesignedCase;
use crate::simulation::external_runner::{run_external_solver, RunnerError};
use crate::stages::orchestration::PipelineRunConfig;
use std::path::Path;

/// Return the default `PipelineRunConfig` for a thermocatalytic CH4 campaign at 1 atm.
pub fn default_campaign_config() -> PipelineRunConfig {
    PipelineRunConfig {
        global_index: 0,
        mode: "thermocatalytic".to_owned(),
        feedstock: "CH4".to_owned(),
        temperature_k: None,
        pressure_pa: 101_325.0,
    }
}

/// Execute an external full-physics solver for `case` and report whether it succeeded.
pub fn execute_designed_case(executable: &str, case: &DesignedCase) -> Result<bool, RunnerError> {
    let dir = Path::new(case.case_dir.as_deref().unwrap_or("."));
    let rt = case.reactor_type.as_deref().unwrap_or("Fluidized");
    let (_, _, ok) = run_external_solver(executable, &[], dir, rt)?;
    Ok(ok)
}
