//! CLI argument parsing & campaign setup helpers.

use crate::stages::orchestration::PipelineRunConfig;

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
