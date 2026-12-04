//! CLI argument parsing & campaign setup helpers.

use crate::stages::orchestration::PipelineRunConfig;

pub fn default_campaign_config() -> PipelineRunConfig {
    PipelineRunConfig {
        global_index: 0,
        mode: "thermocatalytic".to_owned(),
        feedstock: "CH4".to_owned(),
        temperature_k: None,
        pressure_pa: 101_325.0,
    }
}
