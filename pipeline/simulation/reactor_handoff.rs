//! Reactor-to-multiphysics handoff packaging.

use crate::data_models::core::ReactorTypeName;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorHandoff {
    pub candidate_id: String,
    pub reactor_type: ReactorTypeName,
    pub temperature_k: f64,
    pub pressure_pa: f64,
    pub requires_external_solver: bool,
}

pub fn build_reactor_handoff(
    candidate_id: &str,
    reactor_type: ReactorTypeName,
    temperature_k: f64,
    pressure_pa: f64,
) -> ReactorHandoff {
    let requires_external_solver = matches!(
        reactor_type,
        ReactorTypeName::Fluidized
            | ReactorTypeName::MMBCR
            | ReactorTypeName::NTEC
            | ReactorTypeName::Electrochemical
    );
    ReactorHandoff {
        candidate_id: candidate_id.to_owned(),
        reactor_type,
        temperature_k,
        pressure_pa,
        requires_external_solver,
    }
}
