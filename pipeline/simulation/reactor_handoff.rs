//! Reactor-to-multiphysics handoff packaging.

use crate::data_models::core::ReactorTypeName;
use serde::{Deserialize, Serialize};

/// Handoff descriptor passing a candidate reactor operating point to downstream multiphysics solvers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorHandoff {
    /// Unique identifier of the catalyst/reactor candidate.
    pub candidate_id: String,
    /// Reactor architecture classification.
    pub reactor_type: ReactorTypeName,
    /// Operating temperature in kelvin (`[K]`).
    pub temperature_k: f64,
    /// Operating pressure in pascals (`[Pa]`).
    pub pressure_pa: f64,
    /// Whether the reactor architecture requires an external CFD/FEM solver.
    pub requires_external_solver: bool,
}

/// Construct a [`ReactorHandoff`] and determine whether an external solver is required for `reactor_type`.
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
