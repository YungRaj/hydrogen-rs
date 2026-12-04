//! Multi-pathway champion scorecard combining reactor pathways, TEA, and PEMFC stack coupling.

use crate::fuel_cell::stack::{
    couple_reactor_to_pemfc_stack, CoupledReactorInput, CoupledReactorPEMFCResult, CouplingOptions,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultipathwayScorecard {
    pub stack_cells: usize,
    pub pathways: Vec<CoupledReactorPEMFCResult>,
    pub best_lcoe_pathway: Option<String>,
    pub best_lcoe_total_usd_kwh_e: Option<f64>,
}

/// Evaluate and rank a set of reactor pathway results through PSA + PEMFC + TEA.
pub fn build_multipathway_scorecard(
    inputs: &[CoupledReactorInput],
    stack_cells: usize,
) -> Result<MultipathwayScorecard, crate::fuel_cell::stack::StackError> {
    let mut pathways = Vec::with_capacity(inputs.len());
    let opts = CouplingOptions {
        n_cells: stack_cells,
        ..Default::default()
    };
    for inp in inputs {
        pathways.push(couple_reactor_to_pemfc_stack(inp, opts)?);
    }
    pathways.sort_by(|a, b| a.lcoe_total_usd_kwh_e.total_cmp(&b.lcoe_total_usd_kwh_e));
    let best = pathways.first();
    Ok(MultipathwayScorecard {
        stack_cells,
        best_lcoe_pathway: best.map(|p| p.reactor_type.clone()),
        best_lcoe_total_usd_kwh_e: best.map(|p| p.lcoe_total_usd_kwh_e),
        pathways,
    })
}
