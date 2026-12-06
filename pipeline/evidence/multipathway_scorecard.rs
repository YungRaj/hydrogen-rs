//! Multi-pathway champion scorecard combining reactor pathways, TEA, and PEMFC stack coupling.

use crate::fuel_cell::stack::{
    couple_reactor_to_pemfc_stack, CoupledReactorInput, CoupledReactorPEMFCResult, CouplingOptions,
};
use serde::{Deserialize, Serialize};

/// Coupled reactor, PEMFC stack, and TEA comparison scorecard across reactor pathways.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultipathwayScorecard {
    /// Number of PEMFC cells modeled in the coupled stack.
    pub stack_cells: usize,
    /// Per-pathway coupled results sorted by ascending total LCOE (`[USD/kWh_e]`).
    pub pathways: Vec<CoupledReactorPEMFCResult>,
    /// Reactor type name achieving the lowest total LCOE, if any pathways were evaluated.
    pub best_lcoe_pathway: Option<String>,
    /// Lowest total levelized cost of electricity (`[USD/kWh_e]`) among evaluated pathways.
    pub best_lcoe_total_usd_kwh_e: Option<f64>,
}

/// Evaluate and rank a set of reactor pathway results through PSA + PEMFC + TEA.
pub fn build_multipathway_scorecard(
    inputs: &[CoupledReactorInput],
    stack_cells: usize,
) -> Result<MultipathwayScorecard, crate::fuel_cell::stack::StackError> {
    build_multipathway_scorecard_with_options(
        inputs,
        CouplingOptions {
            n_cells: stack_cells,
            ..Default::default()
        },
    )
}

/// Evaluate and rank reactor pathway results using explicit [`CouplingOptions`] (cathode, ORR kinetics, stack size).
pub fn build_multipathway_scorecard_with_options(
    inputs: &[CoupledReactorInput],
    opts: CouplingOptions<'_>,
) -> Result<MultipathwayScorecard, crate::fuel_cell::stack::StackError> {
    let mut pathways = Vec::with_capacity(inputs.len());
    for inp in inputs {
        pathways.push(couple_reactor_to_pemfc_stack(inp, opts)?);
    }
    pathways.sort_by(|a, b| a.lcoe_total_usd_kwh_e.total_cmp(&b.lcoe_total_usd_kwh_e));
    let best = pathways.first();
    Ok(MultipathwayScorecard {
        stack_cells: opts.n_cells,
        best_lcoe_pathway: best.map(|p| p.reactor_type.clone()),
        best_lcoe_total_usd_kwh_e: best.map(|p| p.lcoe_total_usd_kwh_e),
        pathways,
    })
}
