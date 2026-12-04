//! Production validation workflow tying DFT, NEB, and viability gates together.

use crate::validation::viability::{evaluate_pyrolysis_viability, ViabilityReport};

pub fn run_production_validation_gate(
    e_act_ev: f64,
    coking_index_ev: f64,
    conversion: f64,
    h2_selectivity: f64,
) -> ViabilityReport {
    evaluate_pyrolysis_viability(e_act_ev, coking_index_ev, conversion, h2_selectivity)
}
