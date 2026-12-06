//! Production DFT/ORR/VQE validation gates and transition-state energy corrections.

use crate::data_models::fuel_cells::GrandCanonicalORRRecord;
use crate::data_models::quantum::VQEResult;
use crate::screening::fc_screener::evaluate_orr_candidate;
use crate::validation::viability::{evaluate_pyrolysis_viability, ViabilityReport};

/// Evaluate a PEMFC ORR cathode candidate from DFT adsorption free energies and dissolution onset (`[V]`).
pub fn validate_dft_orr_cathode(
    dg_oh: f64,
    dg_o: f64,
    dg_ooh: f64,
    dissolution_onset_v: f64,
) -> GrandCanonicalORRRecord {
    evaluate_orr_candidate(dg_oh, dg_o, dg_ooh, dissolution_onset_v)
}

/// Apply the active-space correlation energy correction (`cas_energy_ev - hf_energy_ev`) to `dft_pbe_barrier_ev` (`[eV]`).
pub fn vqe_barrier_correction_ev(
    dft_pbe_barrier_ev: f64,
    cas_energy_ev: f64,
    hf_energy_ev: f64,
) -> f64 {
    let corr = cas_energy_ev - hf_energy_ev;
    dft_pbe_barrier_ev + corr
}

/// Check that the VQE energy in `res` satisfies the variational lower bound within `tol_ha` (`[Ha]`).
pub fn is_variational_bound_valid(res: &VQEResult, exact_ground_ha: f64, tol_ha: f64) -> bool {
    res.energy_ha + tol_ha >= exact_ground_ha
}

/// Run the production viability gate across activation barrier, coking index, conversion, and H2 selectivity.
pub fn run_production_validation_gate(
    e_act_ev: f64,
    coking_index_ev: f64,
    conversion: f64,
    h2_selectivity: f64,
) -> ViabilityReport {
    evaluate_pyrolysis_viability(e_act_ev, coking_index_ev, conversion, h2_selectivity)
}
