//! DFT-calibrated PEMFC cathode validation helpers.

use crate::data_models::fuel_cells::GrandCanonicalORRRecord;
use crate::screening::fc_screener::evaluate_orr_candidate;

/// Evaluate a PEMFC ORR cathode candidate from DFT adsorption free energies and dissolution onset (`[V]`).
pub fn validate_dft_orr_cathode(
    dg_oh: f64,
    dg_o: f64,
    dg_ooh: f64,
    dissolution_onset_v: f64,
) -> GrandCanonicalORRRecord {
    evaluate_orr_candidate(dg_oh, dg_o, dg_ooh, dissolution_onset_v)
}
