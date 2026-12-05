//! Fuel-cell ORR adsorption descriptor and Pourbaix stability screening.

use crate::data_models::fuel_cells::GrandCanonicalORRRecord;
use crate::utils::orr_overpotential;

/// Compute grand-canonical ORR overpotential, limiting potential, and Pourbaix acid-stability margin.
pub fn evaluate_orr_candidate(dg_oh: f64, dg_o: f64, dg_ooh: f64, dissolution_onset_v: f64) -> GrandCanonicalORRRecord {
    let (eta, rds) = orr_overpotential(dg_oh, dg_o, dg_ooh);
    let u_lim = (1.229 - eta).max(0.0);
    let margin = dissolution_onset_v - 0.80;
    GrandCanonicalORRRecord {
        pourbaix_dissolution_onset_v: dissolution_onset_v,
        pourbaix_dissolution_margin_v: margin,
        pourbaix_acid_stable: margin >= 0.0,
        dg_oh_gc_ev: dg_oh,
        dg_o_gc_ev: dg_o,
        dg_ooh_gc_ev: dg_ooh,
        orr_overpotential_gc_v: eta,
        limiting_potential_gc_v: u_lim,
        rate_determining_step_gc: rds.to_owned(),
    }
}
