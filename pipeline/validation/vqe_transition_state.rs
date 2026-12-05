//! VQE multi-reference transition-state barrier correction.

use crate::data_models::quantum::VQEResult;

/// Apply the active-space correlation energy correction (`cas_energy_ev - hf_energy_ev`) to `dft_pbe_barrier_ev` (`[eV]`).
pub fn vqe_barrier_correction_ev(dft_pbe_barrier_ev: f64, cas_energy_ev: f64, hf_energy_ev: f64) -> f64 {
    let corr = cas_energy_ev - hf_energy_ev;
    dft_pbe_barrier_ev + corr
}

/// Check that the VQE energy in `res` satisfies the variational lower bound within `tol_ha` (`[Ha]`).
pub fn is_variational_bound_valid(res: &VQEResult, exact_ground_ha: f64, tol_ha: f64) -> bool {
    res.energy_ha + tol_ha >= exact_ground_ha
}
