//! Thermochemistry cross-check between Shomate H2 chemical potential and Cantera.

use crate::evidence::pyrolysis_benchmark::h2_chemical_potential_ev;

pub fn shomate_h2_mu_ev(t_k: f64, p_bar: f64) -> Option<f64> {
    h2_chemical_potential_ev(t_k, p_bar).ok()
}
