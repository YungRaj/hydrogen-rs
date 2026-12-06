//! Thermochemistry, ORR scaling, volcano activity, molten-metal, and saddle-point cross-checks.

use crate::electrochemistry::kinetics::exchange_current_density;
use crate::evidence::pyrolysis_benchmark::{
    effective_barrier_ev, h2_chemical_potential_ev, roc_auc,
};
use crate::search::scope::{pemfc_cathode_scope, GenomeElement, ScopeStatus};

/// Return `true` when `frequencies_cm1` (`[cm^-1]`) contains exactly one imaginary (negative) mode.
pub fn is_valid_first_order_saddle(frequencies_cm1: &[f64]) -> bool {
    frequencies_cm1.iter().filter(|&&f| f < 0.0).count() == 1
}

/// Compute the Boltzmann-averaged effective barrier (`[eV]`) across NEB `replica_barriers` at `temperature_k` (`[K]`).
pub fn molten_neb_effective_barrier_ev(
    replica_barriers: &[f64],
    temperature_k: f64,
) -> Option<f64> {
    effective_barrier_ev(replica_barriers, temperature_k).ok()
}

/// Compute the arithmetic mean atomic displacement in Angstroms (`[A]`), returning `0.0` when empty.
pub fn mean_displacement_a(displacements: &[f64]) -> f64 {
    if displacements.is_empty() {
        return 0.0;
    }
    displacements.iter().sum::<f64>() / (displacements.len() as f64)
}

/// Compute ROC-AUC for novelty classification `labels` and `scores`, returning `None` if degenerate.
pub fn novelty_auc(labels: &[bool], scores: &[f64]) -> Option<f64> {
    roc_auc(labels, scores).ok()
}

/// Return `true` when `genome` satisfies PEMFC cathode scope eligibility for the ORR DFT slate.
pub fn is_orr_slate_eligible(genome: &[GenomeElement]) -> bool {
    pemfc_cathode_scope(genome).status == ScopeStatus::Candidate
}

/// Compute the absolute deviation (`[eV]`) from the universal ORR scaling relation `dG_OOH = dG_OH + 3.20 eV`.
pub fn orr_scaling_residual_ev(dg_ooh: f64, dg_oh: f64) -> f64 {
    // Universal ORR scaling: dG_OOH ≈ dG_OH + 3.20 eV
    (dg_ooh - (dg_oh + 3.20)).abs()
}

/// Evaluate the gas-phase `H2` Shomate chemical potential (`[eV]`) at `t_k` (`[K]`) and `p_bar` (`[bar]`).
pub fn shomate_h2_mu_ev(t_k: f64, p_bar: f64) -> Option<f64> {
    h2_chemical_potential_ev(t_k, p_bar).ok()
}

/// Compute the relative Sabatier volcano exchange-current activity at `descriptor_ev` vs. `optimum_ev` (`[eV]`) and `t_k` (`[K]`).
pub fn volcano_activity_ratio(descriptor_ev: f64, optimum_ev: f64, t_k: f64) -> Option<f64> {
    exchange_current_density(descriptor_ev, optimum_ev, 1.0, t_k).ok()
}
