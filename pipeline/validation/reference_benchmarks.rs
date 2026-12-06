//! Reference DFT/experimental benchmarks, Ni(111) CH4 dissociation constants, and Birch-Murnaghan EOS.

use crate::data_models::reference_validation::{
    ComputedObservation, ReferenceComparison, ReferenceObservation,
};

/// Experimental activation barrier for methane dissociation on Ni(111) in `[eV]`.
pub const NI111_CH4_EXPERIMENTAL_BARRIER_EV: f64 = 0.89;
/// Reference PBE-D3 activation barrier for methane dissociation on Ni(111) in `[eV]`.
pub const NI111_CH4_PBE_D3_BARRIER_EV: f64 = 0.86;

/// Compute the absolute residual in `[eV]` between `computed_barrier_ev` and [`NI111_CH4_PBE_D3_BARRIER_EV`].
pub fn ni111_reference_residual_ev(computed_barrier_ev: f64) -> f64 {
    (computed_barrier_ev - NI111_CH4_PBE_D3_BARRIER_EV).abs()
}

/// Evaluate the third-order Birch-Murnaghan isothermal equation of state energy at volume `v`.
pub fn birch_murnaghan_energy(v: f64, e0: f64, v0: f64, b0: f64, bp: f64) -> f64 {
    let eta = (v0 / v).powf(2.0 / 3.0);
    let term = eta - 1.0;
    e0 + (9.0 * v0 * b0 / 16.0) * (term.powi(3) * bp + term.powi(2) * (6.0 - 4.0 * eta))
}

/// Compare a [`ComputedObservation`] against a [`ReferenceObservation`] and return a [`ReferenceComparison`].
pub fn compare_observation(
    reference: &ReferenceObservation,
    computed: &ComputedObservation,
) -> ReferenceComparison {
    let err = (computed.value - reference.value).abs();
    ReferenceComparison {
        reference_id: reference.reference_id.clone(),
        absolute_error: err,
        tolerance: reference.tolerance,
        passed: computed.converged && !computed.mock && err <= reference.tolerance,
    }
}
