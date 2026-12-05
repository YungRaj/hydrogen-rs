//! Ni(111) CH4 -> CH3* + H* reference activation barrier benchmark.

/// Experimental activation barrier for methane dissociation on Ni(111) in `[eV]`.
pub const NI111_CH4_EXPERIMENTAL_BARRIER_EV: f64 = 0.89;
/// Reference PBE-D3 activation barrier for methane dissociation on Ni(111) in `[eV]`.
pub const NI111_CH4_PBE_D3_BARRIER_EV: f64 = 0.86;

/// Compute the absolute residual in `[eV]` between `computed_barrier_ev` and [`NI111_CH4_PBE_D3_BARRIER_EV`].
pub fn ni111_reference_residual_ev(computed_barrier_ev: f64) -> f64 {
    (computed_barrier_ev - NI111_CH4_PBE_D3_BARRIER_EV).abs()
}
