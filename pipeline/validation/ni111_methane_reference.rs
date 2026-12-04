//! Ni(111) CH4 -> CH3* + H* reference activation barrier benchmark.

pub const NI111_CH4_EXPERIMENTAL_BARRIER_EV: f64 = 0.89;
pub const NI111_CH4_PBE_D3_BARRIER_EV: f64 = 0.86;

pub fn ni111_reference_residual_ev(computed_barrier_ev: f64) -> f64 {
    (computed_barrier_ev - NI111_CH4_PBE_D3_BARRIER_EV).abs()
}
