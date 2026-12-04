//! Surface adsorption energy & coking index calculator.

pub fn coking_index_ev(de_c_ev: f64, de_h_ev: f64) -> f64 {
    de_c_ev - 2.0 * de_h_ev
}
