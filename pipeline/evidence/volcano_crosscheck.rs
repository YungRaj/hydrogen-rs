//! Sabatier volcano cross-check for CH4 C-H activation and ORR.

use crate::electrochemistry::kinetics::exchange_current_density;

pub fn volcano_activity_ratio(descriptor_ev: f64, optimum_ev: f64, t_k: f64) -> Option<f64> {
    exchange_current_density(descriptor_ev, optimum_ev, 1.0, t_k).ok()
}
