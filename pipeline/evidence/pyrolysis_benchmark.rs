//! Pyrolysis descriptor benchmark thermochemistry, rate-averaging, and ROC-AUC.

use crate::electrochemistry::kinetics::K_B_EV_K;
use thiserror::Error;

pub const EV_PER_KJ_MOL: f64 = 1.0 / 96.4853321233;
pub const H2_H_298_MINUS_H_0_KJ_MOL: f64 = 8.468;

pub const H2_SHOMATE: &[(f64, f64, [f64; 7])] = &[
    (
        298.0,
        1000.0,
        [33.066178, -11.363417, 11.432816, -2.772874, -0.158558, -9.980797, 172.707974],
    ),
    (
        1000.0,
        2500.0,
        [18.563083, 12.257357, -2.859786, 0.268238, 1.977990, -1.147438, 156.288133],
    ),
];

#[derive(Debug, Error, PartialEq)]
pub enum BenchmarkError {
    #[error("rate averaging requires barriers and positive temperature")]
    EmptyBarriersOrNonPositiveTemp,
    #[error("rate averaging requires finite non-negative barriers")]
    InvalidBarriers,
    #[error("H2 pressure must be positive")]
    NonPositivePressure,
    #[error("H2 Shomate correction requires 298 <= T <= 2500 K")]
    TemperatureOutOfShomateRange,
    #[error("ROC-AUC requires both positive and negative labels")]
    DegenerateLabels,
}

pub fn effective_barrier_ev(barriers: &[f64], temperature_k: f64) -> Result<f64, BenchmarkError> {
    if barriers.is_empty() || temperature_k <= 0.0 || !temperature_k.is_finite() {
        return Err(BenchmarkError::EmptyBarriersOrNonPositiveTemp);
    }
    if barriers.iter().any(|&b| !b.is_finite() || b < 0.0) {
        return Err(BenchmarkError::InvalidBarriers);
    }
    let minimum = barriers.iter().copied().fold(f64::INFINITY, f64::min);
    let sum_rel: f64 = barriers
        .iter()
        .map(|&v| (-(v - minimum) / (K_B_EV_K * temperature_k)).exp())
        .sum();
    let mean_rel = sum_rel / (barriers.len() as f64);
    Ok(minimum - K_B_EV_K * temperature_k * mean_rel.ln())
}

pub fn h2_chemical_potential_ev(
    temperature_k: f64,
    pressure_bar: f64,
) -> Result<f64, BenchmarkError> {
    if pressure_bar <= 0.0 || !pressure_bar.is_finite() {
        return Err(BenchmarkError::NonPositivePressure);
    }
    let coeffs = H2_SHOMATE
        .iter()
        .find(|&&(lo, hi, _)| lo <= temperature_k && temperature_k <= hi)
        .map(|&(_, _, c)| c)
        .ok_or(BenchmarkError::TemperatureOutOfShomateRange)?;

    let [a, b, c, d, e, f, g] = coeffs;
    let t = temperature_k / 1000.0;
    let enthalpy_kj_mol = a * t + b * t.powi(2) / 2.0 + c * t.powi(3) / 3.0
        + d * t.powi(4) / 4.0
        - e / t
        + f
        + H2_H_298_MINUS_H_0_KJ_MOL;
    let entropy_j_mol_k = a * t.ln() + b * t + c * t.powi(2) / 2.0 + d * t.powi(3) / 3.0
        - e / (2.0 * t.powi(2))
        + g;
    let standard_ev = (enthalpy_kj_mol - temperature_k * entropy_j_mol_k / 1000.0) * EV_PER_KJ_MOL;
    Ok(standard_ev + K_B_EV_K * temperature_k * pressure_bar.ln())
}

pub fn dft_anchor_offset_ev(
    reference_barriers_ev: &[f64],
    predicted_barriers_ev: &[f64],
    temperature_k: f64,
) -> Result<f64, BenchmarkError> {
    let ref_eff = effective_barrier_ev(reference_barriers_ev, temperature_k)?;
    let pred_eff = effective_barrier_ev(predicted_barriers_ev, temperature_k)?;
    Ok(ref_eff - pred_eff)
}

pub fn roc_auc(labels: &[bool], scores: &[f64]) -> Result<f64, BenchmarkError> {
    let pos: Vec<f64> = labels
        .iter()
        .zip(scores)
        .filter(|(&l, _)| l)
        .map(|(_, &s)| s)
        .collect();
    let neg: Vec<f64> = labels
        .iter()
        .zip(scores)
        .filter(|(&l, _)| !l)
        .map(|(_, &s)| s)
        .collect();
    if pos.is_empty() || neg.is_empty() {
        return Err(BenchmarkError::DegenerateLabels);
    }
    let mut wins = 0.0_f64;
    for &p in &pos {
        for &n in &neg {
            if p > n {
                wins += 1.0;
            } else if p == n {
                wins += 0.5;
            }
        }
    }
    Ok(wins / ((pos.len() * neg.len()) as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shomate_and_rate_average_sanity() {
        let mu_1000 = h2_chemical_potential_ev(1000.0, 1.0).unwrap();
        assert!(mu_1000 < 0.0);
        let eff = effective_barrier_ev(&[0.5, 0.7, 0.9], 1000.0).unwrap();
        assert!(eff > 0.5 && eff < 0.7);
        assert!(roc_auc(&[true, false, true, false], &[0.9, 0.1, 0.8, 0.2]).unwrap() == 1.0);
    }
}
