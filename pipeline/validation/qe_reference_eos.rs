//! Quantum ESPRESSO reference Equation-of-State (EOS) bulk lattice validation.

/// Evaluate the third-order Birch-Murnaghan isothermal equation of state energy at volume `v`.
pub fn birch_murnaghan_energy(v: f64, e0: f64, v0: f64, b0: f64, bp: f64) -> f64 {
    let eta = (v0 / v).powf(2.0 / 3.0);
    let term = eta - 1.0;
    e0 + (9.0 * v0 * b0 / 16.0) * (term.powi(3) * bp + term.powi(2) * (6.0 - 4.0 * eta))
}
