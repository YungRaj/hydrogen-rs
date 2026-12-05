//! Structural relaxation convergence checks.

/// Return `true` if every atomic force vector is finite and has Euclidean norm `<= fmax_ev_a` `[eV/A]`.
pub fn is_force_converged(forces_ev_a: &[[f64; 3]], fmax_ev_a: f64) -> bool {
    forces_ev_a.iter().all(|f| {
        let norm = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        norm.is_finite() && norm <= fmax_ev_a
    })
}
