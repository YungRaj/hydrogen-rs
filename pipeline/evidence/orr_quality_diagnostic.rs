//! ORR DFT quality diagnostic checks.

/// Compute the absolute deviation (`[eV]`) from the universal ORR scaling relation `dG_OOH = dG_OH + 3.20 eV`.
pub fn orr_scaling_residual_ev(dg_ooh: f64, dg_oh: f64) -> f64 {
    // Universal ORR scaling: dG_OOH ≈ dG_OH + 3.20 eV
    (dg_ooh - (dg_oh + 3.20)).abs()
}
