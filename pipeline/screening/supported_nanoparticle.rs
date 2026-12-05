//! Supported nanoparticle geometry & dispersion helpers.

/// Estimate the surface-to-bulk atomic dispersion fraction for a nanoparticle of `diameter_nm` `[nm]`.
pub fn dispersion_fraction(diameter_nm: f64) -> f64 {
    if diameter_nm <= 0.0 {
        return 1.0;
    }
    (0.9 / diameter_nm).clamp(0.02, 1.0)
}
