//! Catalyst-independent CH4 ⇌ C(gr) + 2 H2 equilibrium checks and conversion helpers.

use thiserror::Error;

/// From TURQUOISE_HYDROGEN.md — X_CH4 at 1 bar for CH4 ⇌ C(s) + 2 H2.
pub const TABULATED_X_CH4_1BAR: &[(f64, f64)] = &[
    (773.15, 0.385),
    (900.00, 0.684),
    (1000.00, 0.842),
    (1100.00, 0.927),
    (1200.00, 0.967),
    (1300.00, 0.985),
    (1400.00, 0.993),
];

const X_EQ_RANGE_TOL_K: f64 = 1e-6;

/// Validation errors for thermodynamic equilibrium and tracer-conversion calculations.
#[derive(Debug, Error, PartialEq)]
pub enum EquilibriumError {
    /// Temperature falls outside the tabulated `[t_low, t_high]` range or is non-finite.
    #[error(
        "T={t_k} K is outside the tabulated X_eq range [{t_low}, {t_high}] K; \
         extend TABULATED_X_CH4_1BAR rather than extrapolating"
    )]
    TemperatureOutOfRange {
        /// Requested temperature `[K]`.
        t_k: f64,
        /// Lower bound of the tabulated range `[K]`.
        t_low: f64,
        /// Upper bound of the tabulated range `[K]`.
        t_high: f64,
    },

    /// Pressure is non-positive or non-finite.
    #[error("P_Pa={p_pa} must be positive")]
    NonPositivePressure {
        /// Supplied pressure `[Pa]`.
        p_pa: f64,
    },

    /// Inlet methane mole fraction is outside `(0, 1]` or non-finite.
    #[error("y_ch4_0={y_ch4_0} must lie in (0, 1]")]
    InvalidInletMoleFraction {
        /// Supplied inlet methane mole fraction.
        y_ch4_0: f64,
    },

    /// Argon tracer is absent or non-positive in the feed or outlet gas.
    #[error(
        "Ar tracer conversion requires Ar in the feed and the current gas; \
         solids reactors must keep an inert mole-fraction tracer"
    )]
    MissingArgonTracer,
}

/// Interpolate the tabulated 1-bar CH4 equilibrium conversion at `t_k`.
///
/// Uses piecewise-linear interpolation between neighbouring points; temperatures
/// outside `[773.15, 1400.00]` K (beyond `1e-6` K tolerance) or non-finite values
/// are rejected.
pub fn interpolate_x_eq(t_k: f64) -> Result<f64, EquilibriumError> {
    let t_low = TABULATED_X_CH4_1BAR[0].0;
    let t_high = TABULATED_X_CH4_1BAR[TABULATED_X_CH4_1BAR.len() - 1].0;
    if !t_k.is_finite() || t_k < t_low - X_EQ_RANGE_TOL_K || t_k > t_high + X_EQ_RANGE_TOL_K {
        return Err(EquilibriumError::TemperatureOutOfRange { t_k, t_low, t_high });
    }
    let temperature = t_k.clamp(t_low, t_high);
    for pair in TABULATED_X_CH4_1BAR.windows(2) {
        let (t0, x0) = pair[0];
        let (t1, x1) = pair[1];
        if temperature <= t1 {
            if (temperature - t0).abs() <= 1e-12 {
                return Ok(x0);
            }
            if (temperature - t1).abs() <= 1e-12 {
                return Ok(x1);
            }
            // Van 't Hoff piecewise-linear interpolation of ln(K_p) in 1/T (exact at endpoints).
            let kp0 = 4.0 * x0 * x0 / (1.0 - x0 * x0).max(1e-15);
            let kp1 = 4.0 * x1 * x1 / (1.0 - x1 * x1).max(1e-15);
            let w = (1.0 / temperature - 1.0 / t0) / (1.0 / t1 - 1.0 / t0);
            let kp = (kp0.ln() + w * (kp1.ln() - kp0.ln())).exp();
            return Ok((kp / (4.0 + kp)).sqrt().clamp(0.0, 1.0));
        }
    }
    Ok(TABULATED_X_CH4_1BAR[TABULATED_X_CH4_1BAR.len() - 1].1)
}

/// Compute pressure- and dilution-adjusted CH4 equilibrium conversion.
///
/// Derives `K_p(T) = 4 x_1^2 / (1 - x_1^2)` at `P_ref = 1 bar` from
/// `x_1 = interpolate_x_eq(t_k)`, then solves the exact stoichiometry
/// `CH4(g) <=> C(gr) + 2 H2(g)` at arbitrary `p_pa` and `y_ch4_0`.
pub fn equilibrium_ch4_conversion_tp(
    t_k: f64,
    p_pa: f64,
    y_ch4_0: f64,
) -> Result<f64, EquilibriumError> {
    if !p_pa.is_finite() || p_pa <= 0.0 {
        return Err(EquilibriumError::NonPositivePressure { p_pa });
    }
    if !y_ch4_0.is_finite() || y_ch4_0 <= 0.0 || y_ch4_0 > 1.0 {
        return Err(EquilibriumError::InvalidInletMoleFraction { y_ch4_0 });
    }
    let x1 = interpolate_x_eq(t_k)?;
    if x1 <= 0.0 {
        return Ok(0.0);
    }
    if x1 >= 1.0 {
        return Ok(1.0);
    }
    let kp_1bar = 4.0 * (x1 * x1) / (1.0 - x1 * x1).max(1e-15);
    let r = kp_1bar * (100_000.0 / p_pa);
    if !r.is_finite() {
        return Ok(1.0);
    }
    if r <= 0.0 {
        return Ok(0.0);
    }
    // Solve y0*(4 + r)*X^2 + r*(1 - y0)*X - r = 0 using cancellation-free Citardauq root.
    let a = y_ch4_0 * (4.0 + r);
    let b = r * (1.0 - y_ch4_0);
    let disc = b * b + 4.0 * a * r;
    let x_eq = if !disc.is_finite() {
        1.0
    } else {
        let denom = b + disc.sqrt();
        if denom > 0.0 { (2.0 * r) / denom } else { 0.0 }
    };
    Ok(x_eq.clamp(0.0, 1.0))
}

/// Extent of `CH4 -> C(s) + 2 H2` from a `CH4/H2/inert` gas.
///
/// Exact only when H2 comes from that stoichiometry.
pub fn ch4_conversion_from_mole_fractions(x_ch4: f64, x_h2: f64) -> f64 {
    if !x_ch4.is_finite() || !x_h2.is_finite() || x_ch4 < 0.0 || x_h2 < 0.0 {
        return 0.0;
    }
    let denom = x_ch4 + 0.5 * x_h2;
    if denom <= 0.0 {
        return 0.0;
    }
    (1.0 - x_ch4 / denom).clamp(0.0, 1.0)
}

/// CH4 conversion from an inert Ar tracer. Exact for any gas-C fate.
///
/// `X = 1 - (x_CH4 / x_Ar) / (x_CH4,0 / x_Ar,0)`.
pub fn ch4_conversion_from_argon_tracer(
    x_ch4: f64,
    x_ar: f64,
    x_ch4_feed: f64,
    x_ar_feed: f64,
) -> Result<f64, EquilibriumError> {
    if !x_ch4.is_finite()
        || !x_ar.is_finite()
        || !x_ch4_feed.is_finite()
        || !x_ar_feed.is_finite()
        || x_ch4 < 0.0
        || x_ar_feed <= 0.0
        || x_ar <= 0.0
        || x_ch4_feed <= 0.0
    {
        return Err(EquilibriumError::MissingArgonTracer);
    }
    let ratio0 = x_ch4_feed / x_ar_feed;
    let ratio = x_ch4 / x_ar;
    Ok((1.0 - ratio / ratio0).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabulated_endpoints_and_interpolation() {
        assert!((interpolate_x_eq(773.15).unwrap() - 0.385).abs() < 1e-12);
        assert!((interpolate_x_eq(1400.0).unwrap() - 0.993).abs() < 1e-12);
        // Van 't Hoff ln(K_p) interpolation in 1/T between 900 (0.684) and 1000 (0.842) K
        // is strictly above the linear midpoint (0.763) on the concave upper branch (~0.7749).
        let x950 = interpolate_x_eq(950.0).unwrap();
        assert!(x950 > 0.774 && x950 < 0.776, "x950={x950}");
        assert!(interpolate_x_eq(700.0).is_err());
        assert!(interpolate_x_eq(1500.0).is_err());
        assert!(interpolate_x_eq(f64::NAN).is_err());
    }

    #[test]
    fn tp_conversion_recovers_1bar_pure_ch4() {
        for &(t_k, x_tab) in TABULATED_X_CH4_1BAR {
            let x_calc = equilibrium_ch4_conversion_tp(t_k, 100_000.0, 1.0).unwrap();
            assert!((x_calc - x_tab).abs() < 1e-12, "T={t_k}: {x_calc} vs {x_tab}");
        }
    }

    #[test]
    fn tp_conversion_le_chatelier_pressure_and_dilution() {
        let x_1bar = equilibrium_ch4_conversion_tp(1000.0, 100_000.0, 1.0).unwrap();
        let x_10bar = equilibrium_ch4_conversion_tp(1000.0, 1_000_000.0, 1.0).unwrap();
        let x_diluted = equilibrium_ch4_conversion_tp(1000.0, 100_000.0, 0.25).unwrap();
        assert!(x_10bar < x_1bar, "higher P should lower CH4 conversion");
        assert!(x_diluted > x_1bar, "inert dilution should raise CH4 conversion");
    }
}
