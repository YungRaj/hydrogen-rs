//! Solver handoff integrity checks (pristine case hashing & coupling validation).

use crate::io::hashing::bytes_sha256;

/// Compute the lowercase hexadecimal SHA-256 digest of `bytes`.
pub fn sha256(bytes: &[u8]) -> String {
    bytes_sha256(bytes)
}

/// Verify that `residual_relative` is finite and within positive `tolerance_relative`.
pub fn validate_coupling_state(residual_relative: f64, tolerance_relative: f64) -> bool {
    residual_relative.is_finite()
        && tolerance_relative.is_finite()
        && tolerance_relative > 0.0
        && residual_relative <= tolerance_relative
}
