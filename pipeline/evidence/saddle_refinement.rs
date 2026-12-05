//! Saddle-point refinement frequency checks for NEB transition states.

/// Return `true` when `frequencies_cm1` (`[cm^-1]`) contains exactly one imaginary (negative) mode.
pub fn is_valid_first_order_saddle(frequencies_cm1: &[f64]) -> bool {
    frequencies_cm1.iter().filter(|&&f| f < 0.0).count() == 1
}
