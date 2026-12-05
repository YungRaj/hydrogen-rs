//! Molten alloy AIMD / MLIP MD trajectory diagnostics.

/// Compute the arithmetic mean atomic displacement in Angstroms (`[A]`), returning `0.0` when empty.
pub fn mean_displacement_a(displacements: &[f64]) -> f64 {
    if displacements.is_empty() {
        return 0.0;
    }
    displacements.iter().sum::<f64>() / (displacements.len() as f64)
}
