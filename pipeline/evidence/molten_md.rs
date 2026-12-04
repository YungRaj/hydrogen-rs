//! Molten alloy AIMD / MLIP MD trajectory diagnostics.

pub fn mean_displacement_a(displacements: &[f64]) -> f64 {
    if displacements.is_empty() {
        return 0.0;
    }
    displacements.iter().sum::<f64>() / (displacements.len() as f64)
}
