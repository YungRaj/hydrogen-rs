//! Dimensioned, non-pruning NTEC mechanics estimates.

use thiserror::Error;

/// Validation errors for NTEC mechanical collision and detachment estimates.
#[derive(Debug, Error, PartialEq)]
pub enum NtecMechanicsError {
    /// Shear rate, particle diameter, or number density was non-positive.
    #[error("shear rate, diameter, and number density must be positive")]
    NonPositiveCollisionInputs,
    /// Effective mass, shear rate, or particle diameter was non-positive.
    #[error("mass, shear rate, and diameter must be positive")]
    NonPositiveImpactInputs,
    /// Adhesion energy was negative or impact energy / contact area was non-positive.
    #[error("adhesion, impact energy, and contact area are invalid")]
    InvalidDetachmentInputs,
}

/// Estimate shear-induced particle collision frequency per unit volume (`[1/(m^3*s)]`).
pub fn collision_events_per_volume_s(
    shear_rate_s: f64,
    particle_diameter_m: f64,
    number_density_m3: f64,
) -> Result<f64, NtecMechanicsError> {
    if shear_rate_s <= 0.0 || particle_diameter_m <= 0.0 || number_density_m3 <= 0.0 {
        return Err(NtecMechanicsError::NonPositiveCollisionInputs);
    }
    Ok((4.0 / 3.0) * shear_rate_s * particle_diameter_m.powi(3) * number_density_m3.powi(2))
}

/// Estimate characteristic shear-driven particle impact energy in joules (`[J]`).
pub fn impact_energy_j(
    effective_mass_kg: f64,
    shear_rate_s: f64,
    particle_diameter_m: f64,
) -> Result<f64, NtecMechanicsError> {
    if effective_mass_kg <= 0.0 || shear_rate_s <= 0.0 || particle_diameter_m <= 0.0 {
        return Err(NtecMechanicsError::NonPositiveImpactInputs);
    }
    Ok(0.5 * effective_mass_kg * (shear_rate_s * particle_diameter_m).powi(2))
}

/// Compute Boltzmann-like carbon detachment probability from impact vs. adhesion energy.
pub fn detachment_probability(
    adhesion_energy_j_m2: f64,
    impact_energy_j_value: f64,
    contact_area_m2: f64,
) -> Result<f64, NtecMechanicsError> {
    if adhesion_energy_j_m2 < 0.0 || impact_energy_j_value <= 0.0 || contact_area_m2 <= 0.0 {
        return Err(NtecMechanicsError::InvalidDetachmentInputs);
    }
    let impact_energy_density = impact_energy_j_value / contact_area_m2;
    Ok((-adhesion_energy_j_m2 / impact_energy_density).exp())
}
