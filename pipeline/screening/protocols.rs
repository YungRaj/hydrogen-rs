//! Screening protocol traits for calculators and rankers.

use crate::screening::structure_builders::Structure;

/// Trait for surface potential energy calculators operating on `Structure` geometries.
pub trait SurfaceEnergyCalculator {
    /// Compute the total potential energy `[eV]` of `structure`.
    fn potential_energy_ev(&self, structure: &Structure) -> f64;
}
