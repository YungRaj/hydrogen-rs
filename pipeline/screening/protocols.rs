//! Screening protocol traits for calculators and rankers.

use crate::screening::structure_builders::Structure;

pub trait SurfaceEnergyCalculator {
    fn potential_energy_ev(&self, structure: &Structure) -> f64;
}
