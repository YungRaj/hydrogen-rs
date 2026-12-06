//! Surface adsorption coking metrics, stability routing, nanoparticle dispersion, and batched evaluation.

use crate::screening::structure_builders::Structure;
use rayon::prelude::*;

/// Trait for surface potential energy calculators operating on `Structure` geometries.
pub trait SurfaceEnergyCalculator {
    /// Compute the total potential energy `[eV]` of `structure`.
    fn potential_energy_ev(&self, structure: &Structure) -> f64;
}

/// Compute the slab coking index `ΔE_C - 2 * ΔE_H` `[eV]` from carbon and hydrogen adsorption energies.
pub fn coking_index_ev(de_c_ev: f64, de_h_ev: f64) -> f64 {
    de_c_ev - 2.0 * de_h_ev
}

/// Select `segregation_ev` for slab/alloy classes or `binding_ev` for molecular/cavity classes `[eV]`.
pub fn stability_metric_ev(material_class: &str, segregation_ev: f64, binding_ev: f64) -> f64 {
    match material_class {
        "SolidCatalyst" | "MoltenMetal" | "HEA" | "SAA" | "SupportedNanoparticle"
        | "Perovskite" | "Spinel" | "MAXPhase" | "MXene" | "MetalHydride" => segregation_ev,
        "SAC" | "DAC" | "MOF" | "COF" | "MetalFreeCarbon" => binding_ev,
        _ => binding_ev,
    }
}

/// Estimate the surface-to-bulk atomic dispersion fraction for a nanoparticle of `diameter_nm` `[nm]`.
pub fn dispersion_fraction(diameter_nm: f64) -> f64 {
    if diameter_nm <= 0.0 {
        return 1.0;
    }
    (0.9 / diameter_nm).clamp(0.02, 1.0)
}

/// Evaluate `eval_fn` in parallel over `structures` via `rayon` and return scalar energies or scores.
pub fn evaluate_batch<F>(structures: &[Structure], eval_fn: F) -> Vec<f64>
where
    F: Fn(&Structure) -> f64 + Sync + Send,
{
    structures.par_iter().map(eval_fn).collect()
}
