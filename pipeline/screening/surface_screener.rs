//! Surface stability metric routing (segregation energy for slabs vs binding energy for cavities).

/// Select `segregation_ev` for slab/alloy classes or `binding_ev` for molecular/cavity classes `[eV]`.
pub fn stability_metric_ev(material_class: &str, segregation_ev: f64, binding_ev: f64) -> f64 {
    match material_class {
        "SolidCatalyst" | "MoltenMetal" | "HEA" | "SAA" | "SupportedNanoparticle"
        | "Perovskite" | "Spinel" | "MAXPhase" | "MXene" | "MetalHydride" => segregation_ev,
        "SAC" | "DAC" | "MOF" | "COF" | "MetalFreeCarbon" => binding_ev,
        _ => binding_ev,
    }
}
