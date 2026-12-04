//! Periodic-boundary-safe ORR surface site enumeration.

use crate::screening::structure_builders::Structure;

/// Compute minimum-image periodic-boundary-safe centroid for surface site indices.
pub fn pbc_site_centroid(structure: &Structure, site_indices: &[usize]) -> [f64; 3] {
    if site_indices.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let ref_pos = structure.atoms[site_indices[0]].position;
    let lx = structure.cell[0][0].max(1e-6);
    let ly = structure.cell[1][1].max(1e-6);
    let mut sum = [0.0_f64; 3];
    for &idx in site_indices {
        let pos = structure.atoms[idx].position;
        let mut dx = pos[0] - ref_pos[0];
        let mut dy = pos[1] - ref_pos[1];
        if structure.pbc[0] {
            dx -= lx * (dx / lx).round();
        }
        if structure.pbc[1] {
            dy -= ly * (dy / ly).round();
        }
        sum[0] += ref_pos[0] + dx;
        sum[1] += ref_pos[1] + dy;
        sum[2] += pos[2];
    }
    let n = site_indices.len() as f64;
    [sum[0] / n, sum[1] / n, sum[2] / n]
}
