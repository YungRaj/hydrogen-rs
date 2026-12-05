//! NEB path interpolation and equal-arc preconditioning.

use crate::screening::structure_builders::Structure;

/// Linearly interpolate `n_images` (minimum 2) atomic structures between `initial` and `final_st`.
pub fn interpolate_linear_neb_path(
    initial: &Structure,
    final_st: &Structure,
    n_images: usize,
) -> Vec<Structure> {
    let n = n_images.max(2);
    let mut images = Vec::with_capacity(n);
    for img in 0..n {
        let t = (img as f64) / ((n - 1) as f64);
        let mut st = initial.clone();
        for (a_i, a_f) in st.atoms.iter_mut().zip(&final_st.atoms) {
            for k in 0..3 {
                a_i.position[k] = a_i.position[k] + t * (a_f.position[k] - a_i.position[k]);
            }
        }
        images.push(st);
    }
    images
}
