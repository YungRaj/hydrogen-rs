//! Pure-Rust crystallography and catalyst geometry builders (replaces ASE `build`/`Atoms`).

use std::fmt::Write as _;
use std::path::Path;
use thiserror::Error;

/// Single atom within an atomic `Structure`.
#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    /// Chemical element symbol (e.g., `"Ni"`, `"C"`).
    pub symbol: String,
    /// Cartesian coordinates `[x, y, z]` in `[Angstrom]`.
    pub position: [f64; 3],
    /// Whether the atom is constrained during structural relaxation.
    pub fixed: bool,
    /// Initial collinear magnetic moment `[mu_B]`.
    pub magmom: f64,
}

/// Periodic or non-periodic atomic structure with lattice vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct Structure {
    /// Atoms comprising the simulation cell.
    pub atoms: Vec<Atom>,
    /// 3x3 simulation cell matrix with row lattice vectors `[Angstrom]`.
    pub cell: [[f64; 3]; 3],
    /// Periodic boundary condition flags along `[a, b, c]`.
    pub pbc: [bool; 3],
}

/// Errors returned when constructing catalyst crystal or slab structures.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum StructureError {
    /// Element symbol has no registered equilibrium lattice constant.
    #[error("unknown element symbol for lattice builder: {0}")]
    UnknownElement(String),
    /// Slab supercell repeat counts or layer count are zero.
    #[error("invalid slab dimensions ({nx}, {ny}, {layers})")]
    InvalidDimensions {
        /// Supercell repeat count along the first surface vector.
        nx: usize,
        /// Supercell repeat count along the second surface vector.
        ny: usize,
        /// Number of atomic layers along the surface normal.
        layers: usize,
    },
}

/// Experimental/DFT equilibrium lattice constant `a` `[Angstrom]` and crystal type.
pub fn lattice_constant_a(symbol: &str) -> Option<(f64, &'static str)> {
    match symbol {
        "Ni" => Some((3.524, "fcc")),
        "Cu" => Some((3.615, "fcc")),
        "Pt" => Some((3.924, "fcc")),
        "Pd" => Some((3.891, "fcc")),
        "Rh" => Some((3.803, "fcc")),
        "Ir" => Some((3.839, "fcc")),
        "Au" => Some((4.078, "fcc")),
        "Ag" => Some((4.085, "fcc")),
        "Al" => Some((4.050, "fcc")),
        "Ca" => Some((5.588, "fcc")),
        "Sr" => Some((6.085, "fcc")),
        "Ce" => Some((5.161, "fcc")),
        "Yb" => Some((5.485, "fcc")),
        "Pb" => Some((4.950, "fcc")),
        "Fe" => Some((2.866, "bcc")),
        "Cr" => Some((2.885, "bcc")),
        "Mo" => Some((3.147, "bcc")),
        "W" => Some((3.165, "bcc")),
        "V" => Some((3.024, "bcc")),
        "Nb" => Some((3.300, "bcc")),
        "Ta" => Some((3.301, "bcc")),
        "Li" => Some((3.510, "bcc")),
        "Na" => Some((4.291, "bcc")),
        "K" => Some((5.328, "bcc")),
        "Rb" => Some((5.585, "bcc")),
        "Cs" => Some((6.141, "bcc")),
        "Ba" => Some((5.023, "bcc")),
        "Eu" => Some((4.581, "bcc")),
        "Mn" => Some((2.890, "bcc")),
        "Co" => Some((2.507, "hcp")),
        "Ru" => Some((2.706, "hcp")),
        "Ti" => Some((2.951, "hcp")),
        "Zr" => Some((3.232, "hcp")),
        "Hf" => Some((3.196, "hcp")),
        "Zn" => Some((2.665, "hcp")),
        "Cd" => Some((2.979, "hcp")),
        "Mg" => Some((3.209, "hcp")),
        "Be" => Some((2.286, "hcp")),
        "Sc" => Some((3.309, "hcp")),
        "Y" => Some((3.648, "hcp")),
        "Re" => Some((2.761, "hcp")),
        "Os" => Some((2.734, "hcp")),
        "Tl" => Some((3.457, "hcp")),
        "La" => Some((3.774, "hcp")),
        "Pr" => Some((3.672, "hcp")),
        "Nd" => Some((3.658, "hcp")),
        "Sm" => Some((3.629, "hcp")),
        "Gd" => Some((3.634, "hcp")),
        "Dy" => Some((3.590, "hcp")),
        "Er" => Some((3.559, "hcp")),
        "Ga" => Some((4.519, "fcc")),
        "Sn" => Some((5.831, "bcc")),
        "Bi" => Some((4.546, "fcc")),
        "In" => Some((4.598, "fcc")),
        "Sb" => Some((4.507, "fcc")),
        "Te" => Some((4.457, "hcp")),
        "Si" => Some((3.840, "fcc")),
        "Ge" => Some((3.995, "fcc")),
        "As" => Some((4.130, "fcc")),
        "Se" => Some((4.366, "hcp")),
        "B" => Some((3.480, "fcc")),
        _ => None,
    }
}

/// Return the default initial magnetic moment `[mu_B]` for element `symbol`.
pub fn default_magmom(symbol: &str) -> f64 {
    match symbol {
        "Fe" => 2.2,
        "Co" => 1.7,
        "Ni" => 0.6,
        "Cr" => 1.0,
        "Mn" => 2.0,
        "V" => 0.6,
        "Gd" => 7.0,
        "Eu" => 6.0,
        "Dy" => 5.0,
        "Nd" => 3.0,
        "Er" => 3.0,
        "Pr" => 2.0,
        "Sm" => 1.5,
        _ => 0.0,
    }
}

/// Convert equilibrium lattice constant `a` `[Angstrom]` and crystal structure label
/// into close-packed nearest-neighbor distance `d_nn` and interlayer spacing `d_layer`.
pub fn close_packed_spacings(a: f64, crystal: &str) -> (f64, f64) {
    let d_nn = match crystal {
        "fcc" => a / 2.0_f64.sqrt(),
        "bcc" => a * 3.0_f64.sqrt() / 2.0,
        "hcp" => a,
        _ => a / 2.0_f64.sqrt(),
    };
    // Ideal close-packed interlayer spacing d_layer = d_nn * sqrt(2/3) (equals a/sqrt(3) for FCC)
    let d_layer = d_nn * (2.0_f64 / 3.0_f64).sqrt();
    (d_nn, d_layer)
}

/// Build an FCC(111) close-packed surface slab with `vacuum_a` Angstrom vacuum along z.
///
/// For BCC and HCP elements, `a` is converted to the true nearest-neighbor distance `d_nn`
/// before constructing the close-packed hexagonal layers so bonds are never compressed.
pub fn build_fcc111_slab(
    symbol: &str,
    nx: usize,
    ny: usize,
    layers: usize,
    vacuum_a: f64,
) -> Result<Structure, StructureError> {
    if nx == 0 || ny == 0 || layers == 0 || !vacuum_a.is_finite() || vacuum_a <= 0.0 {
        return Err(StructureError::InvalidDimensions { nx, ny, layers });
    }
    let (a, crystal) = lattice_constant_a(symbol)
        .ok_or_else(|| StructureError::UnknownElement(symbol.to_owned()))?;
    let (d_nn, d_layer) = close_packed_spacings(a, crystal);

    let v1 = [d_nn, 0.0, 0.0];
    let v2 = [0.5 * d_nn, 0.5 * 3.0_f64.sqrt() * d_nn, 0.0];
    let mut atoms = Vec::with_capacity(nx * ny * layers);
    let mag = default_magmom(symbol);
    let fix_layers = layers / 2;

    for l in 0..layers {
        let shift_x = ((l % 3) as f64) * (d_nn / 2.0);
        let shift_y = ((l % 3) as f64) * (d_nn / (2.0 * 3.0_f64.sqrt()));
        let z = (l as f64) * d_layer;
        for ix in 0..nx {
            for iy in 0..ny {
                let x = (ix as f64) * v1[0] + (iy as f64) * v2[0] + shift_x;
                let y = (iy as f64) * v2[1] + shift_y;
                atoms.push(Atom {
                    symbol: symbol.to_owned(),
                    position: [x, y, z],
                    fixed: l < fix_layers,
                    magmom: mag,
                });
            }
        }
    }

    let total_z = ((layers.saturating_sub(1)) as f64) * d_layer + vacuum_a;
    Ok(Structure {
        atoms,
        cell: [
            [(nx as f64) * v1[0], 0.0, 0.0],
            [(ny as f64) * v2[0], (ny as f64) * v2[1], 0.0],
            [0.0, 0.0, total_z],
        ],
        pbc: [true, true, false],
    })
}

/// Standard valence electron concentration (VEC) for alloy phase prediction (Guo et al. 2011).
pub fn valence_electron_count(symbol: &str) -> Option<f64> {
    Some(match symbol {
        "Li" | "Na" | "K" | "Rb" | "Cs" => 1.0,
        "Mg" | "Ca" | "Sr" | "Ba" => 2.0,
        "Sc" | "Y" | "La" | "Ce" | "Al" | "Ga" | "In" | "Tl" | "B" => 3.0,
        "Ti" | "Zr" | "Hf" | "Si" | "Ge" | "Sn" | "Pb" | "C" => 4.0,
        "V" | "Nb" | "Ta" | "N" | "P" | "As" | "Sb" | "Bi" => 5.0,
        "Cr" | "Mo" | "W" => 6.0,
        "Mn" | "Re" => 7.0,
        "Fe" | "Ru" | "Os" => 8.0,
        "Co" | "Rh" | "Ir" => 9.0,
        "Ni" | "Pd" | "Pt" => 10.0,
        "Cu" | "Ag" | "Au" => 11.0,
        "Zn" | "Cd" | "Hg" => 12.0,
        _ => return None,
    })
}

/// Build a primitive BCC(110) surface slab (`nx x ny` rhombic cells, `layers` ABAB layers,
/// `vacuum_a` Angstrom vacuum along `z`) with exact nearest-neighbor distance `d_nn = a*sqrt(3)/2`
/// and interlayer spacing `d_layer = a/sqrt(2)`.
pub fn build_bcc110_slab(
    symbol: &str,
    nx: usize,
    ny: usize,
    layers: usize,
    vacuum_a: f64,
) -> Result<Structure, StructureError> {
    if nx == 0 || ny == 0 || layers == 0 || !vacuum_a.is_finite() || vacuum_a <= 0.0 {
        return Err(StructureError::InvalidDimensions { nx, ny, layers });
    }
    let (a, crystal) = lattice_constant_a(symbol)
        .ok_or_else(|| StructureError::UnknownElement(symbol.to_owned()))?;
    let a_bcc = if crystal == "bcc" {
        a
    } else {
        2.0 * close_packed_spacings(a, crystal).0 / 3.0_f64.sqrt()
    };
    let d_layer = a_bcc / 2.0_f64.sqrt();
    let v1 = [a_bcc, 0.0, 0.0];
    let v2 = [0.5 * a_bcc, d_layer, 0.0];
    let mut atoms = Vec::with_capacity(nx * ny * layers);
    let mag = default_magmom(symbol);
    let fix_layers = layers / 2;

    for l in 0..layers {
        let shift_x = if l % 2 == 1 { 0.5 * a_bcc } else { 0.0 };
        let z = (l as f64) * d_layer;
        for ix in 0..nx {
            for iy in 0..ny {
                let x = (ix as f64) * v1[0] + (iy as f64) * v2[0] + shift_x;
                let y = (iy as f64) * v2[1];
                atoms.push(Atom {
                    symbol: symbol.to_owned(),
                    position: [x, y, z],
                    fixed: l < fix_layers,
                    magmom: mag,
                });
            }
        }
    }

    let total_z = ((layers.saturating_sub(1)) as f64) * d_layer + vacuum_a;
    Ok(Structure {
        atoms,
        cell: [
            [(nx as f64) * v1[0], 0.0, 0.0],
            [(ny as f64) * v2[0], (ny as f64) * v2[1], 0.0],
            [0.0, 0.0, total_z],
        ],
        pbc: [true, true, false],
    })
}

/// Build the ground-state close-packed surface slab for `symbol`: `BCC(110)` for BCC elements,
/// `FCC(111)` (with crystal-corrected nearest-neighbor spacing) for FCC/HCP elements.
pub fn build_native_metal_slab(
    symbol: &str,
    nx: usize,
    ny: usize,
    layers: usize,
    vacuum_a: f64,
) -> Result<Structure, StructureError> {
    if let Some((_, "bcc")) = lattice_constant_a(symbol) {
        build_bcc110_slab(symbol, nx, ny, layers, vacuum_a)
    } else {
        build_fcc111_slab(symbol, nx, ny, layers, vacuum_a)
    }
}

/// Predict whether an alloy composition prefers `BCC(110)` over `FCC(111)` using Guo et al.
/// valence electron concentration (`VEC < 6.87` => BCC; `6.87 <= VEC < 8.0` => majority BCC).
pub fn prefers_bcc(elements: &[&str]) -> bool {
    let (vec_sum, vec_n) = elements.iter().fold((0.0_f64, 0usize), |(s, c), &el| {
        if let Some(v) = valence_electron_count(el) {
            (s + v, c + 1)
        } else {
            (s, c)
        }
    });
    if vec_n == 0 {
        return false;
    }
    let avg_vec = vec_sum / (vec_n as f64);
    if avg_vec < 6.87 {
        return true;
    }
    if avg_vec >= 8.0 {
        return false;
    }
    let (n_bcc, n_other) = elements.iter().fold((0usize, 0usize), |(b, o), &el| {
        match lattice_constant_a(el).map(|(_, c)| c) {
            Some("bcc") => (b + 1, o),
            Some(_) => (b, o + 1),
            None => (b, o),
        }
    });
    n_bcc > n_other
}

/// Build an equiatomic HEA slab cycling over `elements`, routed to `BCC(110)` or `FCC(111)`
/// via Guo et al. `VEC` (`prefers_bcc`).
///
/// Vegard's-law scaling averages crystal-corrected nearest-neighbor distances `d_nn`
/// over matched elements only, keeping `vacuum_a` unscaled along `z`.
pub fn build_hea_slab(
    elements: &[&str],
    nx: usize,
    ny: usize,
    layers: usize,
    vacuum_a: f64,
) -> Result<Structure, StructureError> {
    if elements.is_empty() {
        return Err(StructureError::UnknownElement("empty".to_owned()));
    }
    let (dnn_sum, matched) = elements.iter().fold((0.0_f64, 0usize), |(s, c), &el| {
        if let Some((a, crystal)) = lattice_constant_a(el) {
            (s + close_packed_spacings(a, crystal).0, c + 1)
        } else {
            (s, c)
        }
    });
    if matched == 0 {
        return Err(StructureError::UnknownElement(elements.join("-")));
    }
    let d_nn_avg = dnn_sum / (matched as f64);
    let (mut base, d_nn_ref) = if prefers_bcc(elements) {
        let (a_fe, _) = lattice_constant_a("Fe").unwrap_or((2.866, "bcc"));
        (
            build_bcc110_slab("Fe", nx, ny, layers, vacuum_a)?,
            a_fe * 3.0_f64.sqrt() / 2.0,
        )
    } else {
        (
            build_fcc111_slab("Ni", nx, ny, layers, vacuum_a)?,
            3.524 / 2.0_f64.sqrt(),
        )
    };
    let scale = d_nn_avg / d_nn_ref;
    let mut max_z = 0.0_f64;
    for (idx, atom) in base.atoms.iter_mut().enumerate() {
        let sym = elements[idx % elements.len()];
        atom.symbol = sym.to_owned();
        atom.magmom = default_magmom(sym);
        atom.position[0] *= scale;
        atom.position[1] *= scale;
        atom.position[2] *= scale;
        if atom.position[2] > max_z {
            max_z = atom.position[2];
        }
    }
    for row in &mut base.cell[..2] {
        for c in row {
            *c *= scale;
        }
    }
    base.cell[2][2] = max_z + vacuum_a;
    Ok(base)
}

/// Build a rocksalt B1 `(100)` `2x2x3` interstitial compound slab (`6 M + 6 X = 12` atoms) for
/// transition-metal carbides, nitrides, phosphides, and borides (`NbC`, `TiC`, `TiN`, `VC`, etc.).
///
/// The lattice parameter `a = 2 * (r_M + r_X)` uses the crystal-corrected metallic radius
/// `0.5 * d_nn(metal)` plus the standard covalent/interstitial radius of `nonmetal`.
pub fn build_rocksalt_100_slab(
    metal: &str,
    nonmetal: &str,
    metal_dopant: Option<&str>,
    vacuum_a: f64,
) -> Structure {
    let r_m = lattice_constant_a(metal)
        .map(|(a, c)| 0.5 * close_packed_spacings(a, c).0)
        .unwrap_or(1.40);
    let r_x = match nonmetal {
        "C" => 0.77,
        "N" => 0.71,
        "B" => 0.84,
        "P" => 1.07,
        _ => 0.77,
    };
    let d_mx = r_m + r_x;
    let a = 2.0 * d_mx;
    let vac = if vacuum_a.is_finite() && vacuum_a > 0.0 {
        vacuum_a
    } else {
        12.0
    };
    let mut atoms = Vec::with_capacity(12);
    let mut top_metal_replaced = false;
    for l in 0..3usize {
        let z = (l as f64) * d_mx;
        let fixed = l == 0;
        for ix in 0..2usize {
            for iy in 0..2usize {
                let is_metal = (ix + iy + l) % 2 == 0;
                let sym = if is_metal {
                    if l == 2 && !top_metal_replaced {
                        if let Some(dop) = metal_dopant.filter(|&d| d != metal) {
                            top_metal_replaced = true;
                            dop
                        } else {
                            metal
                        }
                    } else {
                        metal
                    }
                } else {
                    nonmetal
                };
                atoms.push(Atom {
                    symbol: sym.to_owned(),
                    position: [(ix as f64) * d_mx, (iy as f64) * d_mx, z],
                    fixed,
                    magmom: default_magmom(sym),
                });
            }
        }
    }
    Structure {
        atoms,
        cell: [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, 2.0 * d_mx + vac]],
        pbc: [true, true, false],
    }
}

/// Build a pristine (100% pure carbon, zero heteroatoms) `nx x ny` graphene sheet.
pub fn build_pristine_graphene(nx: usize, ny: usize, vacuum_a: f64) -> Structure {
    let a_cc = 1.42_f64;
    let a_lat = 3.0_f64.sqrt() * a_cc;
    let nx = nx.max(1);
    let ny = ny.max(1);
    let mut atoms = Vec::with_capacity(nx * ny * 2);
    for ix in 0..nx {
        for iy in 0..ny {
            let bx = (ix as f64) * a_lat + (iy as f64) * 0.5 * a_lat;
            let by = (iy as f64) * 1.5 * a_cc;
            for (dx, dy) in [(0.0, 0.0), (0.0, a_cc)] {
                atoms.push(Atom {
                    symbol: "C".to_owned(),
                    position: [bx + dx, by + dy, 0.5 * vacuum_a],
                    fixed: false,
                    magmom: 0.0,
                });
            }
        }
    }
    Structure {
        atoms,
        cell: [
            [(nx as f64) * a_lat, 0.0, 0.0],
            [(ny as f64) * 0.5 * a_lat, (ny as f64) * 1.5 * a_cc, 0.0],
            [0.0, 0.0, vacuum_a],
        ],
        pbc: [true, true, false],
    }
}

/// Build a single-atom catalyst `M-N4` graphene sheet (31-atom `M C26 N4` divacancy).
///
/// Removes the central C–C dimer at `(ix=1, iy=1)`, places `metal` at its midpoint,
/// and substitutes the 4 under-coordinated nearest neighbors with `N` (`d(M-N) = 1.878 A`).
pub fn build_sac_graphene(metal: &str, vacuum_a: f64) -> Structure {
    let a_cc = 1.42_f64;
    let a_lat = 3.0_f64.sqrt() * a_cc;
    let nx = 4usize;
    let ny = 4usize;
    let mut atoms = Vec::with_capacity(nx * ny * 2 - 1);
    let mut placed_metal = false;
    for ix in 0..nx {
        for iy in 0..ny {
            let bx = (ix as f64) * a_lat + (iy as f64) * 0.5 * a_lat;
            let by = (iy as f64) * 1.5 * a_cc;
            for (sub, (dx, dy)) in [(0.0, 0.0), (0.0, a_cc)].into_iter().enumerate() {
                // Remove C-C dimer at (1, 1) and place M at the divacancy midpoint.
                if ix == 1 && iy == 1 {
                    if !placed_metal && sub == 0 {
                        placed_metal = true;
                        atoms.push(Atom {
                            symbol: metal.to_owned(),
                            position: [bx, by + 0.5 * a_cc, 0.5 * vacuum_a],
                            fixed: false,
                            magmom: default_magmom(metal),
                        });
                    }
                    continue;
                }
                // Four exact nearest neighbors of the removed (1, 1) dimer:
                // B(1,0), B(2,0), A(0,2), A(1,2) -> each is 1.878 A from the M midpoint.
                let is_n = matches!(
                    (ix, iy, sub),
                    (1, 0, 1) | (2, 0, 1) | (0, 2, 0) | (1, 2, 0)
                );
                atoms.push(Atom {
                    symbol: if is_n { "N" } else { "C" }.to_owned(),
                    position: [bx + dx, by + dy, 0.5 * vacuum_a],
                    fixed: false,
                    magmom: 0.0,
                });
            }
        }
    }
    Structure {
        atoms,
        cell: [
            [(nx as f64) * a_lat, 0.0, 0.0],
            [(ny as f64) * 0.5 * a_lat, (ny as f64) * 1.5 * a_cc, 0.0],
            [0.0, 0.0, vacuum_a],
        ],
        pbc: [true, true, false],
    }
}

/// Select the preferred top-layer active metal site position (preferring minority dopant if present).
pub fn preferred_top_site(base: &Structure) -> [f64; 3] {
    let metals: Vec<&Atom> = base
        .atoms
        .iter()
        .filter(|a| !matches!(a.symbol.as_str(), "C" | "N" | "H" | "O"))
        .collect();
    let pool: Vec<&Atom> = if metals.is_empty() {
        base.atoms.iter().collect()
    } else {
        metals
    };
    let Some(z_max) = pool.iter().map(|a| a.position[2]).reduce(f64::max) else {
        return [0.0, 0.0, 0.0];
    };
    let top: Vec<&Atom> = pool
        .into_iter()
        .filter(|a| (a.position[2] - z_max).abs() <= 0.35)
        .collect();
    // Prefer the least-frequent metal on the top layer (e.g. dopant or SAC metal).
    let mut counts = std::collections::HashMap::<&str, usize>::new();
    for a in &top {
        *counts.entry(a.symbol.as_str()).or_insert(0) += 1;
    }
    top.into_iter()
        .min_by_key(|a| counts.get(a.symbol.as_str()).copied().unwrap_or(usize::MAX))
        .map(|a| a.position)
        .unwrap_or([0.0, 0.0, 0.0])
}

/// Place an adsorbate atom `adsorbate` atop the preferred top-layer active site at `height_a` `[Angstrom]`.
pub fn add_adsorbate_on_top(base: &Structure, adsorbate: &str, height_a: f64) -> Structure {
    let mut out = base.clone();
    let site_pos = preferred_top_site(&out);
    out.atoms.push(Atom {
        symbol: adsorbate.to_owned(),
        position: [site_pos[0], site_pos[1], site_pos[2] + height_a],
        fixed: false,
        magmom: 0.0,
    });
    out
}

/// Place an adsorbate atom `adsorbate` above a 3-fold hollow (centroid of the preferred top-layer
/// site and its two nearest in-plane periodic top-layer neighbors) at `height_a` `[Angstrom]`.
/// Falls back to an on-top site when fewer than 3 top-layer atoms exist.
pub fn add_adsorbate_hollow(base: &Structure, adsorbate: &str, height_a: f64) -> Structure {
    let mut out = base.clone();
    let anchor = preferred_top_site(&out);
    let top_metals: Vec<[f64; 3]> = out
        .atoms
        .iter()
        .filter(|a| !matches!(a.symbol.as_str(), "C" | "N" | "H" | "O"))
        .filter(|a| (a.position[2] - anchor[2]).abs() <= 0.50)
        .map(|a| a.position)
        .collect();
    if top_metals.len() < 3 {
        return add_adsorbate_on_top(base, adsorbate, height_a);
    }
    let a0 = out.cell[0];
    let a1 = out.cell[1];
    let mut nbrs: Vec<(f64, [f64; 3])> = Vec::new();
    for p in &top_metals {
        for si in -1..=1 {
            if !out.pbc[0] && si != 0 {
                continue;
            }
            for sj in -1..=1 {
                if !out.pbc[1] && sj != 0 {
                    continue;
                }
                let q = [
                    p[0] + (si as f64) * a0[0] + (sj as f64) * a1[0],
                    p[1] + (si as f64) * a0[1] + (sj as f64) * a1[1],
                    p[2] + (si as f64) * a0[2] + (sj as f64) * a1[2],
                ];
                let d2 = (q[0] - anchor[0]).powi(2)
                    + (q[1] - anchor[1]).powi(2)
                    + (q[2] - anchor[2]).powi(2);
                if d2 > 0.25 {
                    nbrs.push((d2, q));
                }
            }
        }
    }
    nbrs.sort_by(|x, y| x.0.total_cmp(&y.0));
    if nbrs.len() < 2 {
        return add_adsorbate_on_top(base, adsorbate, height_a);
    }
    // Pick the first neighbor n1, then the closest n2 that is also non-collinear with n1 (closest to n1).
    let n1 = nbrs[0].1;
    let n2 = nbrs[1..]
        .iter()
        .take(8)
        .min_by(|x, y| {
            let dx = (x.1[0] - n1[0]).powi(2) + (x.1[1] - n1[1]).powi(2);
            let dy = (y.1[0] - n1[0]).powi(2) + (y.1[1] - n1[1]).powi(2);
            dx.total_cmp(&dy)
        })
        .map(|x| x.1)
        .unwrap_or(nbrs[1].1);
    let cx = (anchor[0] + n1[0] + n2[0]) / 3.0;
    let cy = (anchor[1] + n1[1] + n2[1]) / 3.0;
    let cz = (anchor[2] + n1[2] + n2[2]) / 3.0;
    out.atoms.push(Atom {
        symbol: adsorbate.to_owned(),
        position: [cx, cy, cz + height_a],
        fixed: false,
        magmom: 0.0,
    });
    out
}

/// Build an isolated gas-phase molecule (`"H2"`, `"CH4"`, `"O2"`, `"N2"`, `"CO"`, `"CO2"`, `"H2O"`,
/// `"OH"`, `"CH3"`) in a cubic vacuum box `[Angstrom]`.
pub fn build_gas_molecule(formula: &str, box_a: f64) -> Structure {
    let c = 0.5 * box_a;
    let mk = |sym: &str, pos: [f64; 3]| Atom {
        symbol: sym.to_owned(),
        position: pos,
        fixed: false,
        magmom: 0.0,
    };
    let atoms = match formula {
        "H2" => vec![mk("H", [c - 0.37, c, c]), mk("H", [c + 0.37, c, c])],
        "O2" => vec![mk("O", [c - 0.605, c, c]), mk("O", [c + 0.605, c, c])],
        "N2" => vec![mk("N", [c - 0.549, c, c]), mk("N", [c + 0.549, c, c])],
        "CO" => vec![mk("C", [c - 0.564, c, c]), mk("O", [c + 0.564, c, c])],
        "CO2" => vec![
            mk("C", [c, c, c]),
            mk("O", [c - 1.160, c, c]),
            mk("O", [c + 1.160, c, c]),
        ],
        "OH" => vec![mk("O", [c, c, c]), mk("H", [c + 0.970, c, c])],
        "H2O" => vec![
            mk("O", [c, c, c]),
            mk("H", [c + 0.757, c + 0.586, c]),
            mk("H", [c - 0.757, c + 0.586, c]),
        ],
        "CH3" => vec![
            mk("C", [c, c, c]),
            mk("H", [c + 1.079, c, c]),
            mk("H", [c - 0.5395, c + 0.9344, c]),
            mk("H", [c - 0.5395, c - 0.9344, c]),
        ],
        "CH4" => {
            let d = 1.089 / 3.0_f64.sqrt();
            vec![
                mk("C", [c, c, c]),
                mk("H", [c + d, c + d, c + d]),
                mk("H", [c + d, c - d, c - d]),
                mk("H", [c - d, c + d, c - d]),
                mk("H", [c - d, c - d, c + d]),
            ]
        }
        _ => vec![mk(formula, [c, c, c])],
    };
    Structure {
        atoms,
        cell: [[box_a, 0.0, 0.0], [0.0, box_a, 0.0], [0.0, 0.0, box_a]],
        pbc: [false, false, false],
    }
}

/// Build initial (`CH4*` physisorbed) and final (`CH3* + H*` dissociated) structures for C–H NEB.
pub fn build_ch_dissociation_endpoints(slab: &Structure) -> (Structure, Structure) {
    let site = preferred_top_site(slab);
    let hollow = add_adsorbate_hollow(slab, "H", 1.15);
    let mut h_pos = hollow
        .atoms
        .last()
        .map(|a| a.position)
        .unwrap_or([site[0] + 2.40, site[1], site[2] + 1.35]);

    let mut initial = slab.clone();
    let mut final_st = slab.clone();

    let (sx, sy, sz) = (site[0], site[1], site[2]);
    // Physisorbed CH4 above site (M–H ≈ 2.16 A, C–H = 1.09 A)
    let init_ch4 = [
        ("C", [sx, sy, sz + 3.25]),
        ("H", [sx, sy, sz + 2.16]),
        ("H", [sx - 1.03, sy, sz + 3.61]),
        ("H", [sx + 0.51, sy + 0.89, sz + 3.61]),
        ("H", [sx + 0.51, sy - 0.89, sz + 3.61]),
    ];
    // Ensure dissociated H* is at least 2.45 A laterally from CH3* C so it does not clash with H(CH3)
    let dx = h_pos[0] - sx;
    let dy = h_pos[1] - sy;
    let dxy = (dx * dx + dy * dy).sqrt();
    if dxy < 2.35 {
        let (ux, uy) = if dxy > 1e-6 { (dx / dxy, dy / dxy) } else { (1.0, 0.0) };
        h_pos[0] = sx + ux * 2.45;
        h_pos[1] = sy + uy * 2.45;
    }
    // Orient CH3* umbrella with one H pointing away from H* (along -x) to maximize H*–H(CH3) clearance
    let final_ch3_h = [
        ("C", [sx, sy, sz + 2.00]),
        ("H", h_pos),
        ("H", [sx - 1.03, sy, sz + 2.36]),
        ("H", [sx + 0.51, sy + 0.89, sz + 2.36]),
        ("H", [sx + 0.51, sy - 0.89, sz + 2.36]),
    ];
    for (sym, pos) in init_ch4 {
        initial.atoms.push(Atom {
            symbol: sym.to_owned(),
            position: pos,
            fixed: false,
            magmom: 0.0,
        });
    }
    for (sym, pos) in final_ch3_h {
        final_st.atoms.push(Atom {
            symbol: sym.to_owned(),
            position: pos,
            fixed: false,
            magmom: 0.0,
        });
    }
    (initial, final_st)
}

/// Build an `ABO3` `(001)` perovskite slab (alternating `AO` and `BO2` layers with oxygen anions).
pub fn build_perovskite_001_slab(
    a_site: &str,
    b_site: &str,
    b_dopant: Option<&str>,
    vacuum_a: f64,
) -> Structure {
    let a_perov = 3.90_f64;
    let nx = 2usize;
    let ny = 2usize;
    let nz = 2usize;
    let mut atoms = Vec::new();
    let mut doped = false;
    for iz in 0..nz {
        let z_ao = (iz as f64) * a_perov;
        let z_bo2 = z_ao + 0.5 * a_perov;
        for ix in 0..nx {
            for iy in 0..ny {
                let x0 = (ix as f64) * a_perov;
                let y0 = (iy as f64) * a_perov;
                // AO layer: A at corner, O at face center
                atoms.push(Atom {
                    symbol: a_site.to_owned(),
                    position: [x0, y0, z_ao],
                    fixed: iz == 0,
                    magmom: default_magmom(a_site),
                });
                atoms.push(Atom {
                    symbol: "O".to_owned(),
                    position: [x0 + 0.5 * a_perov, y0 + 0.5 * a_perov, z_ao],
                    fixed: iz == 0,
                    magmom: 0.0,
                });
                // BO2 layer: B at body center, two O at edge centers
                let b_sym = if iz == nz - 1 && !doped {
                    if let Some(dop) = b_dopant.filter(|d| !matches!(*d, "None" | "none" | "")) {
                        doped = true;
                        dop
                    } else {
                        b_site
                    }
                } else {
                    b_site
                };
                atoms.push(Atom {
                    symbol: b_sym.to_owned(),
                    position: [x0 + 0.5 * a_perov, y0 + 0.5 * a_perov, z_bo2],
                    fixed: false,
                    magmom: default_magmom(b_sym),
                });
                atoms.push(Atom {
                    symbol: "O".to_owned(),
                    position: [x0 + 0.5 * a_perov, y0, z_bo2],
                    fixed: false,
                    magmom: 0.0,
                });
                atoms.push(Atom {
                    symbol: "O".to_owned(),
                    position: [x0, y0 + 0.5 * a_perov, z_bo2],
                    fixed: false,
                    magmom: 0.0,
                });
            }
        }
    }
    let total_z = (nz as f64 - 0.5) * a_perov + vacuum_a;
    Structure {
        atoms,
        cell: [
            [(nx as f64) * a_perov, 0.0, 0.0],
            [0.0, (ny as f64) * a_perov, 0.0],
            [0.0, 0.0, total_z],
        ],
        pbc: [true, true, false],
    }
}

/// Build a stoichiometric `AB2O4` spinel `(001)` half-cell slab (`Fd-3m`, origin choice 2,
/// `a = 8.08 A`, `u = 0.262`; 4 tetrahedral `A`, 8 octahedral `B`, 16 `O`, `A-O = 1.92 A`, `B-O = 1.93 A`).
pub fn build_spinel_slab(
    a_metal: &str,
    b_metal: &str,
    dopant: Option<&str>,
    vacuum_a: f64,
) -> Structure {
    let a_lat = 8.08_f64;
    let u = 0.262_f64;
    let fcc = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let a_base = [[0.125, 0.125, 0.125], [0.875, 0.875, 0.875]];
    let b_base = [
        [0.5, 0.5, 0.5],
        [0.5, 0.75, 0.75],
        [0.75, 0.5, 0.75],
        [0.75, 0.75, 0.5],
    ];
    let o_half = [
        [u, u, u],
        [u, 0.25 - u, 0.25 - u],
        [0.25 - u, u, 0.25 - u],
        [0.25 - u, 0.25 - u, u],
    ];
    let mut o_base = Vec::with_capacity(8);
    for p in o_half {
        o_base.push(p);
        o_base.push([1.0 - p[0], 1.0 - p[1], 1.0 - p[2]]);
    }
    let clean_dop = dopant.filter(|d| !matches!(*d, "None" | "none" | ""));
    let mut atoms = Vec::with_capacity(28);
    let mut push_sites = |pts: &[[f64; 3]], sym: &str| {
        for p in pts {
            for t in fcc {
                let fx = (p[0] + t[0]).rem_euclid(1.0);
                let fy = (p[1] + t[1]).rem_euclid(1.0);
                let fz = (p[2] + t[2]).rem_euclid(1.0);
                if fz < 0.5 - 1e-6 {
                    atoms.push(Atom {
                        symbol: sym.to_owned(),
                        position: [fx * a_lat, fy * a_lat, fz * a_lat],
                        fixed: fz < 0.15,
                        magmom: if sym == "O" { 0.0 } else { default_magmom(sym) },
                    });
                }
            }
        }
    };
    push_sites(&a_base, a_metal);
    push_sites(&b_base, b_metal);
    push_sites(&o_base, "O");
    if let Some(d) = clean_dop {
        if let Some(top_b) = atoms
            .iter_mut()
            .filter(|a| a.symbol == b_metal && !a.fixed)
            .max_by(|x, y| x.position[2].total_cmp(&y.position[2]))
        {
            top_b.symbol = d.to_owned();
            top_b.magmom = default_magmom(d);
        }
    }
    let max_z = atoms.iter().map(|a| a.position[2]).fold(0.0_f64, f64::max);
    Structure {
        atoms,
        cell: [
            [a_lat, 0.0, 0.0],
            [0.0, a_lat, 0.0],
            [0.0, 0.0, max_z + vacuum_a],
        ],
        pbc: [true, true, false],
    }
}

/// Build a layered hexagonal `M2AX` MAX-phase slab (`M-X-M-A` stoichiometric stacking,
/// proper fractional `2/3` / `1/3` ABAB registries with no overlapping AA stacking).
pub fn build_max_phase_slab(
    m_elem: &str,
    a_elem: &str,
    x_elem: &str,
    m_dopant: Option<&str>,
    vacuum_a: f64,
) -> Structure {
    let a_hex = lattice_constant_a(m_elem)
        .map(|(a, crystal)| close_packed_spacings(a, crystal).0 * 1.03)
        .unwrap_or(3.05);
    let v1 = [a_hex, 0.0, 0.0];
    let v2 = [0.5 * a_hex, 0.5 * 3.0_f64.sqrt() * a_hex, 0.0];
    // Fractional in-plane shifts (f1, f2) matching P6_3/mmc M2AX (e.g. Ti2AlC: M-C ~2.11 A, M-Al ~2.89 A)
    let z_layers = [
        (0.00, 0.0_f64, 0.0_f64, m_elem, true),
        (1.16, 1.0 / 3.0, 1.0 / 3.0, x_elem, true),
        (2.32, 2.0 / 3.0, 2.0 / 3.0, m_elem, false),
        (4.60, 0.0_f64, 0.0_f64, a_elem, false),
    ];
    let clean_dop = m_dopant.filter(|d| !matches!(*d, "None" | "none" | ""));
    let mut atoms = Vec::with_capacity(16);
    let mut doped = false;
    for &(z, f1, f2, sym, fixed) in &z_layers {
        for ix in 0..2usize {
            for iy in 0..2usize {
                let actual_sym = if !fixed && sym == m_elem && !doped {
                    if let Some(d) = clean_dop {
                        doped = true;
                        d
                    } else {
                        sym
                    }
                } else {
                    sym
                };
                let u = (ix as f64) + f1;
                let v = (iy as f64) + f2;
                let x = u * v1[0] + v * v2[0];
                let y = u * v1[1] + v * v2[1];
                atoms.push(Atom {
                    symbol: actual_sym.to_owned(),
                    position: [x, y, z],
                    fixed,
                    magmom: default_magmom(actual_sym),
                });
            }
        }
    }
    Structure {
        atoms,
        cell: [
            [2.0 * v1[0], 0.0, 0.0],
            [2.0 * v2[0], 2.0 * v2[1], 0.0],
            [0.0, 0.0, 4.60 + vacuum_a],
        ],
        pbc: [true, true, false],
    }
}

/// Build a 2D hexagonal `M2XT_x` MXene slab (`M-X-M` trilayer with optional `O`/`F` surface
/// termination and optional single-atom `sac_metal` replacing one top-layer `M` site).
pub fn build_mxene_slab(
    m_elem: &str,
    x_elem: &str,
    termination: Option<&str>,
    sac_metal: Option<&str>,
    vacuum_a: f64,
) -> Structure {
    let a_hex = lattice_constant_a(m_elem)
        .map(|(a, crystal)| close_packed_spacings(a, crystal).0 * 1.02)
        .unwrap_or(3.04);
    let v1 = [a_hex, 0.0, 0.0];
    let v2 = [0.5 * a_hex, 0.5 * 3.0_f64.sqrt() * a_hex, 0.0];
    let term_sym = termination.and_then(|t| match t.trim_start_matches('-') {
        "O" | "OH" | "O2" => Some("O"),
        "F" | "F2" => Some("F"),
        "S" | "S2" => Some("S"),
        _ => None,
    });
    let z_offset = if term_sym.is_some() { 1.05 } else { 0.0 };
    let mut layers: Vec<(f64, f64, f64, &str, bool)> = Vec::new();
    if let Some(t) = term_sym {
        layers.push((0.0, 2.0 / 3.0, 2.0 / 3.0, t, true));
    }
    layers.push((z_offset, 0.0, 0.0, m_elem, true));
    layers.push((z_offset + 1.15, 1.0 / 3.0, 1.0 / 3.0, x_elem, false));
    layers.push((z_offset + 2.30, 2.0 / 3.0, 2.0 / 3.0, m_elem, false));
    if let Some(t) = term_sym {
        layers.push((z_offset + 3.35, 0.0, 0.0, t, false));
    }
    let clean_sac = sac_metal.filter(|d| !matches!(*d, "None" | "none" | ""));
    let mut atoms = Vec::with_capacity(layers.len() * 4);
    let mut doped = false;
    for &(z, f1, f2, sym, fixed) in &layers {
        for ix in 0..2usize {
            for iy in 0..2usize {
                let actual_sym = if !fixed && sym == m_elem && !doped {
                    if let Some(d) = clean_sac {
                        doped = true;
                        d
                    } else {
                        sym
                    }
                } else {
                    sym
                };
                let u = (ix as f64) + f1;
                let v = (iy as f64) + f2;
                atoms.push(Atom {
                    symbol: actual_sym.to_owned(),
                    position: [u * v1[0] + v * v2[0], u * v1[1] + v * v2[1], z],
                    fixed,
                    magmom: default_magmom(actual_sym),
                });
            }
        }
    }
    let max_z = layers.last().map(|l| l.0).unwrap_or(2.30);
    Structure {
        atoms,
        cell: [
            [2.0 * v1[0], 0.0, 0.0],
            [2.0 * v2[0], 2.0 * v2[1], 0.0],
            [0.0, 0.0, max_z + vacuum_a.max(6.0)],
        ],
        pbc: [true, true, false],
    }
}

/// Append an adsorbed `OH*` hydroxyl group atop the active surface atom of `slab`.
pub fn add_oh_adsorbate_on_top(slab: &Structure, o_height_a: f64) -> Structure {
    let mut out = slab.clone();
    let anchor = slab
        .atoms
        .iter()
        .max_by(|a, b| a.position[2].total_cmp(&b.position[2]))
        .map(|a| a.position)
        .unwrap_or([0.0, 0.0, 0.0]);
    let [sx, sy, sz] = anchor;
    let oz = sz + o_height_a;
    out.atoms.push(Atom {
        symbol: "O".to_owned(),
        position: [sx, sy, oz],
        fixed: false,
        magmom: 0.0,
    });
    out.atoms.push(Atom {
        symbol: "H".to_owned(),
        position: [sx + 0.60, sy, oz + 0.77],
        fixed: false,
        magmom: 0.0,
    });
    out
}

/// Append an adsorbed `OOH*` hydroperoxyl intermediate atop the active surface atom of `slab`.
pub fn add_ooh_adsorbate_on_top(slab: &Structure, o_height_a: f64) -> Structure {
    let mut out = slab.clone();
    let anchor = slab
        .atoms
        .iter()
        .max_by(|a, b| a.position[2].total_cmp(&b.position[2]))
        .map(|a| a.position)
        .unwrap_or([0.0, 0.0, 0.0]);
    let [sx, sy, sz] = anchor;
    let oz = sz + o_height_a;
    out.atoms.push(Atom {
        symbol: "O".to_owned(),
        position: [sx, sy, oz],
        fixed: false,
        magmom: 0.0,
    });
    out.atoms.push(Atom {
        symbol: "O".to_owned(),
        position: [sx + 1.15, sy, oz + 0.86],
        fixed: false,
        magmom: 0.0,
    });
    out.atoms.push(Atom {
        symbol: "H".to_owned(),
        position: [sx + 1.85, sy, oz + 0.18],
        fixed: false,
        magmom: 0.0,
    });
    out
}

/// Append an adsorbed `CH3*` methyl group atop the active surface atom of `slab`.
pub fn add_ch3_adsorbate_on_top(slab: &Structure, c_height_a: f64) -> Structure {
    let mut out = slab.clone();
    let anchor = slab
        .atoms
        .iter()
        .max_by(|a, b| a.position[2].total_cmp(&b.position[2]))
        .map(|a| a.position)
        .unwrap_or([0.0, 0.0, 0.0]);
    let [sx, sy, sz] = anchor;
    let cz = sz + c_height_a;
    let hz = cz + 0.36;
    for (sym, pos) in [
        ("C", [sx, sy, cz]),
        ("H", [sx + 1.03, sy, hz]),
        ("H", [sx - 0.515, sy + 0.892, hz]),
        ("H", [sx - 0.515, sy - 0.892, hz]),
    ] {
        out.atoms.push(Atom {
            symbol: sym.to_owned(),
            position: pos,
            fixed: false,
            magmom: 0.0,
        });
    }
    out
}

/// Build a thermally expanded & disordered molten-metal slab (`~4%` liquid volume expansion, mobile surface).
pub fn build_molten_metal_slab(
    host: &str,
    promoter: Option<&str>,
    vacuum_a: f64,
) -> Result<Structure, StructureError> {
    let mut slab = build_fcc111_slab(host, 2, 2, 3, vacuum_a)?;
    // Apply ~4% isotropic liquid-state volume expansion (linear factor = 1.04^(1/3) ≈ 1.01316)
    let expand = 1.04_f64.cbrt();
    let mut max_z = 0.0_f64;
    for (idx, atom) in slab.atoms.iter_mut().enumerate() {
        let jitter_x = (((idx * 37) % 11) as f64 - 5.0) * 0.03;
        let jitter_y = (((idx * 53) % 11) as f64 - 5.0) * 0.03;
        let jitter_z = (((idx * 71) % 9) as f64 - 4.0) * 0.025;
        atom.position[0] = atom.position[0] * expand + jitter_x;
        atom.position[1] = atom.position[1] * expand + jitter_y;
        atom.position[2] = (atom.position[2] * expand + jitter_z).max(0.0);
        if atom.position[2] > max_z {
            max_z = atom.position[2];
        }
    }
    for row in &mut slab.cell[..2] {
        row[0] *= expand;
        row[1] *= expand;
    }
    slab.cell[2][2] = max_z + vacuum_a;
    if let Some(prom) = promoter.filter(|p| !matches!(*p, "None" | "none" | "")) {
        if prom != host {
            if let Some(last) = slab.atoms.last_mut() {
                last.symbol = prom.to_owned();
                last.magmom = default_magmom(prom);
            }
        }
    }
    Ok(slab)
}

impl Structure {
    /// Format as extended XYZ string (preserving `pbc` and `move_mask` constraints).
    pub fn to_xyz(&self) -> String {
        let mut out = String::new();
        let pf = |b: bool| if b { "T" } else { "F" };
        let _ = writeln!(out, "{}", self.atoms.len());
        let _ = writeln!(
            out,
            "Lattice=\"{:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\" pbc=\"{} {} {}\" Properties=species:S:1:pos:R:3:move_mask:I:3",
            self.cell[0][0], self.cell[0][1], self.cell[0][2],
            self.cell[1][0], self.cell[1][1], self.cell[1][2],
            self.cell[2][0], self.cell[2][1], self.cell[2][2],
            pf(self.pbc[0]), pf(self.pbc[1]), pf(self.pbc[2]),
        );
        for a in &self.atoms {
            let m = if a.fixed { 0 } else { 1 };
            let _ = writeln!(
                out,
                "{:<3} {:12.6} {:12.6} {:12.6} {} {} {}",
                a.symbol, a.position[0], a.position[1], a.position[2], m, m, m
            );
        }
        out
    }

    /// Write the structure in extended XYZ format to `path`.
    pub fn write_xyz(&self, path: &Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_xyz())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_fcc111_hea_and_sac_xyz() {
        let ni = build_fcc111_slab("Ni", 3, 3, 4, 15.0).unwrap();
        assert_eq!(ni.atoms.len(), 36);
        assert_eq!(ni.atoms.iter().filter(|a| a.fixed).count(), 18);

        let hea = build_hea_slab(&["Fe", "Co", "Ni", "Cu"], 2, 2, 3, 12.0).unwrap();
        assert_eq!(hea.atoms.len(), 12);

        let sac = build_sac_graphene("Fe", 15.0);
        assert_eq!(sac.atoms.len(), 31);
        assert_eq!(sac.atoms.iter().filter(|a| a.symbol == "Fe").count(), 1);
        assert_eq!(sac.atoms.iter().filter(|a| a.symbol == "N").count(), 4);
        assert_eq!(sac.atoms.iter().filter(|a| a.symbol == "C").count(), 26);
        assert!(sac.to_xyz().contains("Lattice="));

        let gr = build_pristine_graphene(4, 4, 15.0);
        assert_eq!(gr.atoms.len(), 32);
        assert!(gr.atoms.iter().all(|a| a.symbol == "C"));
    }
}
