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

/// Build an FCC(111) surface slab with `vacuum_a` Angstrom vacuum along z.
pub fn build_fcc111_slab(
    symbol: &str,
    nx: usize,
    ny: usize,
    layers: usize,
    vacuum_a: f64,
) -> Result<Structure, StructureError> {
    if nx == 0 || ny == 0 || layers == 0 {
        return Err(StructureError::InvalidDimensions { nx, ny, layers });
    }
    let (a, _) = lattice_constant_a(symbol)
        .ok_or_else(|| StructureError::UnknownElement(symbol.to_owned()))?;
    let d_nn = a / 2.0_f64.sqrt();
    let d_layer = a / 3.0_f64.sqrt();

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

/// Build an equiatomic HEA FCC(111) slab cycling over `elements`.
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
    let a_avg: f64 = elements
        .iter()
        .filter_map(|&el| lattice_constant_a(el).map(|(a, _)| a))
        .sum::<f64>()
        / (elements.len() as f64);
    let mut base = build_fcc111_slab("Ni", nx, ny, layers, vacuum_a)?;
    let scale = a_avg / 3.524;
    for (idx, atom) in base.atoms.iter_mut().enumerate() {
        let sym = elements[idx % elements.len()];
        atom.symbol = sym.to_owned();
        atom.magmom = default_magmom(sym);
        atom.position[0] *= scale;
        atom.position[1] *= scale;
        atom.position[2] *= scale;
    }
    for row in &mut base.cell {
        for c in row {
            *c *= scale;
        }
    }
    Ok(base)
}

/// Build a single-atom catalyst `M-N4` graphene sheet (`M` at center, 4 N neighbors).
pub fn build_sac_graphene(metal: &str, vacuum_a: f64) -> Structure {
    let a_cc = 1.42_f64;
    let a_lat = 3.0_f64.sqrt() * a_cc;
    let nx = 4usize;
    let ny = 4usize;
    let mut atoms = Vec::new();
    let mut c_idx = 0usize;
    for ix in 0..nx {
        for iy in 0..ny {
            let bx = (ix as f64) * a_lat + (iy as f64) * 0.5 * a_lat;
            let by = (iy as f64) * 1.5 * a_cc;
            for (dx, dy) in [(0.0, 0.0), (0.0, a_cc)] {
                let x = bx + dx;
                let y = by + dy;
                if ix == 1 && iy == 1 && dy == 0.0 {
                    atoms.push(Atom {
                        symbol: metal.to_owned(),
                        position: [x, y, 0.5 * vacuum_a],
                        fixed: false,
                        magmom: default_magmom(metal),
                    });
                } else {
                    let sym = if c_idx < 4 && (ix == 1 || ix == 2) && (iy == 1 || iy == 2) {
                        c_idx += 1;
                        "N"
                    } else {
                        "C"
                    };
                    atoms.push(Atom {
                        symbol: sym.to_owned(),
                        position: [x, y, 0.5 * vacuum_a],
                        fixed: false,
                        magmom: 0.0,
                    });
                }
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

/// Place an adsorbate atom `adsorbate` atop the highest active-site atom in `base` at `height_a` `[Angstrom]`.
pub fn add_adsorbate_on_top(base: &Structure, adsorbate: &str, height_a: f64) -> Structure {
    let mut out = base.clone();
    let site_pos = out
        .atoms
        .iter()
        .filter(|a| !matches!(a.symbol.as_str(), "C" | "N" | "H" | "O"))
        .max_by(|a, b| a.position[2].total_cmp(&b.position[2]))
        .or_else(|| {
            out.atoms
                .iter()
                .max_by(|a, b| a.position[2].total_cmp(&b.position[2]))
        })
        .map(|a| a.position)
        .unwrap_or([0.0, 0.0, 0.0]);
    out.atoms.push(Atom {
        symbol: adsorbate.to_owned(),
        position: [site_pos[0], site_pos[1], site_pos[2] + height_a],
        fixed: false,
        magmom: 0.0,
    });
    out
}

/// Build an isolated gas-phase molecule (`"H2"` or `"CH4"`) in a cubic vacuum box `[Angstrom]`.
pub fn build_gas_molecule(formula: &str, box_a: f64) -> Structure {
    let c = 0.5 * box_a;
    let atoms = match formula {
        "H2" => vec![
            Atom { symbol: "H".to_owned(), position: [c - 0.37, c, c], fixed: false, magmom: 0.0 },
            Atom { symbol: "H".to_owned(), position: [c + 0.37, c, c], fixed: false, magmom: 0.0 },
        ],
        "CH4" => {
            let d = 1.089 / 3.0_f64.sqrt();
            vec![
                Atom { symbol: "C".to_owned(), position: [c, c, c], fixed: false, magmom: 0.0 },
                Atom { symbol: "H".to_owned(), position: [c + d, c + d, c + d], fixed: false, magmom: 0.0 },
                Atom { symbol: "H".to_owned(), position: [c + d, c - d, c - d], fixed: false, magmom: 0.0 },
                Atom { symbol: "H".to_owned(), position: [c - d, c + d, c - d], fixed: false, magmom: 0.0 },
                Atom { symbol: "H".to_owned(), position: [c - d, c - d, c + d], fixed: false, magmom: 0.0 },
            ]
        }
        _ => vec![Atom { symbol: formula.to_owned(), position: [c, c, c], fixed: false, magmom: 0.0 }],
    };
    Structure {
        atoms,
        cell: [[box_a, 0.0, 0.0], [0.0, box_a, 0.0], [0.0, 0.0, box_a]],
        pbc: [false, false, false],
    }
}

/// Build initial (`CH4*` physisorbed) and final (`CH3* + H*` dissociated) structures for C–H NEB.
pub fn build_ch_dissociation_endpoints(slab: &Structure) -> (Structure, Structure) {
    let site = slab
        .atoms
        .iter()
        .filter(|a| !matches!(a.symbol.as_str(), "C" | "N" | "H" | "O"))
        .max_by(|a, b| a.position[2].total_cmp(&b.position[2]))
        .or_else(|| {
            slab.atoms
                .iter()
                .max_by(|a, b| a.position[2].total_cmp(&b.position[2]))
        })
        .map(|a| a.position)
        .unwrap_or([0.0, 0.0, 0.0]);

    let mut initial = slab.clone();
    let mut final_st = slab.clone();

    let (sx, sy, sz) = (site[0], site[1], site[2]);
    // Physisorbed CH4 above site
    let init_ch4 = [
        ("C", [sx, sy, sz + 2.65]),
        ("H", [sx, sy, sz + 1.56]),
        ("H", [sx + 1.03, sy, sz + 3.01]),
        ("H", [sx - 0.51, sy + 0.89, sz + 3.01]),
        ("H", [sx - 0.51, sy - 0.89, sz + 3.01]),
    ];
    // Dissociated CH3* + H* on adjacent site
    let final_ch3_h = [
        ("C", [sx, sy, sz + 1.95]),
        ("H", [sx + 1.45, sy, sz + 1.55]),
        ("H", [sx + 1.03, sy, sz + 2.31]),
        ("H", [sx - 0.51, sy + 0.89, sz + 2.31]),
        ("H", [sx - 0.51, sy - 0.89, sz + 2.31]),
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

impl Structure {
    /// Format as extended XYZ string.
    pub fn to_xyz(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "{}", self.atoms.len());
        let _ = writeln!(
            out,
            "Lattice=\"{:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\" Properties=species:S:1:pos:R:3",
            self.cell[0][0], self.cell[0][1], self.cell[0][2],
            self.cell[1][0], self.cell[1][1], self.cell[1][2],
            self.cell[2][0], self.cell[2][1], self.cell[2][2],
        );
        for a in &self.atoms {
            let _ = writeln!(
                out,
                "{:<3} {:12.6} {:12.6} {:12.6}",
                a.symbol, a.position[0], a.position[1], a.position[2]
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
        assert!(sac.atoms.iter().any(|a| a.symbol == "Fe"));
        assert!(sac.to_xyz().contains("Lattice="));
    }
}
