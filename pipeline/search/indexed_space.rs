//! O(1), deterministic search addressing of the encoded catalyst space.

use crate::search::design_space as ds;
use crate::search::scope::GenomeElement;
use thiserror::Error;

/// Version tag for the canonical chemistry admissibility policy.
pub const ADMISSIBILITY_POLICY_VERSION: &str = "canonical-chemistry-v1";

/// Errors returned when indexing or partitioning the catalyst design space.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum IndexedSpaceError {
    /// Material class name is not part of the registered design space.
    #[error("unknown material class {0:?}")]
    UnknownMaterialClass(String),
    /// Per-class candidate index exceeded the class cardinality.
    #[error("{material_class} index {index} outside [0, {size})")]
    ClassIndexOutOfBounds {
        /// Material class name.
        material_class: String,
        /// Requested per-class index.
        index: u64,
        /// Total cardinality of the material class.
        size: u64,
    },
    /// Global candidate index exceeded the total design-space cardinality.
    #[error("global index {index} outside [0, {total})")]
    GlobalIndexOutOfBounds {
        /// Requested global index.
        index: u64,
        /// Total number of candidates across all classes.
        total: u64,
    },
    /// Shard bounds satisfy `start > stop` or `stop > total_size()`.
    #[error("invalid shard bounds")]
    InvalidShardBounds,
    /// Worker sharding parameters are invalid.
    #[error("invalid worker assignment")]
    InvalidWorkerAssignment,
}

fn comb(n: usize, k: usize) -> u64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut res = 1_u64;
    for i in 0..k {
        res = res * ((n - i) as u64) / ((i + 1) as u64);
    }
    res
}

fn unrank_combination(n: usize, k: usize, mut rank: u64) -> Vec<usize> {
    let mut result = Vec::with_capacity(k);
    let mut start = 0usize;
    for remaining in (1..=k).rev() {
        for value in start..n {
            let block = comb(n - value - 1, remaining - 1);
            if rank < block {
                result.push(value);
                start = value + 1;
                break;
            }
            rank -= block;
        }
    }
    result
}

fn decode_radix(mut index: u64, lengths: &[usize]) -> Vec<usize> {
    let mut digits = vec![0usize; lengths.len()];
    for pos in (0..lengths.len()).rev() {
        let len = lengths[pos] as u64;
        digits[pos] = (index % len) as usize;
        index /= len;
    }
    digits
}

/// Return the 20 uniformly spaced strain grid values over `SOLID_STRAIN_RANGE`.
pub fn solid_strains() -> [f64; 20] {
    let lo = ds::SOLID_STRAIN_RANGE[0];
    let hi = ds::SOLID_STRAIN_RANGE[1];
    let mut out = [0.0_f64; 20];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = lo + (hi - lo) * (i as f64) / 19.0;
    }
    out
}

/// Return the combinatorial size of `material_class`, or `None` if unknown.
pub fn class_size(material_class: &str) -> Option<u64> {
    match material_class {
        "MoltenMetal" => Some(
            (ds::MOLTEN_HOSTS.len()
                * ds::MOLTEN_PROMOTERS.len()
                * ds::MOLTEN_PROMOTER_AT_PCT.len()
                * ds::MOLTEN_TEMPERATURES_K.len()) as u64,
        ),
        "SolidCatalyst" => Some(
            (ds::SOLID_ACTIVE_METALS.len() as u64)
                * (ds::SOLID_SUPPORTS.len() as u64)
                * (ds::SOLID_FACETS.len() as u64)
                * 20
                * (ds::SOLID_DOPANTS.len() as u64)
                * (ds::SOLID_DOPANTS.len() as u64)
                * 4
                * 3,
        ),
        "SAC" => Some(
            (ds::SAC_METALS.len()
                * ds::SAC_COORDINATIONS.len()
                * ds::SAC_SUBSTRATES.len()
                * ds::SAC_AXIAL_LIGANDS.len()) as u64,
        ),
        "DAC" => Some(
            (ds::DAC_METALS_1.len()
                * ds::DAC_METALS_2.len()
                * ds::DAC_COORDINATIONS.len()
                * ds::SAC_SUBSTRATES.len()) as u64,
        ),
        "MOF" => Some(
            (ds::MOF_METAL_NODES.len()
                * ds::MOF_LINKERS.len()
                * ds::MOF_CAVITIES.len()
                * ds::MOF_PORE_SIZES.len()) as u64,
        ),
        "COF" => Some(
            ((ds::MOF_METAL_NODES.len() + 1)
                * ds::COF_LINKAGES.len()
                * ds::MOF_CAVITIES.len()
                * ds::MOF_PORE_SIZES.len()) as u64,
        ),
        "Perovskite" => Some(
            (ds::PEROVSKITE_A_SITE.len()
                * ds::PEROVSKITE_B_SITE.len()
                * (ds::PEROVSKITE_B_SITE.len() + 1)
                * ds::PEROVSKITE_DOPANT_FRAC.len()
                * ds::PEROVSKITE_DEFECTS.len()) as u64,
        ),
        "MetalHydride" => Some(
            (ds::HYDRIDE_METALS.len()
                * ds::HYDRIDE_TYPES.len()
                * ds::HYDRIDE_SECOND_METAL.len()
                * ds::HYDRIDE_ADDITIVES.len()
                * 9) as u64,
        ),
        "MAXPhase" => Some(
            (ds::MAX_M_ELEMENTS.len()
                * ds::MAX_A_ELEMENTS.len()
                * ds::MAX_X_ELEMENTS.len()
                * ds::MAX_N_VALUES.len()
                * (ds::MAX_M_ELEMENTS.len() + 1)
                * 3) as u64,
        ),
        "HEA" => {
            let n = ds::HEA_ELEMENTS.len();
            let combos = comb(n, 4) + comb(n, 5) + comb(n, 6);
            let tail = (ds::HEA_STRUCTURES.len() * 4 * 6) as u64;
            Some(combos * tail)
        }
        "Spinel" => Some(
            (ds::SPINEL_A_METALS.len()
                * ds::SPINEL_B_METALS.len()
                * ds::SPINEL_DOPANTS.len()
                * ds::SPINEL_MORPHOLOGIES.len()
                * ds::SPINEL_SUPPORT_CARBONS.len()) as u64,
        ),
        "MXene" => Some(
            (ds::MXENE_M_ELEMENTS.len()
                * ds::MXENE_X_ELEMENTS.len()
                * ds::MXENE_N_VALUES.len()
                * ds::MXENE_TERMINATIONS.len()
                * ds::MXENE_SAC_METALS.len()) as u64,
        ),
        "SAA" => Some(
            (ds::SAA_TRACE_METALS.len()
                * ds::SAA_HOST_METALS.len()
                * ds::SAA_FACETS.len()
                * ds::SAA_LOADINGS_PPM.len()) as u64,
        ),
        "MetalFreeCarbon" => Some(
            (ds::MFC_N_TYPES.len()
                * ds::MFC_N_FRACTIONS.len()
                * ds::MFC_DEFECT_TYPES.len()
                * ds::MFC_SUBSTRATES.len()
                * ds::MFC_DOPANTS.len()) as u64,
        ),
        _ => None,
    }
}

/// Return the total number of encoded candidates across all 14 material classes.
pub fn total_size() -> u64 {
    ds::ALL_MATERIAL_CLASSES
        .iter()
        .map(|&cls| class_size(cls).unwrap())
        .sum()
}

fn s(v: &str) -> GenomeElement {
    GenomeElement::Str(v.to_owned())
}

/// Deterministically decode the candidate genome at `index` within `material_class`.
pub fn candidate_at_class(
    material_class: &str,
    index: u64,
) -> Result<Vec<GenomeElement>, IndexedSpaceError> {
    let size = class_size(material_class)
        .ok_or_else(|| IndexedSpaceError::UnknownMaterialClass(material_class.to_owned()))?;
    if index >= size {
        return Err(IndexedSpaceError::ClassIndexOutOfBounds {
            material_class: material_class.to_owned(),
            index,
            size,
        });
    }

    let genome = match material_class {
        "MoltenMetal" => {
            let d = decode_radix(
                index,
                &[
                    ds::MOLTEN_HOSTS.len(),
                    ds::MOLTEN_PROMOTERS.len(),
                    ds::MOLTEN_PROMOTER_AT_PCT.len(),
                    ds::MOLTEN_TEMPERATURES_K.len(),
                ],
            );
            vec![
                s(material_class),
                s(ds::MOLTEN_HOSTS[d[0]]),
                s(ds::MOLTEN_PROMOTERS[d[1]]),
                GenomeElement::Float(ds::MOLTEN_PROMOTER_AT_PCT[d[2]]),
                GenomeElement::Int(ds::MOLTEN_TEMPERATURES_K[d[3]]),
            ]
        }
        "SolidCatalyst" => {
            let strains = solid_strains();
            let d = decode_radix(
                index,
                &[
                    ds::SOLID_ACTIVE_METALS.len(),
                    ds::SOLID_SUPPORTS.len(),
                    ds::SOLID_FACETS.len(),
                    20,
                    ds::SOLID_DOPANTS.len(),
                    ds::SOLID_DOPANTS.len(),
                    4,
                    3,
                ],
            );
            vec![
                s(material_class),
                s(ds::SOLID_ACTIVE_METALS[d[0]]),
                s(ds::SOLID_SUPPORTS[d[1]]),
                s(ds::SOLID_FACETS[d[2]]),
                GenomeElement::Float(strains[d[3]]),
                GenomeElement::List(vec![s(ds::SOLID_DOPANTS[d[4]]), s(ds::SOLID_DOPANTS[d[5]])]),
                GenomeElement::Int((d[6] + 1) as i64),
                GenomeElement::Int(d[7] as i64),
            ]
        }
        "SAC" => {
            let d = decode_radix(
                index,
                &[
                    ds::SAC_METALS.len(),
                    ds::SAC_COORDINATIONS.len(),
                    ds::SAC_SUBSTRATES.len(),
                    ds::SAC_AXIAL_LIGANDS.len(),
                ],
            );
            vec![
                s(material_class),
                s(ds::SAC_METALS[d[0]]),
                s(ds::SAC_COORDINATIONS[d[1]]),
                s(ds::SAC_SUBSTRATES[d[2]]),
                s(ds::SAC_AXIAL_LIGANDS[d[3]]),
            ]
        }
        "DAC" => {
            let d = decode_radix(
                index,
                &[
                    ds::DAC_METALS_1.len(),
                    ds::DAC_METALS_2.len(),
                    ds::DAC_COORDINATIONS.len(),
                    ds::SAC_SUBSTRATES.len(),
                ],
            );
            vec![
                s(material_class),
                s(ds::DAC_METALS_1[d[0]]),
                s(ds::DAC_METALS_2[d[1]]),
                s(ds::DAC_COORDINATIONS[d[2]]),
                s(ds::SAC_SUBSTRATES[d[3]]),
            ]
        }
        "MOF" => {
            let d = decode_radix(
                index,
                &[
                    ds::MOF_METAL_NODES.len(),
                    ds::MOF_LINKERS.len(),
                    ds::MOF_CAVITIES.len(),
                    ds::MOF_PORE_SIZES.len(),
                ],
            );
            vec![
                s(material_class),
                s(ds::MOF_METAL_NODES[d[0]]),
                s(ds::MOF_LINKERS[d[1]]),
                s(ds::MOF_CAVITIES[d[2]]),
                GenomeElement::Float(ds::MOF_PORE_SIZES[d[3]]),
            ]
        }
        "COF" => {
            let nodes_len = ds::MOF_METAL_NODES.len();
            let d = decode_radix(
                index,
                &[
                    nodes_len + 1,
                    ds::COF_LINKAGES.len(),
                    ds::MOF_CAVITIES.len(),
                    ds::MOF_PORE_SIZES.len(),
                ],
            );
            let node = if d[0] < nodes_len {
                ds::MOF_METAL_NODES[d[0]]
            } else {
                "None"
            };
            vec![
                s(material_class),
                s(node),
                s(ds::COF_LINKAGES[d[1]]),
                s(ds::MOF_CAVITIES[d[2]]),
                GenomeElement::Float(ds::MOF_PORE_SIZES[d[3]]),
            ]
        }
        "Perovskite" => {
            let b_len = ds::PEROVSKITE_B_SITE.len();
            let d = decode_radix(
                index,
                &[
                    ds::PEROVSKITE_A_SITE.len(),
                    b_len,
                    b_len + 1,
                    ds::PEROVSKITE_DOPANT_FRAC.len(),
                    ds::PEROVSKITE_DEFECTS.len(),
                ],
            );
            let b_dop = if d[2] < b_len {
                ds::PEROVSKITE_B_SITE[d[2]]
            } else {
                "None"
            };
            vec![
                s(material_class),
                s(ds::PEROVSKITE_A_SITE[d[0]]),
                s(ds::PEROVSKITE_B_SITE[d[1]]),
                s(b_dop),
                GenomeElement::Float(ds::PEROVSKITE_DOPANT_FRAC[d[3]]),
                s(ds::PEROVSKITE_DEFECTS[d[4]]),
            ]
        }
        "MetalHydride" => {
            const TEMPS: [i64; 9] = [300, 350, 400, 450, 500, 550, 600, 700, 800];
            let d = decode_radix(
                index,
                &[
                    ds::HYDRIDE_METALS.len(),
                    ds::HYDRIDE_TYPES.len(),
                    ds::HYDRIDE_SECOND_METAL.len(),
                    ds::HYDRIDE_ADDITIVES.len(),
                    TEMPS.len(),
                ],
            );
            vec![
                s(material_class),
                s(ds::HYDRIDE_METALS[d[0]]),
                s(ds::HYDRIDE_TYPES[d[1]]),
                s(ds::HYDRIDE_SECOND_METAL[d[2]]),
                s(ds::HYDRIDE_ADDITIVES[d[3]]),
                GenomeElement::Int(TEMPS[d[4]]),
            ]
        }
        "MAXPhase" => {
            const FACETS: [&str; 3] = ["basal_0001", "edge_1010", "edge_1120"];
            let m_len = ds::MAX_M_ELEMENTS.len();
            let d = decode_radix(
                index,
                &[
                    m_len,
                    ds::MAX_A_ELEMENTS.len(),
                    ds::MAX_X_ELEMENTS.len(),
                    ds::MAX_N_VALUES.len(),
                    m_len + 1,
                    FACETS.len(),
                ],
            );
            let dop = if d[4] < m_len {
                ds::MAX_M_ELEMENTS[d[4]]
            } else {
                "None"
            };
            vec![
                s(material_class),
                s(ds::MAX_M_ELEMENTS[d[0]]),
                s(ds::MAX_A_ELEMENTS[d[1]]),
                s(ds::MAX_X_ELEMENTS[d[2]]),
                GenomeElement::Int(ds::MAX_N_VALUES[d[3]]),
                s(dop),
                s(FACETS[d[5]]),
            ]
        }
        "HEA" => {
            const FACETS: [&str; 4] = ["111", "100", "110", "211"];
            const TEMPS: [i64; 6] = [800, 900, 1000, 1100, 1200, 1300];
            let tail_size = (ds::HEA_STRUCTURES.len() * FACETS.len() * TEMPS.len()) as u64;
            let mut combo_rank = index / tail_size;
            let tail = index % tail_size;
            let mut components = Vec::new();
            for k in [4usize, 5, 6] {
                let count = comb(ds::HEA_ELEMENTS.len(), k);
                if combo_rank < count {
                    components = unrank_combination(ds::HEA_ELEMENTS.len(), k, combo_rank)
                        .into_iter()
                        .map(|i| s(ds::HEA_ELEMENTS[i]))
                        .collect();
                    break;
                }
                combo_rank -= count;
            }
            let d = decode_radix(tail, &[ds::HEA_STRUCTURES.len(), FACETS.len(), TEMPS.len()]);
            vec![
                s(material_class),
                GenomeElement::List(components),
                s(ds::HEA_STRUCTURES[d[0]]),
                s(FACETS[d[1]]),
                GenomeElement::Int(TEMPS[d[2]]),
            ]
        }
        "Spinel" => {
            let d = decode_radix(
                index,
                &[
                    ds::SPINEL_A_METALS.len(),
                    ds::SPINEL_B_METALS.len(),
                    ds::SPINEL_DOPANTS.len(),
                    ds::SPINEL_MORPHOLOGIES.len(),
                    ds::SPINEL_SUPPORT_CARBONS.len(),
                ],
            );
            vec![
                s(material_class),
                s(ds::SPINEL_A_METALS[d[0]]),
                s(ds::SPINEL_B_METALS[d[1]]),
                s(ds::SPINEL_DOPANTS[d[2]]),
                s(ds::SPINEL_MORPHOLOGIES[d[3]]),
                s(ds::SPINEL_SUPPORT_CARBONS[d[4]]),
            ]
        }
        "MXene" => {
            let d = decode_radix(
                index,
                &[
                    ds::MXENE_M_ELEMENTS.len(),
                    ds::MXENE_X_ELEMENTS.len(),
                    ds::MXENE_N_VALUES.len(),
                    ds::MXENE_TERMINATIONS.len(),
                    ds::MXENE_SAC_METALS.len(),
                ],
            );
            vec![
                s(material_class),
                s(ds::MXENE_M_ELEMENTS[d[0]]),
                s(ds::MXENE_X_ELEMENTS[d[1]]),
                GenomeElement::Int(ds::MXENE_N_VALUES[d[2]]),
                s(ds::MXENE_TERMINATIONS[d[3]]),
                s(ds::MXENE_SAC_METALS[d[4]]),
            ]
        }
        "SAA" => {
            let d = decode_radix(
                index,
                &[
                    ds::SAA_TRACE_METALS.len(),
                    ds::SAA_HOST_METALS.len(),
                    ds::SAA_FACETS.len(),
                    ds::SAA_LOADINGS_PPM.len(),
                ],
            );
            vec![
                s(material_class),
                s(ds::SAA_TRACE_METALS[d[0]]),
                s(ds::SAA_HOST_METALS[d[1]]),
                s(ds::SAA_FACETS[d[2]]),
                GenomeElement::Int(ds::SAA_LOADINGS_PPM[d[3]]),
            ]
        }
        "MetalFreeCarbon" => {
            let d = decode_radix(
                index,
                &[
                    ds::MFC_N_TYPES.len(),
                    ds::MFC_N_FRACTIONS.len(),
                    ds::MFC_DEFECT_TYPES.len(),
                    ds::MFC_SUBSTRATES.len(),
                    ds::MFC_DOPANTS.len(),
                ],
            );
            vec![
                s(material_class),
                s(ds::MFC_N_TYPES[d[0]]),
                GenomeElement::Float(ds::MFC_N_FRACTIONS[d[1]]),
                s(ds::MFC_DEFECT_TYPES[d[2]]),
                s(ds::MFC_SUBSTRATES[d[3]]),
                s(ds::MFC_DOPANTS[d[4]]),
            ]
        }
        _ => unreachable!(),
    };
    Ok(genome)
}

/// Deterministically decode the candidate genome at `global_index` across all material classes.
pub fn candidate_at(global_index: u64) -> Result<Vec<GenomeElement>, IndexedSpaceError> {
    let total = total_size();
    if global_index >= total {
        return Err(IndexedSpaceError::GlobalIndexOutOfBounds {
            index: global_index,
            total,
        });
    }
    let mut offset = 0u64;
    for &cls in ds::ALL_MATERIAL_CLASSES {
        let size = class_size(cls).unwrap();
        if global_index < offset + size {
            return candidate_at_class(cls, global_index - offset);
        }
        offset += size;
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_size_matches_25_297b() {
        assert_eq!(total_size(), 25_297_032_187);
    }
}
