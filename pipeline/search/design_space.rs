//! Encoded catalyst design space dimensions across 14 material classes.

/// Canonical list of all 14 catalyst material classes in the design space.
pub const ALL_MATERIAL_CLASSES: &[&str] = &[
    "MoltenMetal",
    "SolidCatalyst",
    "SAC",
    "DAC",
    "MOF",
    "COF",
    "Perovskite",
    "MetalHydride",
    "MAXPhase",
    "HEA",
    "Spinel",
    "MXene",
    "SAA",
    "MetalFreeCarbon",
];

/// Host metals for molten-metal catalysts.
pub const MOLTEN_HOSTS: &[&str] = &[
    "Sn",
    "Bi",
    "In",
    "Ga",
    "Pb",
    "Sb",
    "Te",
    "Mg",
    "Zn",
    "Al",
    "Ag",
    "Au",
    "Cd",
    "Tl",
];

/// Promoter elements (or `"None"`) for molten-metal catalysts.
pub const MOLTEN_PROMOTERS: &[&str] = &[
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Sm",
    "Gd",
    "Dy",
    "Er",
    "Yb",
    "Al",
    "Ga",
    "Ge",
    "Se",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "Tl",
    "Pb",
    "Bi",
    "Li",
    "Na",
    "K",
    "Mg",
    "Ca",
    "Sr",
    "Ba",
    "None",
];

/// Promoter atomic percentage grid `[at%]` for molten-metal catalysts.
pub const MOLTEN_PROMOTER_AT_PCT: &[f64] = &[
    0.0,
    0.1,
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    7.5,
    10.0,
    12.5,
    15.0,
    20.0,
    25.0,
    30.0,
    40.0,
    50.0,
];

/// Operating temperatures `[K]` for molten-metal catalysts.
pub const MOLTEN_TEMPERATURES_K: &[i64] = &[
    600,
    650,
    700,
    750,
    800,
    850,
    900,
    950,
    1000,
    1050,
    1100,
    1150,
    1200,
    1250,
    1300,
];

/// Active metal elements for supported/bulk solid catalysts.
pub const SOLID_ACTIVE_METALS: &[&str] = &[
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Sm",
    "Gd",
    "Al",
    "Ga",
    "In",
    "Sn",
    "Sb",
    "Bi",
    "Pb",
];

/// Support materials for solid catalysts.
pub const SOLID_SUPPORTS: &[&str] = &[
    "Al2O3",
    "SiO2",
    "MgO",
    "CeO2",
    "TiO2",
    "ZrO2",
    "Fe2O3",
    "Cr2O3",
    "V2O5",
    "Nb2O5",
    "La2O3",
    "Y2O3",
    "WO3",
    "MoO3",
    "SnO2",
    "Bi2O3",
    "BaO",
    "SrTiO3",
    "CeZrO2",
    "MgAl2O4",
    "BaTiO3",
    "LaAlO3",
    "Carbon",
    "Graphene",
    "CNT",
    "Graphite",
    "Diamond",
    "Fullerene",
    "CarbonNitride",
    "BN",
    "Si3N4",
    "AlN",
    "TiN",
    "WC",
    "SiC",
    "MoC",
    "TiC",
    "TaC",
    "TiB2",
    "ZrB2",
    "HfB2",
    "MoS2",
    "WS2",
    "NiP",
    "FeP",
    "CoP",
    "ZSM5",
    "Beta",
    "Mordenite",
    "Y_zeolite",
    "SAPO34",
];

/// Crystallographic surface facets for solid catalysts.
pub const SOLID_FACETS: &[&str] = &[
    "fcc111",
    "fcc100",
    "fcc110",
    "fcc211",
    "fcc311",
    "bcc110",
    "bcc100",
    "bcc111",
    "bcc211",
    "hcp0001",
    "hcp1010",
    "hcp1120",
];

/// Lower and upper lattice strain bounds (fractional) for solid catalysts.
pub const SOLID_STRAIN_RANGE: &[f64] = &[
    -0.1,
    0.1,
];

/// Candidate dopant elements for solid catalysts.
pub const SOLID_DOPANTS: &[&str] = &[
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Sm",
    "Eu",
    "Gd",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Tl",
    "Pb",
    "Bi",
];

/// Active metal centers for single-atom catalysts (SAC).
pub const SAC_METALS: &[&str] = &[
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Sm",
    "Gd",
    "Al",
    "Ga",
    "In",
    "Sn",
    "Sb",
    "Bi",
    "Pb",
];

/// First-shell coordination motifs for single-atom catalysts (SAC).
pub const SAC_COORDINATIONS: &[&str] = &[
    "N4",
    "N3C",
    "N2C2",
    "N3B",
    "N3S",
    "N3P",
    "N2S2",
    "N2O2",
    "N3O",
    "N4_pyridine",
    "N4_pyrrole",
    "N2P2",
    "N2Se2",
    "O4",
    "S4",
    "N2B2",
    "C4",
    "N3Se",
];

/// Host substrate materials for SAC and DAC catalysts.
pub const SAC_SUBSTRATES: &[&str] = &[
    "N-graphene",
    "N-CNT",
    "N-carbon_black",
    "N-graphdiyne",
    "N-porous_carbon",
    "N-mesoporous_carbon",
    "BN_sheet",
    "MoS2_sheet",
    "Phosphorene",
];

/// Axial ligand species (or `"none"`) for single-atom catalysts (SAC).
pub const SAC_AXIAL_LIGANDS: &[&str] = &[
    "none",
    "OH",
    "O2",
    "Cl",
    "NH3",
    "CO",
    "H2O",
    "pyridine",
    "imidazole",
];

/// First metal center options for dual-atom catalysts (DAC).
pub const DAC_METALS_1: &[&str] = &[
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Sm",
    "Gd",
    "Al",
    "Ga",
    "In",
    "Sn",
    "Sb",
    "Bi",
    "Pb",
];

/// Second metal center options for dual-atom catalysts (DAC).
pub const DAC_METALS_2: &[&str] = &[
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Sm",
    "Gd",
    "Al",
    "Ga",
    "In",
    "Sn",
    "Sb",
    "Bi",
    "Pb",
];

/// Bimetallic coordination motifs for dual-atom catalysts (DAC).
pub const DAC_COORDINATIONS: &[&str] = &[
    "N6",
    "N8",
    "N4C2",
    "N3SN3",
    "N4N4",
    "N6C2",
    "N4S2",
    "N4O2",
    "N4P2",
    "N2S2N2",
    "N3BN3",
    "C4N4",
];

/// Metal node elements for MOFs (and optional nodes for COFs).
pub const MOF_METAL_NODES: &[&str] = &[
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "La",
    "Ce",
    "Nd",
    "Gd",
    "Al",
    "Ga",
    "In",
    "Sn",
    "Sb",
    "Bi",
    "Mg",
    "Ca",
    "Sr",
    "Ba",
    "Cd",
    "Pb",
];

/// Organic linker families for metal-organic frameworks (MOF).
pub const MOF_LINKERS: &[&str] = &[
    "BDC",
    "BTC",
    "Porphyrin",
    "Phthalocyanine",
    "NDC",
    "BPDC",
    "Pyrazole",
    "Imidazolate",
    "Triazolate",
    "Tetrazolate",
    "Oxalate",
    "Fumarate",
    "DOBDC",
    "TCPP",
    "HHTP",
    "HITP",
    "BTB",
];

/// Active cavity coordination motifs for MOF and COF catalysts.
pub const MOF_CAVITIES: &[&str] = &[
    "N4",
    "N2S2",
    "N2O2",
    "O4",
    "N3S",
    "N3P",
    "N2P2",
    "O6",
    "S4",
    "N6",
    "N4O2",
    "N2Se2",
    "P4",
];

/// Pore diameter grid `[Angstrom]` for MOF and COF frameworks.
pub const MOF_PORE_SIZES: &[f64] = &[
    4.0,
    6.0,
    8.0,
    10.0,
    12.0,
    14.0,
    16.0,
    18.0,
    20.0,
    22.0,
    25.0,
    30.0,
    40.0,
];

/// Covalent linkage chemistries for covalent organic frameworks (COF).
pub const COF_LINKAGES: &[&str] = &[
    "Imine",
    "Triazine",
    "Boroxine",
    "Phenazine",
    "Olefin",
    "Azine",
    "Hydrazone",
    "Squaraine",
    "Beta_ketoenamine",
    "Dioxin",
    "Amide",
    "Imide",
];

/// A-site cations for ABO3 perovskite oxides.
pub const PEROVSKITE_A_SITE: &[&str] = &[
    "La",
    "Sr",
    "Ba",
    "Ca",
    "Pr",
    "Nd",
    "Sm",
    "Gd",
    "Y",
    "Ce",
    "K",
    "Na",
    "Li",
    "Bi",
    "Pb",
    "Ag",
];

/// B-site transition/post-transition cations for ABO3 perovskite oxides.
pub const PEROVSKITE_B_SITE: &[&str] = &[
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Zr",
    "Nb",
    "Mo",
    "Ru",
    "Rh",
    "Pd",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Ir",
    "Pt",
    "Al",
    "Ga",
    "In",
    "Sn",
    "Sb",
];

/// B-site dopant fraction grid for perovskite catalysts.
pub const PEROVSKITE_DOPANT_FRAC: &[f64] = &[
    0.0,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.5,
];

/// Lattice defect types for perovskite catalysts.
pub const PEROVSKITE_DEFECTS: &[&str] = &[
    "none",
    "A_vacancy",
    "B_vacancy",
    "O_vacancy",
    "A_excess",
];

/// Primary metal elements for metal hydride candidates.
pub const HYDRIDE_METALS: &[&str] = &[
    "Li",
    "Na",
    "K",
    "Mg",
    "Ca",
    "Sr",
    "Ba",
    "Al",
    "Ti",
    "Zr",
    "Hf",
    "V",
    "Nb",
    "Ta",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Y",
    "Sc",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Mn",
    "Pd",
    "Pt",
];

/// Structural hydride family classifications.
pub const HYDRIDE_TYPES: &[&str] = &[
    "simple",
    "complex_alanate",
    "complex_borohydride",
    "complex_amide",
    "intermetallic_AB5",
    "intermetallic_AB2",
    "intermetallic_AB",
    "intermetallic_A2B",
    "perovskite_hydride",
];

/// Secondary alloying metal options (or `"None"`) for metal hydrides.
pub const HYDRIDE_SECOND_METAL: &[&str] = &[
    "Li",
    "Na",
    "K",
    "Mg",
    "Ca",
    "Sr",
    "Ba",
    "Al",
    "Ti",
    "Zr",
    "Hf",
    "V",
    "Nb",
    "Ta",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Y",
    "Sc",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Mn",
    "Pd",
    "Pt",
    "None",
];

/// Catalytic additives (or `"None"`) for metal hydride kinetics.
pub const HYDRIDE_ADDITIVES: &[&str] = &[
    "None",
    "TiCl3",
    "TiF3",
    "VCl3",
    "NbF5",
    "ZrCl4",
    "CeO2",
    "MgO",
    "Carbon",
    "Graphene",
    "CNT",
    "TiO2",
    "Fe2O3",
];

/// Early transition metal `M` elements for MAX-phase catalysts.
pub const MAX_M_ELEMENTS: &[&str] = &[
    "Ti",
    "V",
    "Cr",
    "Zr",
    "Nb",
    "Mo",
    "Hf",
    "Ta",
    "W",
    "Sc",
    "Mn",
    "Fe",
    "Co",
    "Ni",
];

/// Group A elements for MAX-phase catalysts.
pub const MAX_A_ELEMENTS: &[&str] = &[
    "Al",
    "Si",
    "P",
    "S",
    "Ga",
    "Ge",
    "As",
    "Cd",
    "In",
    "Sn",
    "Tl",
    "Pb",
    "Bi",
];

/// Interstitial `X` elements (`C` or `N`) for MAX-phase catalysts.
pub const MAX_X_ELEMENTS: &[&str] = &[
    "C",
    "N",
];

/// Stoichiometric index `n` values in `M_{n+1}AX_n` MAX phases.
pub const MAX_N_VALUES: &[i64] = &[
    1,
    2,
    3,
];

/// Constituent elements sampled in 4–6 component high-entropy alloys (HEA).
pub const HEA_ELEMENTS: &[&str] = &[
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Zr",
    "Nb",
    "Mo",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Al",
    "Si",
    "Ga",
    "Ge",
    "Sn",
    "Sb",
    "Bi",
    "La",
    "Ce",
    "Y",
    "Sc",
];

/// Crystal phase structures for high-entropy alloy (HEA) catalysts.
pub const HEA_STRUCTURES: &[&str] = &[
    "fcc",
    "bcc",
    "hcp",
    "fcc_bcc_dual",
    "amorphous",
];

/// Tetrahedral A-site metals for `AB2O4` spinel oxide catalysts.
pub const SPINEL_A_METALS: &[&str] = &[
    "Co",
    "Mn",
    "Ni",
    "Fe",
    "Cu",
    "Zn",
    "Mg",
    "Li",
];

/// Octahedral B-site metals for `AB2O4` spinel oxide catalysts.
pub const SPINEL_B_METALS: &[&str] = &[
    "Co",
    "Mn",
    "Fe",
    "Cr",
    "Al",
    "Ti",
    "V",
    "Ni",
    "Cu",
];

/// Dopant elements (or `"None"`) for spinel oxide catalysts.
pub const SPINEL_DOPANTS: &[&str] = &[
    "Ce",
    "La",
    "Y",
    "Nb",
    "Mo",
    "W",
    "Zr",
    "None",
];

/// Nanostructure morphologies for spinel oxide catalysts.
pub const SPINEL_MORPHOLOGIES: &[&str] = &[
    "nanoparticle",
    "nanorod",
    "nanosheet",
    "mesoporous",
    "hollow_sphere",
];

/// Carbon support options (or `"none"`) for spinel oxide catalysts.
pub const SPINEL_SUPPORT_CARBONS: &[&str] = &[
    "N-graphene",
    "N-CNT",
    "carbon_black",
    "graphene_oxide",
    "none",
];

/// Transition metal `M` elements for 2D MXene catalysts.
pub const MXENE_M_ELEMENTS: &[&str] = &[
    "Ti",
    "V",
    "Cr",
    "Mo",
    "Nb",
    "Ta",
    "Zr",
    "Hf",
    "W",
    "Mn",
];

/// Carbon/nitrogen `X` elements for 2D MXene catalysts.
pub const MXENE_X_ELEMENTS: &[&str] = &[
    "C",
    "N",
    "CN",
];

/// Stoichiometric layer index `n` values in `M_{n+1}X_nT_x` MXenes.
pub const MXENE_N_VALUES: &[i64] = &[
    1,
    2,
    3,
];

/// Surface termination groups (or `"bare"`) for MXene catalysts.
pub const MXENE_TERMINATIONS: &[&str] = &[
    "OH",
    "O",
    "F",
    "Cl",
    "S",
    "mixed_OH_O",
    "mixed_OH_F",
    "bare",
];

/// Single-atom metal anchors (or `"None"`) supported on MXenes.
pub const MXENE_SAC_METALS: &[&str] = &[
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Mn",
    "Pt",
    "Pd",
    "Ru",
    "None",
];

/// Trace active solute metals for single-atom alloy (SAA) catalysts.
pub const SAA_TRACE_METALS: &[&str] = &[
    "Pt",
    "Pd",
    "Rh",
    "Ir",
    "Ru",
    "Au",
    "Ag",
];

/// Host matrix metals for single-atom alloy (SAA) catalysts.
pub const SAA_HOST_METALS: &[&str] = &[
    "Cu",
    "Ni",
    "Co",
    "Fe",
    "Ag",
    "Au",
    "Sn",
    "In",
    "Ga",
    "Al",
];

/// Surface facets for single-atom alloy (SAA) catalysts.
pub const SAA_FACETS: &[&str] = &[
    "111",
    "100",
    "110",
    "211",
];

/// Trace solute loadings `[ppm]` for single-atom alloy (SAA) catalysts.
pub const SAA_LOADINGS_PPM: &[i64] = &[
    100,
    500,
    1000,
    2000,
    5000,
    10000,
];

/// Nitrogen bonding configurations for metal-free carbon (MFC) catalysts.
pub const MFC_N_TYPES: &[&str] = &[
    "pyridinic",
    "pyrrolic",
    "graphitic",
    "oxidized",
    "mixed_pyridinic_graphitic",
];

/// Nitrogen atomic fraction grid for metal-free carbon (MFC) catalysts.
pub const MFC_N_FRACTIONS: &[f64] = &[
    0.01,
    0.02,
    0.04,
    0.06,
    0.08,
    0.1,
    0.15,
    0.2,
];

/// Topological carbon defect types for metal-free carbon (MFC) catalysts.
pub const MFC_DEFECT_TYPES: &[&str] = &[
    "none",
    "Stone_Wales",
    "divacancy",
    "edge_zigzag",
    "edge_armchair",
    "pentagon_heptagon",
];

/// Carbon nanostructure substrates for metal-free carbon (MFC) catalysts.
pub const MFC_SUBSTRATES: &[&str] = &[
    "graphene",
    "CNT",
    "graphdiyne",
    "porous_carbon",
    "carbon_black",
    "graphene_nanoribbon",
];

/// Non-metal co-dopants (or `"none"`) for metal-free carbon (MFC) catalysts.
pub const MFC_DOPANTS: &[&str] = &[
    "B",
    "S",
    "P",
    "F",
    "none",
];
