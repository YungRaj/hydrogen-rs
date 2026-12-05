//! Multi-hydrocarbon and biomass feedstock thermochemistry, stoichiometry, and BEP kinetics registry.

use crate::data_models::core::{FeedstockCategory, FeedstockName};
use thiserror::Error;

/// Default feedstock used when none is specified (`CH4`).
pub const DEFAULT_FEEDSTOCK: FeedstockName = FeedstockName::CH4;
/// Universal gas constant `[J/(mol K)]`.
pub const R_J_MOL_K: f64 = 8.314462618;
/// Atomic molar mass of carbon `[g/mol]`.
pub const MW_C_G_MOL: f64 = 12.011;
/// Atomic molar mass of hydrogen `[g/mol]`.
pub const MW_H_G_MOL: f64 = 1.00794;
/// Atomic molar mass of oxygen `[g/mol]`.
pub const MW_O_G_MOL: f64 = 15.999;
/// Molecular molar mass of H2 `[g/mol]`.
pub const MW_H2_G_MOL: f64 = 2.01588;

/// Stoichiometric, thermochemical, kinetic, and economic specification for a pyrolysis feedstock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydrocarbonFeedstockSpec {
    /// Canonical feedstock identifier.
    pub formula: FeedstockName,
    /// Human-readable feedstock name and source description.
    pub name: &'static str,
    /// Carbon atom count per nominal mole of feedstock.
    pub n_c: u32,
    /// Hydrogen atom count per nominal mole of feedstock.
    pub n_h: u32,
    /// Oxygen atom count per nominal mole of feedstock.
    pub n_o: u32,
    /// Standard reaction enthalpy at 298.15 K (`[kJ/mol feed]`).
    pub dh_rxn_298_kj_mol_feed: f64,
    /// Standard reaction entropy at 298.15 K (`[J/(mol K)]` per mole of feed).
    pub ds_rxn_298_j_mol_k_feed: f64,
    /// Mean reaction heat-capacity change (`[J/(mol K)]` per mole of feed).
    pub dcp_rxn_j_mol_k_feed: f64,
    /// Bronsted-Evans-Polanyi activation barrier offset relative to CH4 (`[eV]`).
    pub bep_e_act_offset_ev: f64,
    /// Homogeneous gas-phase pre-exponential factor (`[1/s]`).
    pub hom_a_1_s: f64,
    /// Homogeneous gas-phase activation energy (`[kJ/mol]`).
    pub hom_ea_kj_mol: f64,
    /// Higher heating value (`[MJ/kg]`).
    pub hhv_mj_kg: f64,
    /// Price multiplier relative to pipeline natural gas (`$/MMBtu` basis).
    pub base_price_usd_mmbtu_multiplier: f64,
    /// Literature source citation for thermochemistry and kinetics.
    pub literature_reference: &'static str,
    /// Broad chemical/origin category of the feedstock.
    pub category: FeedstockCategory,
}

impl HydrocarbonFeedstockSpec {
    /// Molar H/C atomic ratio of the feedstock.
    pub fn h_to_c_ratio(&self) -> f64 {
        (self.n_h as f64) / (self.n_c as f64).max(1.0)
    }

    /// Stoichiometric moles of H2 produced per mole of feedstock.
    pub fn nu_h2(&self) -> f64 {
        0.5 * (self.n_h as f64)
    }

    /// Stoichiometric moles of CO formed per mole of oxygenated feedstock.
    pub fn nu_co(&self) -> f64 {
        self.n_o as f64
    }

    /// Stoichiometric moles of solid carbon produced per mole of feedstock.
    pub fn nu_c(&self) -> f64 {
        if self.n_o == 0 {
            self.n_c as f64
        } else {
            ((self.n_c as f64) - (self.n_o as f64)).max(0.25 * (self.n_c as f64))
        }
    }

    /// Net change in gas-phase moles per mole of feedstock (`nu_H2 + nu_CO - 1`).
    pub fn gas_expansion_delta_nu(&self) -> f64 {
        self.nu_h2() + self.nu_co() - 1.0
    }

    /// Molecular weight of the nominal feedstock formula `[g/mol]`.
    pub fn molar_mass_g_mol(&self) -> f64 {
        (self.n_c as f64) * MW_C_G_MOL
            + (self.n_h as f64) * MW_H_G_MOL
            + (self.n_o as f64) * MW_O_G_MOL
    }

    /// Stoichiometric mass of feedstock consumed per unit mass of H2 produced (`[kg/kg]`).
    pub fn kg_feed_per_kg_h2(&self) -> f64 {
        self.molar_mass_g_mol() / (self.nu_h2() * MW_H2_G_MOL)
    }

    /// Stoichiometric mass of solid carbon co-produced per unit mass of H2 (`[kg/kg]`).
    pub fn kg_c_per_kg_h2(&self) -> f64 {
        (self.nu_c() * MW_C_G_MOL) / (self.nu_h2() * MW_H2_G_MOL)
    }

    /// Standard reaction enthalpy at 298.15 K normalized per mole of H2 (`[kJ/mol H2]`).
    pub fn dh_rxn_298_kj_mol_h2(&self) -> f64 {
        self.dh_rxn_298_kj_mol_feed / self.nu_h2()
    }
}

/// Errors raised when looking up a feedstock identifier.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum FeedstockError {
    /// Supplied feedstock string did not match any known canonical name or alias.
    #[error("Unsupported hydrocarbon feedstock {0:?}")]
    UnsupportedFeedstock(String),
}

/// Registry of all supported hydrocarbon, plastic, and biogenic pyrolysis feedstocks.
pub const HYDROCARBON_FEEDSTOCKS: &[HydrocarbonFeedstockSpec] = &[
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::CH4,
        name: "Methane (Pipeline Natural Gas)",
        n_c: 1,
        n_h: 4,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 74.85,
        ds_rxn_298_j_mol_k_feed: 80.80,
        dcp_rxn_j_mol_k_feed: 15.5,
        bep_e_act_offset_ev: 0.00,
        hom_a_1_s: 4.5e13,
        hom_ea_kj_mol: 356.0,
        hhv_mj_kg: 55.50,
        base_price_usd_mmbtu_multiplier: 1.00,
        literature_reference: "Upham et al., Science 2017; Palmer et al., ACS Catal. 2020",
        category: FeedstockCategory::NaturalGas,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::ASSOC_GAS,
        name: "Associated / Flare Gas (Wet C1-C4 Blend)",
        n_c: 2,
        n_h: 7,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 81.50,
        ds_rxn_298_j_mol_k_feed: 148.00,
        dcp_rxn_j_mol_k_feed: 17.5,
        bep_e_act_offset_ev: -0.10,
        hom_a_1_s: 8.5e13,
        hom_ea_kj_mol: 340.0,
        hhv_mj_kg: 53.10,
        base_price_usd_mmbtu_multiplier: 0.35,
        literature_reference: "Palmer et al., Energy Fuels 2021 (Associated Gas & C1-C3 Co-Pyrolysis)",
        category: FeedstockCategory::NaturalGas,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C2H6,
        name: "Ethane (Shale NGL)",
        n_c: 2,
        n_h: 6,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 83.82,
        ds_rxn_298_j_mol_k_feed: 174.10,
        dcp_rxn_j_mol_k_feed: 18.2,
        bep_e_act_offset_ev: -0.14,
        hom_a_1_s: 1.1e14,
        hom_ea_kj_mol: 336.0,
        hhv_mj_kg: 51.90,
        base_price_usd_mmbtu_multiplier: 0.95,
        literature_reference: "Upham et al., Science 2017; Sinfelt, Catal. Rev. 1969",
        category: FeedstockCategory::LightAlkane,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C3H8,
        name: "Propane (Wholesale LPG)",
        n_c: 3,
        n_h: 8,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 103.85,
        ds_rxn_298_j_mol_k_feed: 269.50,
        dcp_rxn_j_mol_k_feed: 21.0,
        bep_e_act_offset_ev: -0.20,
        hom_a_1_s: 2.0e14,
        hom_ea_kj_mol: 318.0,
        hhv_mj_kg: 50.35,
        base_price_usd_mmbtu_multiplier: 1.25,
        literature_reference: "Takenaka et al., J. Catal. 2004; Palmer et al., Energy Fuels 2021",
        category: FeedstockCategory::LightAlkane,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C4H10,
        name: "n-Butane (Refinery C4 Raffinate / LPG)",
        n_c: 4,
        n_h: 10,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 125.79,
        ds_rxn_298_j_mol_k_feed: 365.90,
        dcp_rxn_j_mol_k_feed: 24.0,
        bep_e_act_offset_ev: -0.23,
        hom_a_1_s: 2.5e14,
        hom_ea_kj_mol: 310.0,
        hhv_mj_kg: 49.50,
        base_price_usd_mmbtu_multiplier: 1.20,
        literature_reference: "Palmer et al., Energy Fuels 2021",
        category: FeedstockCategory::LightAlkane,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C5H12,
        name: "n-Pentane (Natural Gasoline / C5+ Condensate)",
        n_c: 5,
        n_h: 12,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 146.76,
        ds_rxn_298_j_mol_k_feed: 462.10,
        dcp_rxn_j_mol_k_feed: 27.2,
        bep_e_act_offset_ev: -0.25,
        hom_a_1_s: 3.0e14,
        hom_ea_kj_mol: 304.0,
        hhv_mj_kg: 48.80,
        base_price_usd_mmbtu_multiplier: 1.25,
        literature_reference: "NIST WebBook 2024; Gas-Plant Condensate Catalytic Cracking",
        category: FeedstockCategory::LiquidHydrocarbon,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C6H14,
        name: "n-Hexane (Straight-Run Light Naphtha)",
        n_c: 6,
        n_h: 14,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 167.19,
        ds_rxn_298_j_mol_k_feed: 558.40,
        dcp_rxn_j_mol_k_feed: 30.5,
        bep_e_act_offset_ev: -0.26,
        hom_a_1_s: 3.5e14,
        hom_ea_kj_mol: 298.0,
        hhv_mj_kg: 48.30,
        base_price_usd_mmbtu_multiplier: 1.35,
        literature_reference: "Upham et al., Science 2017 (Liquid Hydrocarbon Melt Pyrolysis)",
        category: FeedstockCategory::LiquidHydrocarbon,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C6H12,
        name: "Cyclohexane (Naphthenic Ring Cut / LOHC)",
        n_c: 6,
        n_h: 12,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 123.40,
        ds_rxn_298_j_mol_k_feed: 518.50,
        dcp_rxn_j_mol_k_feed: 29.0,
        bep_e_act_offset_ev: -0.28,
        hom_a_1_s: 3.2e14,
        hom_ea_kj_mol: 294.0,
        hhv_mj_kg: 46.60,
        base_price_usd_mmbtu_multiplier: 1.38,
        literature_reference: "Sinfelt, Catal. Rev. 1969; Cycloalkane Dehydrogenation & Pyrolysis",
        category: FeedstockCategory::CycloalkaneOlefin,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C8H18,
        name: "n-Octane (Heavy Naphtha / Gasoline Surrogate)",
        n_c: 8,
        n_h: 18,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 208.45,
        ds_rxn_298_j_mol_k_feed: 751.20,
        dcp_rxn_j_mol_k_feed: 36.0,
        bep_e_act_offset_ev: -0.29,
        hom_a_1_s: 4.5e14,
        hom_ea_kj_mol: 290.0,
        hhv_mj_kg: 47.90,
        base_price_usd_mmbtu_multiplier: 1.45,
        literature_reference: "Palmer et al., Energy Fuels 2021; Logistics Fuel Pyrolysis",
        category: FeedstockCategory::LiquidHydrocarbon,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C12H26,
        name: "n-Dodecane (Kerosene / Middle Distillate Diesel)",
        n_c: 12,
        n_h: 26,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 290.90,
        ds_rxn_298_j_mol_k_feed: 1136.50,
        dcp_rxn_j_mol_k_feed: 48.0,
        bep_e_act_offset_ev: -0.32,
        hom_a_1_s: 6.0e14,
        hom_ea_kj_mol: 280.0,
        hhv_mj_kg: 47.20,
        base_price_usd_mmbtu_multiplier: 1.55,
        literature_reference: "Upham et al., Science 2017 (Diesel/Distillate Molten Metal Pyrolysis)",
        category: FeedstockCategory::LiquidHydrocarbon,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C16H34,
        name: "n-Hexadecane / Cetane (Heavy Gas Oil / Slack Wax)",
        n_c: 16,
        n_h: 34,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 373.30,
        ds_rxn_298_j_mol_k_feed: 1521.80,
        dcp_rxn_j_mol_k_feed: 60.0,
        bep_e_act_offset_ev: -0.34,
        hom_a_1_s: 7.5e14,
        hom_ea_kj_mol: 274.0,
        hhv_mj_kg: 46.80,
        base_price_usd_mmbtu_multiplier: 1.30,
        literature_reference: "Upham et al., Science 2017 (Cetane C16H34 Molten Bi-Ni Pyrolysis)",
        category: FeedstockCategory::LiquidHydrocarbon,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C10H20_PE,
        name: "Waste Polyolefin Pyrolysis Oil (PE/PP -(CH2)-n)",
        n_c: 10,
        n_h: 20,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 165.00,
        ds_rxn_298_j_mol_k_feed: 890.00,
        dcp_rxn_j_mol_k_feed: 41.0,
        bep_e_act_offset_ev: -0.31,
        hom_a_1_s: 5.2e14,
        hom_ea_kj_mol: 282.0,
        hhv_mj_kg: 46.20,
        base_price_usd_mmbtu_multiplier: 0.45,
        literature_reference: "Jie et al., Nature Catal. 2020; Williams et al. (Waste Polyolefin to H2 + CNTs)",
        category: FeedstockCategory::WastePlastic,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::BIOMETHANE,
        name: "Biomethane / RNG (Upgraded Anaerobic Biogas)",
        n_c: 1,
        n_h: 4,
        n_o: 0,
        dh_rxn_298_kj_mol_feed: 74.85,
        ds_rxn_298_j_mol_k_feed: 80.80,
        dcp_rxn_j_mol_k_feed: 15.5,
        bep_e_act_offset_ev: 0.00,
        hom_a_1_s: 4.5e13,
        hom_ea_kj_mol: 356.0,
        hhv_mj_kg: 55.50,
        base_price_usd_mmbtu_multiplier: 0.85,
        literature_reference: "timmerberg et al., Energy Convers. Manag. 2020 (Carbon-Negative Biomethane Pyrolysis)",
        category: FeedstockCategory::BiomassBiogenic,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::BIOGAS,
        name: "Raw Anaerobic Digester / Landfill Biogas (CH4 + CO2)",
        n_c: 2,
        n_h: 6,
        n_o: 1,
        dh_rxn_298_kj_mol_feed: 136.00,
        ds_rxn_298_j_mol_k_feed: 212.00,
        dcp_rxn_j_mol_k_feed: 20.0,
        bep_e_act_offset_ev: -0.06,
        hom_a_1_s: 6.0e13,
        hom_ea_kj_mol: 345.0,
        hhv_mj_kg: 33.50,
        base_price_usd_mmbtu_multiplier: 0.45,
        literature_reference: "Palmer et al., Renew. Sustain. Energy Rev. 2021 (Direct Biogas Pyrolysis)",
        category: FeedstockCategory::BiomassBiogenic,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C18H34O2_LIPID,
        name: "Waste Cooking Oil / Tall Oil Bio-Lipid (C18H34O2)",
        n_c: 18,
        n_h: 34,
        n_o: 2,
        dh_rxn_298_kj_mol_feed: 348.00,
        ds_rxn_298_j_mol_k_feed: 1680.00,
        dcp_rxn_j_mol_k_feed: 64.0,
        bep_e_act_offset_ev: -0.33,
        hom_a_1_s: 7.0e14,
        hom_ea_kj_mol: 275.0,
        hhv_mj_kg: 39.60,
        base_price_usd_mmbtu_multiplier: 0.80,
        literature_reference: "Czernik & French, Energy Fuels 2006 (Catalytic Pyrolysis of Waste Lipids to H2)",
        category: FeedstockCategory::BiomassBiogenic,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C3H8O3_GLYCEROL,
        name: "Crude Biodiesel Glycerol Byproduct (C3H8O3)",
        n_c: 3,
        n_h: 8,
        n_o: 2,
        dh_rxn_298_kj_mol_feed: 138.00,
        ds_rxn_298_j_mol_k_feed: 410.00,
        dcp_rxn_j_mol_k_feed: 28.0,
        bep_e_act_offset_ev: -0.27,
        hom_a_1_s: 3.8e14,
        hom_ea_kj_mol: 288.0,
        hhv_mj_kg: 19.20,
        base_price_usd_mmbtu_multiplier: 0.50,
        literature_reference: "Valliyappan et al., Int. J. Hydrogen Energy 2008 (Glycerol Pyrolysis to H2 + Carbon)",
        category: FeedstockCategory::BiomassBiogenic,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C6H10O2_BIOOIL,
        name: "Fast-Pyrolysis Bio-Oil (Hydro-Deoxygenated C6H10O2)",
        n_c: 6,
        n_h: 10,
        n_o: 2,
        dh_rxn_298_kj_mol_feed: 122.00,
        ds_rxn_298_j_mol_k_feed: 540.00,
        dcp_rxn_j_mol_k_feed: 32.0,
        bep_e_act_offset_ev: -0.26,
        hom_a_1_s: 3.4e14,
        hom_ea_kj_mol: 292.0,
        hhv_mj_kg: 26.50,
        base_price_usd_mmbtu_multiplier: 0.65,
        literature_reference: "Wang et al., Ind. Eng. Chem. Res. 1997 (Catalytic Cracking of Bio-Oil to H2 + Biochar)",
        category: FeedstockCategory::BiomassBiogenic,
    },
    HydrocarbonFeedstockSpec {
        formula: FeedstockName::C6H10O4_BIOMASS,
        name: "Torrefied Lignocellulosic Biomass (Woody/Ag C6H10O4)",
        n_c: 6,
        n_h: 10,
        n_o: 4,
        dh_rxn_298_kj_mol_feed: 118.00,
        ds_rxn_298_j_mol_k_feed: 590.00,
        dcp_rxn_j_mol_k_feed: 34.0,
        bep_e_act_offset_ev: -0.24,
        hom_a_1_s: 2.8e14,
        hom_ea_kj_mol: 296.0,
        hhv_mj_kg: 20.80,
        base_price_usd_mmbtu_multiplier: 0.50,
        literature_reference: "Chen et al., Prog. Energy Combust. Sci. 2021 (Biomass Catalytic Pyrolysis for H2 + Biochar)",
        category: FeedstockCategory::BiomassBiogenic,
    },
];

/// Look up the static [`HydrocarbonFeedstockSpec`] for `name`.
pub const fn feedstock_spec(name: FeedstockName) -> &'static HydrocarbonFeedstockSpec {
    let idx = match name {
        FeedstockName::CH4 => 0,
        FeedstockName::ASSOC_GAS => 1,
        FeedstockName::C2H6 => 2,
        FeedstockName::C3H8 => 3,
        FeedstockName::C4H10 => 4,
        FeedstockName::C5H12 => 5,
        FeedstockName::C6H14 => 6,
        FeedstockName::C6H12 => 7,
        FeedstockName::C8H18 => 8,
        FeedstockName::C12H26 => 9,
        FeedstockName::C16H34 => 10,
        FeedstockName::C10H20_PE => 11,
        FeedstockName::BIOMETHANE => 12,
        FeedstockName::BIOGAS => 13,
        FeedstockName::C18H34O2_LIPID => 14,
        FeedstockName::C3H8O3_GLYCEROL => 15,
        FeedstockName::C6H10O2_BIOOIL => 16,
        FeedstockName::C6H10O4_BIOMASS => 17,
    };
    &HYDROCARBON_FEEDSTOCKS[idx]
}

/// Resolve an optional feedstock name or alias (defaulting to CH4) to its spec.
pub fn resolve_feedstock(
    feedstock: Option<&str>,
) -> Result<&'static HydrocarbonFeedstockSpec, FeedstockError> {
    let Some(raw) = feedstock.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(feedstock_spec(DEFAULT_FEEDSTOCK));
    };
    let canonical = match raw.to_ascii_lowercase().as_str() {
        "ch4" | "methane" | "natural_gas" => FeedstockName::CH4,
        "assoc_gas" | "associated_gas" | "flare_gas" | "wet_gas" => FeedstockName::ASSOC_GAS,
        "c2h6" | "ethane" | "ngl" => FeedstockName::C2H6,
        "c3h8" | "propane" | "lpg" => FeedstockName::C3H8,
        "c4h10" | "butane" | "n-butane" | "raffinate" => FeedstockName::C4H10,
        "c5h12" | "pentane" | "n-pentane" | "condensate" | "natural_gasoline" => {
            FeedstockName::C5H12
        }
        "c6h14" | "hexane" | "n-hexane" | "naphtha" | "light_naphtha" => FeedstockName::C6H14,
        "c6h12" | "cyclohexane" | "naphthene" => FeedstockName::C6H12,
        "c8h18" | "octane" | "n-octane" | "gasoline" | "heavy_naphtha" => FeedstockName::C8H18,
        "c12h26" | "dodecane" | "n-dodecane" | "diesel" | "kerosene" | "distillate" => {
            FeedstockName::C12H26
        }
        "c16h34" | "hexadecane" | "cetane" | "heavy_gas_oil" | "slack_wax" => {
            FeedstockName::C16H34
        }
        "c10h20_pe" | "waste_plastic" | "polyolefin" | "pe_wax" | "plastic_oil" => {
            FeedstockName::C10H20_PE
        }
        "biomethane" | "rng" | "renewable_natural_gas" => FeedstockName::BIOMETHANE,
        "biogas" | "landfill_gas" | "digester_gas" => FeedstockName::BIOGAS,
        "c18h34o2_lipid" | "waste_cooking_oil" | "yellow_grease" | "tall_oil" | "bio_lipid" => {
            FeedstockName::C18H34O2_LIPID
        }
        "c3h8o3_glycerol" | "glycerol" | "crude_glycerol" => FeedstockName::C3H8O3_GLYCEROL,
        "c6h10o2_biooil" | "bio_oil" | "biooil" | "pyrolysis_bio_oil" => {
            FeedstockName::C6H10O2_BIOOIL
        }
        "c6h10o4_biomass" | "biomass" | "lignocellulose" | "wood_biomass"
        | "torrefied_biomass" => FeedstockName::C6H10O4_BIOMASS,
        _ => return Err(FeedstockError::UnsupportedFeedstock(raw.to_owned())),
    };
    Ok(feedstock_spec(canonical))
}

/// Compute Kirchhoff-adjusted reaction enthalpy `[kJ/mol feed]` at `t_k`.
pub fn feedstock_reaction_enthalpy_kj_mol(
    t_k: f64,
    spec: &HydrocarbonFeedstockSpec,
) -> f64 {
    let dt = t_k.max(298.15) - 298.15;
    spec.dh_rxn_298_kj_mol_feed + 1e-3 * spec.dcp_rxn_j_mol_k_feed * dt
}

/// Solve thermodynamic equilibrium conversion for `spec` at `t_k`, `p_pa`, and `y_feed_inlet`.
pub fn feedstock_equilibrium_conversion(
    t_k: f64,
    p_pa: f64,
    spec: &HydrocarbonFeedstockSpec,
    y_feed_inlet: f64,
) -> f64 {
    let t_eff = t_k.max(300.0);
    let dt = t_eff - 298.15;
    let dh_j = spec.dh_rxn_298_kj_mol_feed * 1000.0 + spec.dcp_rxn_j_mol_k_feed * dt;
    let ds_j_k = spec.ds_rxn_298_j_mol_k_feed + spec.dcp_rxn_j_mol_k_feed * (t_eff / 298.15).ln();
    let dg_j = dh_j - t_eff * ds_j_k;
    let ln_k_eq = (-dg_j / (R_J_MOL_K * t_eff)).clamp(-60.0, 60.0);
    let k_eq = ln_k_eq.exp();

    let p_bar = (p_pa / 1e5).max(1e-3);
    let y0 = y_feed_inlet.clamp(1e-4, 1.0);
    let nu_gas = spec.nu_h2() + spec.nu_co();

    let mut lo = 1e-9_f64;
    let mut hi = 0.999_f64;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let n_tot = 1.0 + (nu_gas - 1.0) * y0 * mid;
        let denom = ((y0 * (1.0 - mid)) * n_tot.powf(nu_gas - 1.0)).max(1e-30);
        let lhs = (nu_gas * y0 * mid).powf(nu_gas) * p_bar.powf(nu_gas - 1.0) / denom;
        if lhs < k_eq {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)).clamp(0.0, 0.999)
}

/// Adjust a CH4-referenced catalyst barrier `[eV]` for `spec` via its BEP offset.
pub fn effective_catalyst_barrier_for_feedstock(
    catalyst_e_act_ch4_ev: f64,
    spec: &HydrocarbonFeedstockSpec,
) -> f64 {
    if spec.formula == DEFAULT_FEEDSTOCK || spec.bep_e_act_offset_ev == 0.0 {
        catalyst_e_act_ch4_ev
    } else {
        (catalyst_e_act_ch4_ev + spec.bep_e_act_offset_ev).max(0.18)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_default_and_aliases() {
        assert_eq!(resolve_feedstock(None).unwrap().formula, FeedstockName::CH4);
        assert_eq!(
            resolve_feedstock(Some("diesel")).unwrap().formula,
            FeedstockName::C12H26
        );
        assert_eq!(
            resolve_feedstock(Some("biomass")).unwrap().formula,
            FeedstockName::C6H10O4_BIOMASS
        );
        assert!(resolve_feedstock(Some("not_a_feedstock")).is_err());
    }

    #[test]
    fn stoichiometry_and_equilibrium_sanity() {
        let ch4 = feedstock_spec(FeedstockName::CH4);
        assert!((ch4.nu_h2() - 2.0).abs() < 1e-12);
        assert!((ch4.nu_c() - 1.0).abs() < 1e-12);
        assert!((ch4.h_to_c_ratio() - 4.0).abs() < 1e-12);
        let x_low = feedstock_equilibrium_conversion(700.0, 101325.0, ch4, 0.95);
        let x_high = feedstock_equilibrium_conversion(1200.0, 101325.0, ch4, 0.95);
        assert!(x_high > x_low);
    }
}
