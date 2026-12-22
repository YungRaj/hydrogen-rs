//! Shared application-specific physical scope checks for encoded candidates (ADR 0001).

use serde::{Deserialize, Serialize};

/// Application identifier for turquoise methane pyrolysis.
pub const APPLICATION_PYROLYSIS: &str = "turquoise_pyrolysis";
/// Application identifier for PEM fuel cell cathode ORR catalysis.
pub const APPLICATION_PEMFC: &str = "pemfc_cathode";
/// Minimum operating temperature `[K]` for the turquoise pyrolysis regime.
pub const TURQUOISE_PYROLYSIS_MIN_T_K: f64 = 700.0;

/// Material classes directly realizable as solid PEMFC cathode catalyst layers.
pub const DIRECT_PEMFC_CATHODE_CLASSES: &[&str] = &[
    "SolidCatalyst",
    "SupportedNanoparticle",
    "HEA",
    "SAC",
    "DAC",
    "SAA",
    "Perovskite",
    "Spinel",
    "MOF",
    "COF",
    "MetalFreeCarbon",
    "MAXPhase",
    "MXene",
];

/// Material classes excluded from direct PEMFC cathode catalyst-layer screening.
pub const OUT_OF_SCOPE_PEMFC_CATHODE_CLASSES: &[&str] = &["MetalHydride", "MoltenMetal"];

/// Material classes eligible for the slab coking index descriptor (`ΔE_C - 2ΔE_H`).
pub const SLAB_COKING_INDEX_CLASSES: &[&str] = &[
    "SolidCatalyst",
    "HEA",
    "SAC",
    "DAC",
    "SAA",
    "Perovskite",
    "Spinel",
    "MOF",
    "COF",
    "MetalFreeCarbon",
    "MAXPhase",
    "MXene",
    "MetalHydride",
    "SupportedNanoparticle",
];

/// Material classes without a solid slab where the slab coking index does not apply.
pub const OUT_OF_SCOPE_SLAB_COKING_CLASSES: &[&str] = &["MoltenMetal"];
/// Material classes exempt from per-class validation batch quotas.
pub const VALIDATION_QUOTA_EXEMPT_CLASSES: &[&str] = &["MetalHydride"];
/// Material classes whose encoded phases do not survive turquoise pyrolysis conditions.
pub const OUT_OF_SCOPE_TURQUOISE_PYROLYSIS_CLASSES: &[&str] =
    &["MetalHydride", "MOF", "COF", "MXene", "Perovskite"];

/// Host metals and their melting points `[K]` that may liquefy under operating temperatures.
pub const LOW_MELTING_HOST_METALS_K: &[(&str, f64)] = &[
    ("Hg", 234.3),
    ("Ga", 302.9),
    ("Cs", 301.6),
    ("Rb", 312.5),
    ("K", 336.5),
    ("Na", 371.0),
    ("In", 429.8),
    ("Li", 453.7),
    ("Se", 494.0),
    ("Sn", 505.1),
    ("Bi", 544.7),
    ("Tl", 577.0),
    ("Cd", 594.2),
    ("Pb", 600.6),
    ("Zn", 692.7),
    ("Te", 722.7),
    ("Sb", 903.8),
    ("Mg", 923.0),
    ("Al", 933.5),
    ("Ba", 1000.0),
    ("Sr", 1050.0),
    ("Ce", 1068.0),
    ("Yb", 1097.0),
    ("Eu", 1099.0),
    ("Ca", 1115.0),
    ("La", 1193.0),
    ("Pr", 1208.0),
];

/// Strongly oxophilic / bulk-carbide-forming metals that cannot remain metallic in flowing
/// `H2/CH4` at 973–1073 K (irreducible oxides or bulk `MC`/`MC2` carbides/hydrides).
pub const PYROLYSIS_OXOPHILIC_NONREDUCIBLE_METALS: &[&str] = &[
    "Sc", "Y", "Zr", "Hf", "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Dy", "Er", "Yb", "Be", "Mg",
    "Ca", "Sr", "Ba", "Li", "Na", "K", "Rb", "Cs", "Al",
];

/// Elements that volatilize or form toxic hydrides at methane pyrolysis temperatures.
pub const PYROLYSIS_VOLATILE_ELEMENTS: &[&str] = &[
    "Zn", "Te", "Cd", "Hg", "Se", "As", "Br", "Cl", "F", "I", "Li", "Na", "K", "Rb", "Cs",
];

/// Single-atom metals prone to demetallation and volatilization under reducing pyrolysis conditions.
pub const PYROLYSIS_DEMETALLATING_SINGLE_ATOMS: &[&str] =
    &["Zn", "Cd", "Hg", "Ga", "In", "Tl", "Pb", "Bi", "Sb", "Sn", "Al", "Ag"];

// Non-metals that volatilize (H2S/H2O/HX) or passivate bare metallic slabs under reducing H2/CH4.
// Interstitial carbide/nitride/phosphide/boride formers (C, N, P, B) are routed to true rocksalt
// B1(100) slabs in orchestration::build_candidate_structure instead of being dropped.
const SOLID_EXCLUDED_NONMETALS: &[&str] = &[
    "O", "S", "H", "F", "Cl", "Br", "I", "Se", "Te",
];

const SAC_DESORBING_AXIAL_LIGANDS: &[&str] = &[
    "CO", "NO", "CN", "OH", "OOH", "O2", "SH", "NH2", "NH3", "H2O", "py", "pyridine", "imidazole",
];

/// Physical admissibility classification from ADR 0001 scope checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeStatus {
    /// Candidate is physically plausible within the target application regime.
    Candidate,
    /// Candidate is excluded due to phase instability, melting, or volatilization.
    OutOfScope,
    /// Applicability could not be determined (e.g., unrecognized class or application).
    Unknown,
}

/// Outcome of an application-specific physical scope evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeResult {
    /// Classification status for the candidate genome.
    pub status: ScopeStatus,
    /// Human-readable explanation when `status` is `OutOfScope` or `Unknown`.
    pub reason: Option<String>,
}

impl ScopeResult {
    fn candidate() -> Self {
        Self {
            status: ScopeStatus::Candidate,
            reason: None,
        }
    }

    fn out_of_scope(reason: impl Into<String>) -> Self {
        Self {
            status: ScopeStatus::OutOfScope,
            reason: Some(reason.into()),
        }
    }

    fn unknown(reason: impl Into<String>) -> Self {
        Self {
            status: ScopeStatus::Unknown,
            reason: Some(reason.into()),
        }
    }
}

/// Typed representation of an element in an encoded catalyst genome tuple.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GenomeElement {
    /// String token (e.g., material class, element symbol, facet, or support).
    Str(String),
    /// Signed 64-bit integer parameter (e.g., temperature `[K]` or loading `[ppm]`).
    Int(i64),
    /// Floating-point parameter (e.g., strain, fraction, or pore size).
    Float(f64),
    /// Boolean flag.
    Bool(bool),
    /// Nested list of genome elements (e.g., dopants or HEA components).
    List(Vec<GenomeElement>),
    /// Null / absent value.
    Null,
}

impl GenomeElement {
    /// Convert the element to a string representation, returning `""` for lists and `"None"` for null.
    pub fn as_str_lossy(&self) -> String {
        match self {
            Self::Str(s) => s.clone(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => f.to_string(),
            Self::Bool(b) => b.to_string(),
            Self::List(_) => String::new(),
            Self::Null => "None".to_owned(),
        }
    }

    /// Extract the numeric value as `f64` when the element is `Int` or `Float`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// Extract the numeric value as `i64` when the element is `Int` or `Float`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Float(f) => Some(*f as i64),
            _ => None,
        }
    }
}

/// Return the melting point `[K]` if `sym` is a low-melting host metal.
pub fn low_melting_host_k(sym: &str) -> Option<f64> {
    LOW_MELTING_HOST_METALS_K
        .iter()
        .find(|&&(k, _)| k == sym)
        .map(|&(_, tm)| tm)
}

/// Return the elemental bulk melting point `[K]` for sintering and phase-state checks.
pub fn melting_point_k(sym: &str) -> Option<f64> {
    if let Some(tm) = low_melting_host_k(sym) {
        return Some(tm);
    }
    match sym {
        "Ag" => Some(1234.9),
        "Nd" => Some(1297.0),
        "Au" => Some(1337.3),
        "Sm" => Some(1345.0),
        "Cu" => Some(1357.8),
        "Mn" => Some(1519.0),
        "Be" => Some(1560.0),
        "Gd" => Some(1585.0),
        "Ge" => Some(1211.4),
        "Si" => Some(1687.0),
        "Dy" => Some(1680.0),
        "Ni" => Some(1728.0),
        "Co" => Some(1768.0),
        "Er" => Some(1802.0),
        "Y" => Some(1799.0),
        "Fe" => Some(1811.0),
        "Sc" => Some(1814.0),
        "Pd" => Some(1828.1),
        "Ti" => Some(1941.0),
        "Pt" => Some(2041.4),
        "Zr" => Some(2128.0),
        "Cr" => Some(2180.0),
        "V" => Some(2183.0),
        "Rh" => Some(2237.0),
        "B" => Some(2349.0),
        "Hf" => Some(2506.0),
        "Ru" => Some(2607.0),
        "Ir" => Some(2719.0),
        "Nb" => Some(2750.0),
        "Mo" => Some(2896.0),
        "Ta" => Some(3290.0),
        "Os" => Some(3306.0),
        "Re" => Some(3459.0),
        "W" => Some(3695.0),
        "C" => Some(3823.0),
        _ => None,
    }
}

fn pyrolysis_class_status(material_class: &str) -> Option<&'static str> {
    match material_class {
        "MetalHydride" => Some(
            "encoded hydride phase is not present under flowing CH4 at >=~700 K (P_H2~0; residual metal carburizes; leftover metal is not this genome)",
        ),
        "MOF" => Some(
            "encoded MOF framework does not survive 773-1300 K; residue is a carbonized MOF-derived composite (precursor, not the genome)",
        ),
        "COF" => Some(
            "encoded COF does not survive 773-1300 K; residue is carbonaceous, not the covalent framework genome",
        ),
        "MXene" => Some(
            "MXene terminations are lost and Ti3C2Tx converts toward TiC; the encoded MXene is not the high-T solid",
        ),
        "Perovskite" => Some(
            "under reducing CH4 the perovskite exsolves metal; working catalyst is not the encoded ABO3 genome",
        ),
        _ => None,
    }
}

/// Evaluate whether `genome` is within scope for PEMFC cathode ORR catalysis.
pub fn pemfc_cathode_scope(genome: &[GenomeElement]) -> ScopeResult {
    let material_class = genome.first().map(GenomeElement::as_str_lossy).unwrap_or_default();
    if OUT_OF_SCOPE_PEMFC_CATHODE_CLASSES.contains(&material_class.as_str()) {
        return ScopeResult::out_of_scope(format!(
            "{material_class} has no encoded solid catalyst-layer realization"
        ));
    }
    if !DIRECT_PEMFC_CATHODE_CLASSES.contains(&material_class.as_str()) {
        return ScopeResult::unknown("unrecognized material class");
    }
    let host_idx = if material_class == "SAA" { 2 } else { 1 };
    if matches!(
        material_class.as_str(),
        "SolidCatalyst" | "SupportedNanoparticle" | "SAA"
    ) {
        if let Some(host_el) = genome.get(host_idx) {
            let host = host_el.as_str_lossy();
            if low_melting_host_k(&host).is_some() {
                return ScopeResult::out_of_scope(format!(
                    "{material_class} host {host} is liquid or rapidly acid-soluble under PEMFC cathode operating conditions (353.15 K, pH ~ 0)"
                ));
            }
        }
    }
    ScopeResult::candidate()
}

/// Evaluate whether `genome` supports the solid-slab coking index descriptor.
pub fn slab_coking_index_scope(genome: &[GenomeElement]) -> ScopeResult {
    let Some(first) = genome.first() else {
        return ScopeResult::unknown("unrecognized material class");
    };
    let material_class = first.as_str_lossy();
    if OUT_OF_SCOPE_SLAB_COKING_CLASSES.contains(&material_class.as_str()) {
        return ScopeResult::out_of_scope(format!(
            "{material_class} has no slab; coking_index=ΔE_C-2ΔE_H is not a melt carbon-separation descriptor"
        ));
    }
    if !SLAB_COKING_INDEX_CLASSES.contains(&material_class.as_str()) {
        return ScopeResult::unknown("unrecognized material class");
    }
    ScopeResult::candidate()
}

/// Check whether `genome` remains phase-stable at temperature `t_k` `[K]` for `application`.
pub fn phase_stable_at_application_t(
    genome: &[GenomeElement],
    t_k: Option<f64>,
    application: &str,
) -> ScopeResult {
    if application == APPLICATION_PEMFC {
        return pemfc_cathode_scope(genome);
    }
    if application != APPLICATION_PYROLYSIS {
        return ScopeResult::unknown(format!("unrecognized application '{application}'"));
    }

    let Some(first) = genome.first() else {
        return ScopeResult::unknown("missing material class");
    };
    let material_class = first.as_str_lossy();
    if material_class.is_empty() {
        return ScopeResult::unknown("missing material class");
    }

    if !SLAB_COKING_INDEX_CLASSES.contains(&material_class.as_str())
        && material_class != "MoltenMetal"
    {
        return ScopeResult::unknown(format!("unrecognized material class '{material_class}'"));
    }
    if let Some(reason) = pyrolysis_class_status(&material_class) {
        return ScopeResult::out_of_scope(reason);
    }
    if let Some(t) = t_k {
        if !t.is_finite() {
            return ScopeResult::out_of_scope("non-finite temperature");
        }
        if t < TURQUOISE_PYROLYSIS_MIN_T_K {
            return ScopeResult::unknown(format!("T={t} K below turquoise pyrolysis band"));
        }
    }

    let effective_t_k = if let Some(t) = t_k {
        t
    } else if matches!(material_class.as_str(), "MoltenMetal" | "HEA") {
        genome
            .get(4)
            .and_then(GenomeElement::as_f64)
            .map(|t| t.max(1073.15))
            .unwrap_or(1073.15)
    } else {
        1073.15
    };

    let host_idx = if material_class == "SAA" { 2 } else { 1 };
    let t_solid_check = effective_t_k.max(1073.15);
    if matches!(
        material_class.as_str(),
        "SolidCatalyst" | "SupportedNanoparticle" | "SAA"
    ) {
        if let Some(host_el) = genome.get(host_idx) {
            let host = host_el.as_str_lossy();
            if let Some(tm_k) = melting_point_k(&host) {
                if t_solid_check > tm_k {
                    return ScopeResult::out_of_scope(format!(
                        "{material_class} host {host} melts at {tm_k} K < pyrolysis T ({t_solid_check:.1} K; use MoltenMetal pathway)"
                    ));
                }
                if t_solid_check > 0.85 * tm_k {
                    return ScopeResult::out_of_scope(format!(
                        "{material_class} host {host} is at {:.0}% of Tm ({tm_k:.0} K), above solid Tammann/sintering limit",
                        100.0 * t_solid_check / tm_k
                    ));
                }
            }
            if PYROLYSIS_OXOPHILIC_NONREDUCIBLE_METALS.contains(&host.as_str()) {
                return ScopeResult::out_of_scope(format!(
                    "{material_class} host {host} is strongly oxophilic/carbide-forming and cannot remain metallic under H2/CH4 at {t_solid_check:.0} K"
                ));
            }
        }
    }

    if matches!(
        material_class.as_str(),
        "SolidCatalyst" | "SupportedNanoparticle"
    ) {
        let dop_idx = if material_class == "SolidCatalyst" { 5 } else { 6 };
        let nsub_idx = if material_class == "SolidCatalyst" { 6 } else { 7 };
        let n_sub = genome.get(nsub_idx).and_then(GenomeElement::as_i64).unwrap_or(0);
        if n_sub > 0 {
            if let Some(GenomeElement::List(dops)) = genome.get(dop_idx) {
                let bad: Vec<String> = dops
                    .iter()
                    .map(GenomeElement::as_str_lossy)
                    .filter(|d| {
                        PYROLYSIS_VOLATILE_ELEMENTS.contains(&d.as_str())
                            || low_melting_host_k(d).is_some_and(|tm| t_solid_check > tm)
                            || PYROLYSIS_OXOPHILIC_NONREDUCIBLE_METALS.contains(&d.as_str())
                            || SOLID_EXCLUDED_NONMETALS.contains(&d.as_str())
                    })
                    .collect();
                if !bad.is_empty() {
                    return ScopeResult::out_of_scope(format!(
                        "{material_class} dopant(s) {bad:?} volatilize, melt, or oxidize/carburize irreversibly at pyrolysis temperatures"
                    ));
                }
            }
        }
    }

    if material_class == "SAA" {
        if let Some(el) = genome.get(1) {
            let trace = el.as_str_lossy();
            if PYROLYSIS_VOLATILE_ELEMENTS.contains(&trace.as_str())
                || low_melting_host_k(&trace).is_some_and(|tm| t_solid_check > tm)
                || PYROLYSIS_OXOPHILIC_NONREDUCIBLE_METALS.contains(&trace.as_str())
            {
                return ScopeResult::out_of_scope(format!(
                    "SAA trace element {trace} is volatile, liquid, or non-reducible at pyrolysis temperatures"
                ));
            }
        }
    }

    if material_class == "HEA" {
        if let Some(GenomeElement::List(comps)) = genome.get(1) {
            let bad: Vec<String> = comps
                .iter()
                .map(GenomeElement::as_str_lossy)
                .filter(|c| {
                    PYROLYSIS_VOLATILE_ELEMENTS.contains(&c.as_str())
                        || low_melting_host_k(c).is_some()
                        || melting_point_k(c).is_some_and(|tm| t_solid_check > 0.85 * tm)
                        || PYROLYSIS_OXOPHILIC_NONREDUCIBLE_METALS.contains(&c.as_str())
                })
                .collect();
            if !bad.is_empty() {
                return ScopeResult::out_of_scope(format!(
                    "HEA component(s) {bad:?} melt/boil, severely sinter (>0.85 Tm), or oxidize/carburize irreversibly under pyrolysis conditions"
                ));
            }
        }
    }

    if material_class == "MoltenMetal" && genome.len() >= 3 {
        let host_m = genome[1].as_str_lossy();
        let prom_m = genome[2].as_str_lossy();
        if PYROLYSIS_VOLATILE_ELEMENTS.contains(&host_m.as_str()) {
            return ScopeResult::out_of_scope(format!(
                "MoltenMetal host {host_m} boils/volatilizes or forms toxic hydride gas (H2Te/Zn vapor) at pyrolysis temperatures"
            ));
        }
        if let Some(tm_k) = melting_point_k(&host_m) {
            if effective_t_k < tm_k {
                return ScopeResult::out_of_scope(format!(
                    "MoltenMetal host {host_m} is still solid at {effective_t_k:.1} K (Tm = {tm_k:.1} K)"
                ));
            }
        }
        if !matches!(prom_m.as_str(), "None" | "none")
            && PYROLYSIS_VOLATILE_ELEMENTS.contains(&prom_m.as_str())
        {
            return ScopeResult::out_of_scope(format!(
                "MoltenMetal promoter {prom_m} is volatile at pyrolysis temperatures"
            ));
        }
    }

    if material_class == "SAC" {
        if let Some(m) = genome.get(1).map(GenomeElement::as_str_lossy) {
            if PYROLYSIS_DEMETALLATING_SINGLE_ATOMS.contains(&m.as_str()) {
                return ScopeResult::out_of_scope(format!(
                    "SAC metal {m} demetallates and volatilizes from M-Nx coordination sites under high-T reducing CH4/H2"
                ));
            }
        }
        if let Some(coord) = genome.get(2).map(GenomeElement::as_str_lossy) {
            if coord.contains("Se") {
                return ScopeResult::out_of_scope(format!(
                    "SAC seleno-coordination {coord} volatilizes as H2Se at pyrolysis temperatures"
                ));
            }
        }
        if let Some(sup) = genome.get(3).map(GenomeElement::as_str_lossy) {
            if sup == "Phosphorene" {
                return ScopeResult::out_of_scope(
                    "SAC Phosphorene support sublimes/decomposes above 650 K",
                );
            }
        }
        if let Some(ax) = genome.get(4).map(GenomeElement::as_str_lossy) {
            if PYROLYSIS_VOLATILE_ELEMENTS.contains(&ax.as_str())
                || SAC_DESORBING_AXIAL_LIGANDS.contains(&ax.as_str())
            {
                return ScopeResult::out_of_scope(format!(
                    "SAC axial ligand {ax} desorbs at pyrolysis temperatures"
                ));
            }
        }
    }

    if material_class == "DAC" {
        if genome.len() > 2 {
            let m1 = genome[1].as_str_lossy();
            let m2 = genome[2].as_str_lossy();
            if PYROLYSIS_DEMETALLATING_SINGLE_ATOMS.contains(&m1.as_str())
                || PYROLYSIS_DEMETALLATING_SINGLE_ATOMS.contains(&m2.as_str())
            {
                return ScopeResult::out_of_scope(format!(
                    "DAC pair {m1}-{m2} contains low-melting/volatile metal that demetallates at pyrolysis temperatures"
                ));
            }
        }
        if let Some(coord) = genome.get(3).map(GenomeElement::as_str_lossy) {
            if coord.contains("Se") {
                return ScopeResult::out_of_scope(format!(
                    "DAC seleno-coordination {coord} volatilizes as H2Se at pyrolysis temperatures"
                ));
            }
        }
        if let Some(sup) = genome.get(4).map(GenomeElement::as_str_lossy) {
            if sup == "Phosphorene" {
                return ScopeResult::out_of_scope(
                    "DAC Phosphorene support sublimes/decomposes above 650 K",
                );
            }
        }
    }

    if material_class == "MAXPhase" && genome.len() >= 4 {
        let a_elem = genome[2].as_str_lossy();
        let m_elem = genome[1].as_str_lossy();
        if PYROLYSIS_VOLATILE_ELEMENTS.contains(&a_elem.as_str())
            || matches!(
                a_elem.as_str(),
                "S" | "P" | "Cd" | "As" | "Tl" | "Pb" | "Bi" | "In"
            )
        {
            return ScopeResult::out_of_scope(format!(
                "MAXPhase A-element {a_elem} volatilizes (e.g. H2S/PH3) or is toxic/low-melting under pyrolysis at {effective_t_k:.0} K"
            ));
        }
        // Refractory M-site MAX phases (Ti2AlC, Zr2AlC, Hf2SnC, Sc2AlC) are covalently/metallically
        // bonded carbides/nitrides and remain stable at 1073 K (unlike bare metallic Zr/Hf/Y).
        if !matches!(m_elem.as_str(), "Ti" | "Zr" | "Hf" | "Sc")
            && PYROLYSIS_OXOPHILIC_NONREDUCIBLE_METALS.contains(&m_elem.as_str())
        {
            return ScopeResult::out_of_scope(format!(
                "MAXPhase M-element {m_elem} is strongly oxophilic/non-reducible under H2/CH4"
            ));
        }
    }

    if material_class == "Spinel" {
        if let Some(a_site) = genome.get(1).map(GenomeElement::as_str_lossy) {
            if PYROLYSIS_VOLATILE_ELEMENTS.contains(&a_site.as_str()) {
                return ScopeResult::out_of_scope(format!(
                    "Spinel A-site {a_site} volatilizes under pyrolysis temperatures"
                ));
            }
        }
        if genome
            .iter()
            .skip(1)
            .any(|g| g.as_str_lossy().eq_ignore_ascii_case("graphene_oxide"))
        {
            return ScopeResult::out_of_scope(
                "Spinel graphene_oxide support decomposes below 500 K",
            );
        }
    }

    if material_class == "MetalFreeCarbon" {
        if let Some(dop) = genome.get(5).map(GenomeElement::as_str_lossy) {
            if PYROLYSIS_VOLATILE_ELEMENTS.contains(&dop.as_str()) {
                return ScopeResult::out_of_scope(format!(
                    "MetalFreeCarbon halogen/volatile dopant {dop} desorbs at pyrolysis temperatures"
                ));
            }
        }
    }

    ScopeResult::candidate()
}

/// Return `true` if `material_class` participates in per-class validation quota reservation.
pub fn is_validation_quota_class(material_class: &str, application: Option<&str>) -> bool {
    if VALIDATION_QUOTA_EXEMPT_CLASSES.contains(&material_class) {
        return false;
    }
    match application {
        Some(APPLICATION_PYROLYSIS | "pyrolysis" | "turquoise_hydrogen") => {
            !OUT_OF_SCOPE_TURQUOISE_PYROLYSIS_CLASSES.contains(&material_class)
        }
        Some(APPLICATION_PEMFC | "fuel_cell_orr" | "fuel_cell") => {
            !OUT_OF_SCOPE_PEMFC_CATHODE_CLASSES.contains(&material_class)
        }
        _ => true,
    }
}

/// Count how many classes in `material_classes` are eligible for validation quotas under `application`.
pub fn validation_quota_class_count(
    material_classes: &[&str],
    application: Option<&str>,
) -> usize {
    material_classes
        .iter()
        .filter(|&&cls| is_validation_quota_class(cls, application))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &str) -> GenomeElement {
        GenomeElement::Str(v.to_owned())
    }

    #[test]
    fn adr0001_pyrolysis_and_pemfc_scope_rules() {
        assert_eq!(
            phase_stable_at_application_t(&[s("MetalHydride")], None, APPLICATION_PYROLYSIS)
                .status,
            ScopeStatus::OutOfScope
        );
        assert_eq!(
            phase_stable_at_application_t(
                &[s("SupportedNanoparticle"), s("Ni")],
                Some(1073.15),
                APPLICATION_PYROLYSIS
            )
            .status,
            ScopeStatus::Candidate
        );
        assert_eq!(
            phase_stable_at_application_t(
                &[s("MoltenMetal"), s("Ga"), s("Ni")],
                Some(1173.15),
                APPLICATION_PYROLYSIS
            )
            .status,
            ScopeStatus::Candidate
        );
        assert_eq!(
            pemfc_cathode_scope(&[s("MoltenMetal"), s("Ga"), s("Ni")]).status,
            ScopeStatus::OutOfScope
        );
        assert_eq!(
            pemfc_cathode_scope(&[s("HEA"), s("Pt")]).status,
            ScopeStatus::Candidate
        );
    }
}
