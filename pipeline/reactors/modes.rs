//! Canonical methane-conversion pathway modes and reactor routing.

use crate::data_models::core::{PathwayModeName, ReactorTypeName};
use thiserror::Error;

/// Default pathway mode used when none is specified (`Thermocatalytic`).
pub const DEFAULT_MODE: PathwayModeName = PathwayModeName::Thermocatalytic;

/// Canonical ordered list of all supported methane-conversion pathway modes.
pub const MODE_CHOICES: &[PathwayModeName] = &[
    PathwayModeName::Thermocatalytic,
    PathwayModeName::ThermocatalyticPfr,
    PathwayModeName::ThermocatalyticPbr,
    PathwayModeName::ThermocatalyticFluidized,
    PathwayModeName::Mmbcr,
    PathwayModeName::Ntec,
    PathwayModeName::Electrochemical,
];

/// Standard screening temperature grid `[K]` for thermal pyrolysis reactors.
pub const THERMAL_REACTOR_TEMPERATURES_K: &[f64] =
    &[773.15, 900.0, 923.15, 973.15, 1100.0, 1300.0];
/// Standard screening temperature grid `[K]` for NTEC reactors.
pub const NTEC_REACTOR_TEMPERATURES_K: &[f64] = &[423.15, 473.15];
/// Standard screening temperature grid `[K]` for electrochemical reactors.
pub const ELECTROCHEMICAL_REACTOR_TEMPERATURES_K: &[f64] = &[353.15, 823.15];

const SOLID_CLASSES: &[&str] = &[
    "SupportedNanoparticle",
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

const MOLTEN_CLASSES: &[&str] = &["MoltenMetal"];

/// Specification of a methane-conversion pathway mode and its permitted reactors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathwayMode {
    /// Canonical pathway mode identifier.
    pub name: PathwayModeName,
    /// Reactor topologies associated with this pathway mode.
    pub reactor_types: &'static [ReactorTypeName],
    /// Whether this mode requires a specialized multiphysics validation artifact.
    pub requires_specialized_validation: bool,
}

/// Metadata describing a reactor topology's physical domain and material compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReactorModel {
    /// Reactor topology identifier.
    pub reactor_type: ReactorTypeName,
    /// Physical bed or interfacial configuration label.
    pub bed_or_interface: &'static str,
    /// Underlying Cantera reactor representation, if applicable.
    pub cantera_model: Option<&'static str>,
    /// Reaction domain classification label.
    pub reaction_domain: &'static str,
    /// Material classes compatible with this reactor, or `None` if unrestricted.
    pub compatible_material_classes: Option<&'static [&'static str]>,
    /// Screening or validation fidelity tier label.
    pub fidelity: &'static str,
}

/// Errors raised when resolving or validating pathway modes and reactor lists.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ModeError {
    /// Supplied pathway mode name is not recognized.
    #[error("unknown pathway mode {0:?}")]
    UnknownPathwayMode(String),

    /// One or more supplied reactor type names are not recognized.
    #[error("unknown reactor type(s): {0:?}")]
    UnknownReactorTypes(Vec<String>),

    /// Supplied reactor list is incompatible with the selected pathway mode.
    #[error("mode '{mode}' requires reactors {expected:?}, received {received:?}")]
    IncompatibleModeReactors {
        /// Canonical name of the selected pathway mode.
        mode: &'static str,
        /// Reactor types expected for `mode`.
        expected: &'static [ReactorTypeName],
        /// Parsed reactor types that failed compatibility validation.
        received: Vec<ReactorTypeName>,
    },
}

/// Parse an optional mode string into its canonical [`PathwayMode`] specification.
pub fn resolve_pathway_mode(mode: Option<&str>) -> Result<PathwayMode, ModeError> {
    let normalized = mode
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let name = match normalized.as_deref() {
        None => DEFAULT_MODE,
        Some(s) => PathwayModeName::parse(s)
            .ok_or_else(|| ModeError::UnknownPathwayMode(mode.unwrap_or_default().to_owned()))?,
    };
    Ok(pathway_mode_spec(name))
}

/// Return the static [`PathwayMode`] specification for `name`.
pub const fn pathway_mode_spec(name: PathwayModeName) -> PathwayMode {
    use ReactorTypeName::*;
    match name {
        PathwayModeName::Thermocatalytic => PathwayMode {
            name,
            reactor_types: &[PFR, PBR, Fluidized],
            requires_specialized_validation: false,
        },
        PathwayModeName::ThermocatalyticPfr => PathwayMode {
            name,
            reactor_types: &[PFR],
            requires_specialized_validation: false,
        },
        PathwayModeName::ThermocatalyticPbr => PathwayMode {
            name,
            reactor_types: &[PBR],
            requires_specialized_validation: false,
        },
        PathwayModeName::ThermocatalyticFluidized => PathwayMode {
            name,
            reactor_types: &[Fluidized],
            requires_specialized_validation: false,
        },
        PathwayModeName::Mmbcr => PathwayMode {
            name,
            reactor_types: &[MMBCR],
            requires_specialized_validation: false,
        },
        PathwayModeName::Ntec => PathwayMode {
            name,
            reactor_types: &[NTEC],
            requires_specialized_validation: true,
        },
        PathwayModeName::Electrochemical => PathwayMode {
            name,
            reactor_types: &[Electrochemical],
            requires_specialized_validation: true,
        },
    }
}

/// Return the static [`ReactorModel`] metadata for `reactor_type`.
pub const fn reactor_model(reactor_type: ReactorTypeName) -> ReactorModel {
    match reactor_type {
        ReactorTypeName::PFR => ReactorModel {
            reactor_type,
            bed_or_interface: "fixed_packed_bed",
            cantera_model: Some("staged_lagrangian_ideal_gas_reactors"),
            reaction_domain: "heterogeneous_gas_solid_surface",
            compatible_material_classes: Some(SOLID_CLASSES),
            fidelity: "screening_approximation",
        },
        ReactorTypeName::PBR => ReactorModel {
            reactor_type,
            bed_or_interface: "catalytic_packed_bed_pellet",
            cantera_model: Some("staged_lagrangian_packed_bed_reactors"),
            reaction_domain: "heterogeneous_gas_solid_porous_pellet",
            compatible_material_classes: Some(SOLID_CLASSES),
            fidelity: "screening_approximation",
        },
        ReactorTypeName::Fluidized => ReactorModel {
            reactor_type,
            bed_or_interface: "gas_solid_fluidized_bed",
            cantera_model: Some("emulsion_reactor_plus_bubble_bypass"),
            reaction_domain: "heterogeneous_gas_solid_surface",
            compatible_material_classes: Some(SOLID_CLASSES),
            fidelity: "screening_approximation",
        },
        ReactorTypeName::MMBCR => ReactorModel {
            reactor_type,
            bed_or_interface: "gas_bubbles_in_molten_metal",
            cantera_model: Some("steady_cstrs_in_series_with_interfacial_surface"),
            reaction_domain: "gas_liquid_interface_represented_as_ideal_surface_proxy",
            compatible_material_classes: Some(MOLTEN_CLASSES),
            fidelity: "screening_approximation",
        },
        ReactorTypeName::NTEC => ReactorModel {
            reactor_type,
            bed_or_interface: "mechanically_agitated_liquid_solid_interface",
            cantera_model: None,
            reaction_domain: "coupled_mechanical_electrical_liquid_solid_pathway",
            compatible_material_classes: None,
            fidelity: "validated_multiphysics_artifact_required",
        },
        ReactorTypeName::Electrochemical => ReactorModel {
            reactor_type,
            bed_or_interface: "electrode_electrolyte_interface",
            cantera_model: None,
            reaction_domain: "electrode_electrolyte_charge_transfer_pathway",
            compatible_material_classes: None,
            fidelity: "validated_multiphysics_artifact_required",
        },
    }
}

/// Return the standard screening temperature grid `[K]` for the given pathway mode.
pub fn reactor_temperatures_for_mode(mode: Option<&str>) -> Result<&'static [f64], ModeError> {
    let resolved = resolve_pathway_mode(mode)?;
    Ok(match resolved.name {
        PathwayModeName::Ntec => NTEC_REACTOR_TEMPERATURES_K,
        PathwayModeName::Electrochemical => ELECTROCHEMICAL_REACTOR_TEMPERATURES_K,
        _ => THERMAL_REACTOR_TEMPERATURES_K,
    })
}

/// Return the slice of reactor topologies associated with the given pathway mode.
pub fn reactor_types_for_mode(
    mode: Option<&str>,
) -> Result<&'static [ReactorTypeName], ModeError> {
    Ok(resolve_pathway_mode(mode)?.reactor_types)
}

/// Validate that `reactor_types` are known and compatible with `mode`.
pub fn validate_mode_reactors(
    mode: Option<&str>,
    reactor_types: &[&str],
) -> Result<(), ModeError> {
    let selected = resolve_pathway_mode(mode)?;
    let mut unknown = Vec::new();
    let mut parsed = Vec::with_capacity(reactor_types.len());
    for &rt in reactor_types {
        match ReactorTypeName::parse(rt) {
            Some(r) => parsed.push(r),
            None => unknown.push(rt.to_owned()),
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        unknown.dedup();
        return Err(ModeError::UnknownReactorTypes(unknown));
    }

    let valid = if parsed.as_slice() == selected.reactor_types {
        true
    } else if selected.name == PathwayModeName::Thermocatalytic {
        use ReactorTypeName::*;
        matches!(
            parsed.as_slice(),
            [PFR, PBR, Fluidized] | [PBR, Fluidized] | [PFR, PBR]
        )
    } else {
        false
    };

    if !valid {
        return Err(ModeError::IncompatibleModeReactors {
            mode: selected.name.as_str(),
            expected: selected.reactor_types,
            received: parsed,
        });
    }
    Ok(())
}

/// Check whether `material_class` is compatible with `reactor_type`, returning an optional reason.
pub fn reactor_applicability(
    reactor_type: ReactorTypeName,
    material_class: Option<&str>,
) -> (bool, Option<String>) {
    let spec = reactor_model(reactor_type);
    let Some(allowed) = spec.compatible_material_classes else {
        return (true, None);
    };
    let Some(mc) = material_class.filter(|s| !s.is_empty()) else {
        return (
            false,
            Some("material_class_required_for_reactor_applicability".to_owned()),
        );
    };
    if !allowed.contains(&mc) {
        return (
            false,
            Some(format!("{mc}_is_not_compatible_with_{}", spec.bed_or_interface)),
        );
    }
    (true, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_resolution_and_validation() {
        let default = resolve_pathway_mode(None).unwrap();
        assert_eq!(default.name, PathwayModeName::Thermocatalytic);
        assert!(validate_mode_reactors(None, &["PFR", "PBR"]).is_ok());
        assert!(validate_mode_reactors(Some("mmbcr"), &["PFR"]).is_err());
        assert!(validate_mode_reactors(Some("ntec"), &["NTEC"]).is_ok());
    }

    #[test]
    fn applicability_matches_python() {
        assert_eq!(
            reactor_applicability(ReactorTypeName::MMBCR, Some("MoltenMetal")),
            (true, None)
        );
        assert_eq!(
            reactor_applicability(ReactorTypeName::PFR, Some("MoltenMetal")),
            (
                false,
                Some("MoltenMetal_is_not_compatible_with_fixed_packed_bed".to_owned())
            )
        );
        assert_eq!(
            reactor_applicability(ReactorTypeName::NTEC, None),
            (true, None)
        );
    }
}
