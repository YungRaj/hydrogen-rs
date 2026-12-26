//! Unified reactor model dispatch across PFR, PBR, Fluidized, MMBCR, NTEC, Electrochemical.

use crate::data_models::core::ReactorTypeName;
use crate::reactors::carbon_accounting::local_tp_x_eq;
use crate::reactors::electrochemical_models::{run_electrochemical_reactor, run_ntec_reactor};
use crate::reactors::pbr::{ergun_pressure_drop, pellet_effectiveness};
use serde::{Deserialize, Serialize};

/// Screening-level reactor simulation result returned by [`dispatch_screening_reactor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorDispatchResult {
    /// Reactor topology evaluated.
    pub reactor_type: ReactorTypeName,
    /// Operating temperature `[K]`.
    pub temperature_k: f64,
    /// Operating pressure `[Pa]`.
    pub pressure_pa: f64,
    /// Fractional methane conversion in `[0, 1]`.
    pub ch4_conversion: f64,
    /// Fractional selectivity toward molecular hydrogen.
    pub h2_selectivity: f64,
    /// Fractional selectivity toward solid carbon.
    pub solid_c_selectivity: f64,
    /// Specific electrical/process energy consumption `[kWh/kg H2]`, when applicable.
    pub specific_energy_kwh_kg_h2: Option<f64>,
    /// Packed-bed Ergun pressure drop `[bar]` (populated for [`ReactorTypeName::PBR`]).
    pub ergun_delta_p_bar: Option<f64>,
    /// Pellet effectiveness factor (populated for [`ReactorTypeName::PBR`]).
    pub effectiveness_factor: Option<f64>,
}

/// Dispatch a screening-level reactor evaluation for `reactor_type` at the given barrier and T/P
/// using default neutral-binding adsorption parameters (`ΔE_H = -0.25 eV`, `ΔE_C = +0.50 eV`).
pub fn dispatch_screening_reactor(
    reactor_type: ReactorTypeName,
    e_act_ev: f64,
    temperature_k: f64,
    pressure_pa: f64,
) -> ReactorDispatchResult {
    dispatch_screening_reactor_with_thermo(
        reactor_type,
        e_act_ev,
        -0.25,
        0.50,
        temperature_k,
        pressure_pa,
    )
}

/// Dispatch a screening-level reactor evaluation using candidate-specific surface thermochemistry
/// (`e_act_ev`, `de_h_ev`, `de_c_ev`) in both the Cantera C++ FFI mechanism and analytical fallback.
pub fn dispatch_screening_reactor_with_thermo(
    reactor_type: ReactorTypeName,
    e_act_ev: f64,
    de_h_ev: f64,
    de_c_ev: f64,
    temperature_k: f64,
    pressure_pa: f64,
) -> ReactorDispatchResult {
    match reactor_type {
        ReactorTypeName::NTEC => {
            if let Ok(r) = run_ntec_reactor(e_act_ev, temperature_k, pressure_pa) {
                return ReactorDispatchResult {
                    reactor_type,
                    temperature_k,
                    pressure_pa,
                    ch4_conversion: r.ch4_conversion,
                    h2_selectivity: r.h2_selectivity,
                    solid_c_selectivity: r.solid_c_selectivity,
                    specific_energy_kwh_kg_h2: Some(r.specific_energy_kwh_kg_h2),
                    ergun_delta_p_bar: None,
                    effectiveness_factor: None,
                };
            }
        }
        ReactorTypeName::Electrochemical => {
            let r = run_electrochemical_reactor(e_act_ev, temperature_k, pressure_pa, None);
            return ReactorDispatchResult {
                reactor_type,
                temperature_k,
                pressure_pa,
                ch4_conversion: r.ch4_conversion,
                h2_selectivity: r.h2_selectivity,
                solid_c_selectivity: 1.0,
                specific_energy_kwh_kg_h2: Some(r.specific_energy_kwh_kg_h2),
                ergun_delta_p_bar: None,
                effectiveness_factor: None,
            };
        }
        _ => {}
    }

    let t_op = temperature_k.max(300.0);
    let dh = if de_h_ev.is_finite() { de_h_ev } else { -0.25 };
    let dc = if de_c_ev.is_finite() { de_c_ev } else { 0.50 };
    // Desorption-aware Sabatier effective barrier at T so severe H*/C* overbinding suppresses
    // analytical fallback turnover just as thermodynamic reversibility does in Cantera.
    let dg_h = dh + 0.030 + 0.00068 * t_op;
    let dg_c = dc - 0.085 - 0.00005 * t_op;
    let ea_eff = e_act_ev
        .max((-2.0 * dg_h).max(0.0))
        .max((-dg_c).max(0.0));

    let x_eq = local_tp_x_eq(temperature_k, pressure_pa, 0.95);
    let k_rel = crate::utils::arrhenius_rate(1e4, ea_eff, t_op);
    let (dp, eta) = if reactor_type == ReactorTypeName::PBR {
        let erg = ergun_pressure_drop(1.0, 0.003, 0.40, 0.5, 0.2, 4e-5);
        let eff = pellet_effectiveness(k_rel, 0.0015, 1e-5, 0.05);
        (Some(erg.delta_p_bar), Some(eff.effectiveness_factor))
    } else {
        (None, None)
    };
    let k_eff = match reactor_type {
        ReactorTypeName::PBR => k_rel * eta.unwrap_or(1.0),
        ReactorTypeName::Fluidized => k_rel * (1.0 - 0.18),
        _ => k_rel,
    };
    #[allow(unused_mut)]
    let mut conv = (x_eq * (1.0 - (-k_eff).exp())).clamp(0.0, x_eq);
    #[allow(unused_mut)]
    let mut h2_sel = 0.97;
    #[allow(unused_mut)]
    let mut c_sel = 0.97;

    #[cfg(feature = "cantera-ffi")]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static MECH_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = MECH_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let mech_dir = std::env::temp_dir().join("hydrogen_rs_cantera_dispatch");
        let mech_path = mech_dir.join(format!("mech_{pid}_{seq}.yaml"));
        if crate::reactors::mechanism_yaml::write_surface_mechanism_yaml(
            &mech_path,
            "catalyst",
            e_act_ev,
            dh,
            dc,
        )
        .is_ok()
        {
            let mpath = mech_path.display().to_string();
            let res = match reactor_type {
                ReactorTypeName::PFR => crate::reactors::cantera_ffi::run_pfr_isothermal(
                    &mpath,
                    temperature_k,
                    pressure_pa,
                    1.0,
                    1.0e6,
                    4,
                ),
                ReactorTypeName::PBR => crate::reactors::cantera_ffi::run_pbr_isothermal(
                    &mpath,
                    temperature_k,
                    pressure_pa,
                    1.0,
                    1.5e6,
                    eta.unwrap_or(0.85),
                    4,
                ),
                ReactorTypeName::Fluidized => crate::reactors::cantera_ffi::run_fluidized_bed(
                    &mpath,
                    temperature_k,
                    pressure_pa,
                    1.0,
                    1.2e6,
                    0.18,
                    4,
                ),
                ReactorTypeName::MMBCR => crate::reactors::cantera_ffi::run_mmbcr(
                    &mpath,
                    temperature_k,
                    pressure_pa,
                    1.0,
                    8.0e5,
                    4,
                ),
                _ => Err(crate::reactors::cantera_ffi::CanteraFfiError::NotCompiledWithCanteraFfi),
            };
            let _ = std::fs::remove_file(&mech_path);
            if let Ok(ct) = res {
                if ct.ch4_conversion.is_finite() && ct.ch4_conversion >= 0.0 {
                    conv = ct.ch4_conversion.clamp(0.0, x_eq);
                }
                if ct.h2_selectivity.is_finite() && ct.h2_selectivity >= 0.0 {
                    h2_sel = ct.h2_selectivity.clamp(0.0, 1.0);
                }
                if ct.solid_c_selectivity.is_finite() && ct.solid_c_selectivity >= 0.0 {
                    c_sel = ct.solid_c_selectivity.clamp(0.0, 1.0);
                }
            }
        }
    }
    ReactorDispatchResult {
        reactor_type,
        temperature_k,
        pressure_pa,
        ch4_conversion: conv,
        h2_selectivity: h2_sel,
        solid_c_selectivity: c_sel,
        specific_energy_kwh_kg_h2: None,
        ergun_delta_p_bar: dp,
        effectiveness_factor: eta,
    }
}
