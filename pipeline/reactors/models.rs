//! Unified reactor model dispatch across PFR, PBR, Fluidized, MMBCR, NTEC, Electrochemical.

use crate::data_models::core::ReactorTypeName;
use crate::reactors::carbon_accounting::local_tp_x_eq;
use crate::reactors::electrochemical_models::{run_electrochemical_reactor, run_ntec_reactor};
use crate::reactors::pbr::{ergun_pressure_drop, pellet_effectiveness};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactorDispatchResult {
    pub reactor_type: ReactorTypeName,
    pub temperature_k: f64,
    pub pressure_pa: f64,
    pub ch4_conversion: f64,
    pub h2_selectivity: f64,
    pub solid_c_selectivity: f64,
    pub specific_energy_kwh_kg_h2: Option<f64>,
    pub ergun_delta_p_bar: Option<f64>,
    pub effectiveness_factor: Option<f64>,
}

pub fn dispatch_screening_reactor(
    reactor_type: ReactorTypeName,
    e_act_ev: f64,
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

    let x_eq = local_tp_x_eq(temperature_k, pressure_pa, 0.95);
    let k_rel = (-e_act_ev / (8.617333262e-5 * temperature_k.max(300.0))).exp() * 1e4;
    let conv = (x_eq * (1.0 - (-k_rel).exp())).clamp(0.0, x_eq);
    let (dp, eta) = if reactor_type == ReactorTypeName::PBR {
        let erg = ergun_pressure_drop(1.0, 0.003, 0.40, 0.5, 0.2, 4e-5);
        let eff = pellet_effectiveness(k_rel, 0.0015, 1e-5, 0.05);
        (Some(erg.delta_p_bar), Some(eff.effectiveness_factor))
    } else {
        (None, None)
    };
    ReactorDispatchResult {
        reactor_type,
        temperature_k,
        pressure_pa,
        ch4_conversion: conv,
        h2_selectivity: 0.97,
        solid_c_selectivity: 0.97,
        specific_energy_kwh_kg_h2: None,
        ergun_delta_p_bar: dp,
        effectiveness_factor: eta,
    }
}
