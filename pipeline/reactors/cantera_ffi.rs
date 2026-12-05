//! Direct Rust <-> C++ FFI bridge to `libcantera` via `cxx` (zero Python/PyO3).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Steady-state outlet state and selectivity metrics returned by Cantera C++ reactors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanteraPfrResult {
    /// Fractional methane conversion in `[0, 1]`.
    pub ch4_conversion: f64,
    /// Fractional selectivity toward molecular hydrogen.
    pub h2_selectivity: f64,
    /// Fractional selectivity toward solid carbon.
    pub solid_c_selectivity: f64,
    /// Outlet methane mole fraction.
    pub exit_x_ch4: f64,
    /// Outlet hydrogen mole fraction.
    pub exit_x_h2: f64,
    /// Outlet ethylene mole fraction.
    pub exit_x_c2h4: f64,
}

/// Errors returned when invoking the Cantera C++ FFI backend.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CanteraFfiError {
    /// Returned when the crate was built without the `cantera-ffi` feature.
    #[error("hydrogen was compiled without `--features cantera-ffi` (libcantera C++ FFI)")]
    NotCompiledWithCanteraFfi,
    /// Error message propagated from the underlying `cxx` / `libcantera` call.
    #[error("Cantera C++ FFI error: {0}")]
    Cxx(String),
}

#[cfg(feature = "cantera-ffi")]
#[cxx::bridge(namespace = "hydrogen::cantera_bridge")]
mod ffi {
    struct CanteraPfrOutput {
        ch4_conversion: f64,
        h2_selectivity: f64,
        solid_c_selectivity: f64,
        exit_x_ch4: f64,
        exit_x_h2: f64,
        exit_x_c2h4: f64,
    }

    unsafe extern "C++" {
        include!("pipeline/reactors/cantera_bridge.hpp");

        fn run_pfr_isothermal(
            mech_path: &CxxString,
            temperature_k: f64,
            pressure_pa: f64,
            residence_time_s: f64,
            surface_area_vol_ratio: f64,
            n_stages: u32,
        ) -> Result<CanteraPfrOutput>;

        fn run_pbr_isothermal(
            mech_path: &CxxString,
            temperature_k: f64,
            pressure_pa: f64,
            residence_time_s: f64,
            catalyst_area_per_vol: f64,
            effectiveness_factor: f64,
            n_stages: u32,
        ) -> Result<CanteraPfrOutput>;

        fn run_fluidized_bed(
            mech_path: &CxxString,
            temperature_k: f64,
            pressure_pa: f64,
            residence_time_s: f64,
            surface_area_vol_ratio: f64,
            bubble_bypass_fraction: f64,
            n_stages: u32,
        ) -> Result<CanteraPfrOutput>;

        fn run_mmbcr(
            mech_path: &CxxString,
            temperature_k: f64,
            pressure_pa: f64,
            residence_time_s: f64,
            interfacial_area_per_vol: f64,
            n_cstrs: u32,
        ) -> Result<CanteraPfrOutput>;
    }
}

#[cfg(feature = "cantera-ffi")]
fn map_out(out: ffi::CanteraPfrOutput) -> CanteraPfrResult {
    CanteraPfrResult {
        ch4_conversion: out.ch4_conversion,
        h2_selectivity: out.h2_selectivity,
        solid_c_selectivity: out.solid_c_selectivity,
        exit_x_ch4: out.exit_x_ch4,
        exit_x_h2: out.exit_x_h2,
        exit_x_c2h4: out.exit_x_c2h4,
    }
}

/// Simulate an isothermal plug-flow reactor via the Cantera C++ FFI bridge.
pub fn run_pfr_isothermal(
    mech_path: &str,
    temperature_k: f64,
    pressure_pa: f64,
    residence_time_s: f64,
    surface_area_vol_ratio: f64,
    n_stages: u32,
) -> Result<CanteraPfrResult, CanteraFfiError> {
    #[cfg(feature = "cantera-ffi")]
    {
        cxx::let_cxx_string!(mech = mech_path);
        let out = ffi::run_pfr_isothermal(
            &mech,
            temperature_k,
            pressure_pa,
            residence_time_s,
            surface_area_vol_ratio,
            n_stages,
        )
        .map_err(|e| CanteraFfiError::Cxx(e.what().to_owned()))?;
        return Ok(map_out(out));
    }
    #[cfg(not(feature = "cantera-ffi"))]
    {
        let _ = (
            mech_path,
            temperature_k,
            pressure_pa,
            residence_time_s,
            surface_area_vol_ratio,
            n_stages,
        );
        Err(CanteraFfiError::NotCompiledWithCanteraFfi)
    }
}

/// Simulate an isothermal packed-bed reactor via the Cantera C++ FFI bridge.
pub fn run_pbr_isothermal(
    mech_path: &str,
    temperature_k: f64,
    pressure_pa: f64,
    residence_time_s: f64,
    catalyst_area_per_vol: f64,
    effectiveness_factor: f64,
    n_stages: u32,
) -> Result<CanteraPfrResult, CanteraFfiError> {
    #[cfg(feature = "cantera-ffi")]
    {
        cxx::let_cxx_string!(mech = mech_path);
        let out = ffi::run_pbr_isothermal(
            &mech,
            temperature_k,
            pressure_pa,
            residence_time_s,
            catalyst_area_per_vol,
            effectiveness_factor,
            n_stages,
        )
        .map_err(|e| CanteraFfiError::Cxx(e.what().to_owned()))?;
        return Ok(map_out(out));
    }
    #[cfg(not(feature = "cantera-ffi"))]
    {
        let _ = (
            mech_path,
            temperature_k,
            pressure_pa,
            residence_time_s,
            catalyst_area_per_vol,
            effectiveness_factor,
            n_stages,
        );
        Err(CanteraFfiError::NotCompiledWithCanteraFfi)
    }
}

/// Simulate a two-phase fluidized-bed reactor via the Cantera C++ FFI bridge.
pub fn run_fluidized_bed(
    mech_path: &str,
    temperature_k: f64,
    pressure_pa: f64,
    residence_time_s: f64,
    surface_area_vol_ratio: f64,
    bubble_bypass_fraction: f64,
    n_stages: u32,
) -> Result<CanteraPfrResult, CanteraFfiError> {
    #[cfg(feature = "cantera-ffi")]
    {
        cxx::let_cxx_string!(mech = mech_path);
        let out = ffi::run_fluidized_bed(
            &mech,
            temperature_k,
            pressure_pa,
            residence_time_s,
            surface_area_vol_ratio,
            bubble_bypass_fraction,
            n_stages,
        )
        .map_err(|e| CanteraFfiError::Cxx(e.what().to_owned()))?;
        return Ok(map_out(out));
    }
    #[cfg(not(feature = "cantera-ffi"))]
    {
        let _ = (
            mech_path,
            temperature_k,
            pressure_pa,
            residence_time_s,
            surface_area_vol_ratio,
            bubble_bypass_fraction,
            n_stages,
        );
        Err(CanteraFfiError::NotCompiledWithCanteraFfi)
    }
}

/// Simulate a molten-metal bubble column reactor via the Cantera C++ FFI bridge.
pub fn run_mmbcr(
    mech_path: &str,
    temperature_k: f64,
    pressure_pa: f64,
    residence_time_s: f64,
    interfacial_area_per_vol: f64,
    n_cstrs: u32,
) -> Result<CanteraPfrResult, CanteraFfiError> {
    #[cfg(feature = "cantera-ffi")]
    {
        cxx::let_cxx_string!(mech = mech_path);
        let out = ffi::run_mmbcr(
            &mech,
            temperature_k,
            pressure_pa,
            residence_time_s,
            interfacial_area_per_vol,
            n_cstrs,
        )
        .map_err(|e| CanteraFfiError::Cxx(e.what().to_owned()))?;
        return Ok(map_out(out));
    }
    #[cfg(not(feature = "cantera-ffi"))]
    {
        let _ = (
            mech_path,
            temperature_k,
            pressure_pa,
            residence_time_s,
            interfacial_area_per_vol,
            n_cstrs,
        );
        Err(CanteraFfiError::NotCompiledWithCanteraFfi)
    }
}
