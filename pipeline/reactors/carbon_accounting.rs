//! Carbon, hydrogen, and energy accounting helpers for Cantera and analytical reactors.

use crate::reactors::equilibrium::equilibrium_ch4_conversion_tp;

/// Standard enthalpy of CH4 pyrolysis at 298.15 K (`[kJ/mol]`).
pub const CH4_PYROLYSIS_DH_298_KJ_MOL: f64 = 74.85;
/// Constant-pressure heat capacity change of CH4 pyrolysis (`[J/(mol K)]`).
pub const CH4_PYROLYSIS_DCP_J_MOL_K: f64 = 15.5;

/// Endothermic reaction enthalpy ΔH_rxn(T) `[kJ/mol CH4]` via Kirchhoff's law.
pub fn pyrolysis_reaction_enthalpy_kj_mol(t_k: f64) -> f64 {
    let dt = (t_k - 298.15).max(0.0);
    CH4_PYROLYSIS_DH_298_KJ_MOL + 1e-3 * CH4_PYROLYSIS_DCP_J_MOL_K * dt
}

/// Adiabatic temperature drop ΔT_ad `[K]` for CH4 pyrolysis at conversion `x_ch4`.
pub fn adiabatic_temperature_drop_k(t_inlet_k: f64, x_ch4: f64, cp_mix_j_mol_k: f64) -> f64 {
    if x_ch4 <= 0.0 || cp_mix_j_mol_k <= 0.0 {
        return 0.0;
    }
    let dh_j = pyrolysis_reaction_enthalpy_kj_mol(t_inlet_k) * 1000.0;
    (x_ch4 * dh_j / cp_mix_j_mol_k).max(0.0)
}

/// Boundary-anchored van 't Hoff equilibrium conversion outside `[773.15, 1400.0]` K.
pub fn local_tp_x_eq(t_k: f64, p_pa: f64, y_ch4_0: f64) -> f64 {
    if (773.15..=1400.0).contains(&t_k) {
        equilibrium_ch4_conversion_tp(t_k, p_pa, y_ch4_0).unwrap_or(0.5)
    } else if t_k < 773.15 {
        let x_ref = equilibrium_ch4_conversion_tp(773.15, p_pa, y_ch4_0).unwrap_or(0.385);
        let kp_ref = 4.0 * x_ref * x_ref / (1.0 - x_ref * x_ref).max(1e-12);
        let dh = CH4_PYROLYSIS_DH_298_KJ_MOL * 1000.0;
        let ln_kp = kp_ref.ln() - (dh / 8.314462618) * (1.0 / t_k.max(300.0) - 1.0 / 773.15);
        let kp = ln_kp.clamp(-40.0, 40.0).exp();
        (kp / (4.0 + kp)).sqrt().clamp(0.0, 1.0)
    } else {
        equilibrium_ch4_conversion_tp(1400.0, p_pa, y_ch4_0).unwrap_or(0.993)
    }
}
