//! YAML mechanism serializer for Cantera gas + catalytic surface phases.

use std::fmt::Write as _;
use std::path::Path;

pub fn render_surface_mechanism_yaml(
    catalyst_name: &str,
    e_act_ev: f64,
    de_h_ev: f64,
    de_c_ev: f64,
) -> String {
    let ea_kj = e_act_ev * 96.4853321233;
    let mut out = String::new();
    let _ = writeln!(out, "# Auto-generated Cantera mechanism for {catalyst_name}");
    let _ = writeln!(out, "phases:");
    let _ = writeln!(out, "- name: gas");
    let _ = writeln!(out, "  thermo: ideal-gas");
    let _ = writeln!(out, "  elements: [C, H, Ar]");
    let _ = writeln!(out, "  species: [CH4, H2, C2H4, AR]");
    let _ = writeln!(out, "  kinetics: gas");
    let _ = writeln!(out, "- name: surface");
    let _ = writeln!(out, "  thermo: ideal-surface");
    let _ = writeln!(out, "  elements: [C, H]");
    let _ = writeln!(out, "  species: [PT(S), CH3(S), H(S), C(S)]");
    let _ = writeln!(out, "  kinetics: surface");
    let _ = writeln!(out, "  site-density: 2.72e-9");
    let _ = writeln!(out, "# E_act={ea_kj:.3} kJ/mol, dE_H={de_h_ev:.3} eV, dE_C={de_c_ev:.3} eV");
    out
}

pub fn write_surface_mechanism_yaml(
    path: &Path,
    catalyst_name: &str,
    e_act_ev: f64,
    de_h_ev: f64,
    de_c_ev: f64,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(
        path,
        render_surface_mechanism_yaml(catalyst_name, e_act_ev, de_h_ev, de_c_ev),
    )
}
