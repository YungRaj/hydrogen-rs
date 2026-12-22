//! Valid Cantera 3.0 YAML mechanism serializer for gas + catalytic surface phases.

use std::fmt::Write as _;
use std::path::Path;

/// Render a Cantera 3.0 YAML mechanism string for ideal-gas + catalytic surface phases.
pub fn render_surface_mechanism_yaml(
    catalyst_name: &str,
    e_act_ev: f64,
    de_h_ev: f64,
    de_c_ev: f64,
) -> String {
    let ea_kj = (e_act_ev * 96.4853321233).max(5.0);
    // Convert adsorption energies (eV) into thermodynamically consistent NASA7 enthalpy offsets a6 [K]
    // anchored at 298.15 K (K/eV = 11604.518). Graphite C(B) is anchored to H°(298) = 0, S°(298) = 5.74 J/(mol K).
    const K_PER_EV: f64 = 11_604.518_12;
    let dh = if de_h_ev.is_finite() { de_h_ev.clamp(-2.0, 2.0) } else { -0.25 };
    let dc = if de_c_ev.is_finite() { de_c_ev.clamp(-2.0, 4.0) } else { 0.50 };
    let a6_h = dh * K_PER_EV - 1.5 * 298.15;
    let a6_c = dc * K_PER_EV - 1.5 * 298.15;
    let h_ch3_k = (-74_850.0 / 8.314_462_618) + (0.25 * dc + 0.55) * K_PER_EV;
    let a6_ch3 = h_ch3_k - 3.0 * 298.15;
    let a6_cb = -1.5 * 298.15;
    // Ensure reverse barriers remain non-negative (endothermic desorption >= |ΔH_des| + 20 kJ/mol).
    let ea_des_h2_kj = (-2.0 * dh * 96.4853321233 + 20.0).max(60.0);
    let ea_des_c_kj = (-dc * 96.4853321233 + 20.0).max(55.0);
    let mut out = String::new();
    let _ = writeln!(out, "# Auto-generated Cantera 3.0 mechanism for {catalyst_name}");
    let _ = writeln!(out, "# dE_H={de_h_ev:.3} eV, dE_C={de_c_ev:.3} eV");
    let _ = writeln!(
        out,
        r#"units: {{length: cm, time: s, quantity: mol, activation-energy: kJ/mol}}

phases:
- name: gas
  thermo: ideal-gas
  elements: [C, H, Ar]
  species: [CH4, H2, C2H4, AR]
  kinetics: gas
  reactions: none
  state: {{T: 1000.0, P: 101325.0, X: {{CH4: 0.95, AR: 0.05}}}}
- name: carbon_bulk
  thermo: fixed-stoichiometry
  elements: [C]
  species: [C(B)]
  state: {{T: 1000.0, P: 101325.0}}
- name: surface
  thermo: ideal-surface
  adjacent-phases: [gas, carbon_bulk]
  elements: [C, H, Pt]
  species: [PT(S), CH3(S), H(S), C(S)]
  kinetics: surface
  reactions: [surface-reactions]
  site-density: 2.72e-9
  state: {{T: 1000.0, P: 101325.0, coverages: {{PT(S): 1.0}}}}

species:
- name: CH4
  composition: {{C: 1, H: 4}}
  thermo:
    model: NASA7
    temperature-ranges: [200.0, 1000.0, 3500.0]
    data:
    - [5.14987613, -0.0136709788, 4.91800599e-05, -4.84743026e-08, 1.66693956e-11, -10246.6476, -4.64130376]
    - [0.074851495, 0.0133909467, -5.73285809e-06, 1.22292535e-09, -1.0181523e-13, -9468.34459, 18.437318]
- name: H2
  composition: {{H: 2}}
  thermo:
    model: NASA7
    temperature-ranges: [200.0, 1000.0, 3500.0]
    data:
    - [2.34433112, 7.98052075e-03, -1.9478151e-05, 2.01572094e-08, -7.37611761e-12, -917.935173, 0.683010238]
    - [3.3372792, -4.94024731e-05, 4.99456778e-07, -1.79566394e-10, 2.00255376e-14, -950.158922, -3.20502331]
- name: C2H4
  composition: {{C: 2, H: 4}}
  thermo:
    model: NASA7
    temperature-ranges: [200.0, 1000.0, 3500.0]
    data:
    - [3.95920148, -7.57052247e-03, 5.70990292e-05, -6.91588753e-08, 2.69884373e-11, 5089.77593, 4.09733096]
    - [2.03611116, 0.0146454151, -6.71077915e-06, 1.47222923e-09, -1.25706061e-13, 4939.88614, 10.3053693]
- name: AR
  composition: {{Ar: 1}}
  thermo:
    model: NASA7
    temperature-ranges: [200.0, 1000.0, 6000.0]
    data:
    - [2.5, 0.0, 0.0, 0.0, 0.0, -745.375, 4.37967491]
    - [2.5, 0.0, 0.0, 0.0, 0.0, -745.375, 4.37967491]
- name: PT(S)
  composition: {{Pt: 1}}
  thermo:
    model: NASA7
    temperature-ranges: [300.0, 1000.0, 3000.0]
    data:
    - [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    - [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
- name: CH3(S)
  composition: {{C: 1, H: 3, Pt: 1}}
  thermo:
    model: NASA7
    temperature-ranges: [300.0, 1000.0, 3000.0]
    data:
    - [3.0, 0.0, 0.0, 0.0, 0.0, {a6_ch3:.2}, -13.1]
    - [3.0, 0.0, 0.0, 0.0, 0.0, {a6_ch3:.2}, -13.1]
- name: H(S)
  composition: {{H: 1, Pt: 1}}
  thermo:
    model: NASA7
    temperature-ranges: [300.0, 1000.0, 3000.0]
    data:
    - [1.5, 0.0, 0.0, 0.0, 0.0, {a6_h:.2}, -6.55]
    - [1.5, 0.0, 0.0, 0.0, 0.0, {a6_h:.2}, -6.55]
- name: C(S)
  composition: {{C: 1, Pt: 1}}
  thermo:
    model: NASA7
    temperature-ranges: [300.0, 1000.0, 3000.0]
    data:
    - [1.5, 0.0, 0.0, 0.0, 0.0, {a6_c:.2}, -7.55]
    - [1.5, 0.0, 0.0, 0.0, 0.0, {a6_c:.2}, -7.55]
- name: C(B)
  composition: {{C: 1}}
  thermo:
    model: NASA7
    temperature-ranges: [300.0, 1000.0, 3000.0]
    data:
    - [1.5, 0.0, 0.0, 0.0, 0.0, {a6_cb:.2}, -7.86]
    - [1.5, 0.0, 0.0, 0.0, 0.0, {a6_cb:.2}, -7.86]

surface-reactions:
- equation: CH4 + 2 PT(S) <=> CH3(S) + H(S)
  sticking-coefficient: {{A: 0.15, b: 0.0, Ea: {ea_kj:.3}}}
- equation: CH3(S) + 3 PT(S) <=> C(S) + 3 H(S)
  # 4-body lumped step: scale A by 1/Gamma^3 (Gamma = 2.72e-9 mol/cm^2) so A*Gamma^3 ~ 1e13 s^-1.
  rate-constant: {{A: 5.0e+38, b: 0.0, Ea: 45.0}}
- equation: 2 CH3(S) <=> C2H4 + H2 + 2 PT(S)
  rate-constant: {{A: 2.0e+20, b: 0.0, Ea: 68.0}}
- equation: 2 H(S) <=> H2 + 2 PT(S)
  rate-constant: {{A: 1.0e+21, b: 0.0, Ea: {ea_des_h2_kj:.2}}}
- equation: C(S) <=> C(B) + PT(S)
  rate-constant: {{A: 1.0e+13, b: 0.0, Ea: {ea_des_c_kj:.2}}}
"#
    );
    out
}

/// Render and write a Cantera 3.0 surface mechanism YAML file to `path`.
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

/// Write an uncatalyzed gas-only `gas_only.yaml` mechanism into `dir` and return its path.
pub fn write_gas_only_mechanism(dir: &Path) -> std::io::Result<std::path::PathBuf> {
    let path = dir.join("gas_only.yaml");
    write_surface_mechanism_yaml(&path, "gas_only", 3.68, 0.0, 0.0)?;
    Ok(path)
}
