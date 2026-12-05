//! Fail-closed contracts for mode-owned external multiphysics calculations.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Version of the external multiphysics result contract schema.
pub const SCHEMA_VERSION: u32 = 1;

/// Return the required external solver stack for a pathway `mode`, or `None` if unknown.
pub fn mode_solvers(mode: &str) -> Option<&'static [&'static str]> {
    match mode {
        "thermocatalytic" => Some(&["cantera", "openfoam"]),
        "thermocatalytic_pfr" | "thermocatalytic_pbr" => Some(&["cantera"]),
        "thermocatalytic_fluidized" | "mmbcr" => Some(&["cantera", "openfoam"]),
        "ntec" | "electrochemical" => Some(&["cantera", "moose"]),
        _ => None,
    }
}

/// Return the required scalar output keys for `reactor_type`, or `None` if unknown.
pub fn required_outputs(reactor_type: &str) -> Option<&'static [&'static str]> {
    match reactor_type {
        "Fluidized" => Some(&["gas_velocity_m_s", "u_mf_m_s", "bubble_fraction"]),
        "MMBCR" => Some(&["gas_velocity_m_s", "gas_holdup_fraction", "bubble_diameter_mm"]),
        "NTEC" => Some(&[
            "CH4_conversion",
            "H2_selectivity",
            "solid_C_selectivity",
            "specific_energy_kWh_kg_H2",
        ]),
        "Electrochemical" => Some(&[
            "CH4_conversion",
            "H2_selectivity",
            "faradaic_efficiency_H2",
            "current_density_A_cm2",
            "cell_voltage_V",
            "electrical_power_density_W_cm2",
        ]),
        _ => None,
    }
}

/// Return the required conservation balance names for `reactor_type`, or `None` if unknown.
pub fn required_balances(reactor_type: &str) -> Option<&'static [&'static str]> {
    match reactor_type {
        "Fluidized" | "MMBCR" => Some(&["mass", "carbon", "hydrogen", "energy"]),
        "NTEC" => Some(&["mass", "carbon", "hydrogen", "energy", "charge"]),
        "Electrochemical" => Some(&["mass", "carbon", "hydrogen", "charge"]),
        _ => None,
    }
}

/// Single mesh-refinement sample recording cell count and target observable value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshPoint {
    /// Number of computational mesh cells in this refinement level.
    pub cells: usize,
    /// Target physical observable evaluated on this mesh.
    pub observable: f64,
}

/// Inlet and outlet totals used to evaluate a domain conservation residual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConservationBudget {
    /// Total conserved quantity entering the domain.
    pub inlet: f64,
    /// Total conserved quantity leaving the domain.
    pub outlet: f64,
}

/// Input payload describing mesh-independence series and conservation budgets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvergenceInput {
    /// Ordered sequence of mesh refinement points from coarsest to finest.
    pub mesh_series: Vec<MeshPoint>,
    /// Maximum allowed relative change between the two finest meshes.
    pub mesh_tolerance_relative: f64,
    /// Conservation budgets keyed by balance name (e.g., `"mass"`, `"carbon"`).
    pub conservation_budgets: BTreeMap<String, ConservationBudget>,
}

/// Verification outcome for mesh independence and conservation balance residuals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericsVerification {
    /// Whether the mesh refinement study passed the relative change tolerance.
    pub mesh_independent: bool,
    /// Relative change in the observable between the two finest meshes.
    pub mesh_relative_change: f64,
    /// Relative conservation residuals keyed by balance name.
    pub conservation_relative_residuals: BTreeMap<String, f64>,
    /// Whether all required conservation balances are present and within `1e-5`.
    pub conservation_satisfied: bool,
}

/// Verify mesh independence (at least 3 strictly finer meshes) and conservation residuals.
pub fn verify_numerics(
    convergence: &ConvergenceInput,
    reactor_type: Option<&str>,
) -> NumericsVerification {
    let series = &convergence.mesh_series;
    let tol = convergence.mesh_tolerance_relative;
    let mut mesh_ok = false;
    let mut mesh_change = f64::INFINITY;

    if series.len() >= 3
        && series[0].cells > 0
        && series.windows(2).all(|w| w[1].cells > w[0].cells)
        && series.iter().all(|p| p.observable.is_finite())
        && tol.is_finite()
        && tol >= 0.0
    {
        let last = series[series.len() - 1].observable;
        let prev = series[series.len() - 2].observable;
        mesh_change = (last - prev).abs() / last.abs().max(1e-12);
        mesh_ok = mesh_change <= tol;
    }

    let mut residuals = BTreeMap::new();
    for (name, budget) in &convergence.conservation_budgets {
        if budget.inlet.is_finite() && budget.outlet.is_finite() {
            let rel = (budget.outlet - budget.inlet).abs() / budget.inlet.abs().max(1e-12);
            residuals.insert(name.clone(), rel);
        }
    }

    let req = reactor_type.and_then(required_balances).unwrap_or(&[]);
    let conservation_ok = !residuals.is_empty()
        && residuals.len() == convergence.conservation_budgets.len()
        && req.iter().all(|&b| residuals.contains_key(b))
        && residuals.values().all(|&v| v <= 1e-5);

    NumericsVerification {
        mesh_independent: mesh_ok,
        mesh_relative_change: mesh_change,
        conservation_relative_residuals: residuals,
        conservation_satisfied: conservation_ok,
    }
}

/// Validate reactor-specific physical bounds and identities on scalar `outputs`, returning failed check names.
pub fn verify_physical_outputs(
    reactor_type: &str,
    outputs: &BTreeMap<String, f64>,
    column_diameter_m: Option<f64>,
) -> Vec<&'static str> {
    let mut failed = Vec::new();
    match reactor_type {
        "Fluidized" => {
            let v = outputs.get("gas_velocity_m_s").copied();
            let u_mf = outputs.get("u_mf_m_s").copied();
            let bf = outputs.get("bubble_fraction").copied();
            match (v, u_mf) {
                (Some(v), Some(u)) if v > u && u > 0.0 => {}
                _ => failed.push("fluidization_velocity"),
            }
            if !bf.is_some_and(|b| b > 0.0 && b < 1.0) {
                failed.push("bubble_fraction");
            }
        }
        "MMBCR" => {
            if !outputs.get("gas_velocity_m_s").is_some_and(|&v| v > 0.0) {
                failed.push("gas_velocity");
            }
            if !outputs
                .get("gas_holdup_fraction")
                .is_some_and(|&h| h > 0.0 && h < 1.0)
            {
                failed.push("gas_holdup_fraction");
            }
            let db = outputs.get("bubble_diameter_mm").copied();
            if !db.is_some_and(|d| d > 0.0) {
                failed.push("bubble_diameter");
            }
            if let (Some(d_mm), Some(col_m)) = (db, column_diameter_m) {
                if d_mm / 1000.0 >= col_m {
                    failed.push("bubble_smaller_than_column");
                }
            }
        }
        "NTEC" => {
            if !outputs
                .get("specific_energy_kWh_kg_H2")
                .is_some_and(|&e| e > 0.0)
            {
                failed.push("specific_energy");
            }
        }
        "Electrochemical" => {
            let j = outputs.get("current_density_A_cm2").copied();
            let v = outputs.get("cell_voltage_V").copied();
            let p = outputs.get("electrical_power_density_W_cm2").copied();
            match (j, v, p) {
                (Some(j), Some(v), Some(p)) => {
                    if j < 0.0 || v <= 0.0 {
                        failed.push("electrochemical_current_voltage");
                    }
                    let expected = j * v;
                    if p < 0.0 {
                        failed.push("electrical_power_nonnegative");
                    }
                    if (p - expected).abs() > 1e-6 * expected.abs().max(1.0) {
                        failed.push("electrical_power_identity");
                    }
                }
                _ => failed.push("physical_output_types"),
            }
        }
        _ => {}
    }
    failed
}

/// Errors arising from invalid or unsafe result contract inputs.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ContractError {
    /// Candidate identifier contains path separators or traversal components.
    #[error("candidate_id is not a safe path component")]
    UnsafeCandidateId,
}

/// Build the canonical JSON artifact path under `root` after validating `candidate_id` as a safe filename component.
pub fn artifact_path(
    root: impl AsRef<Path>,
    candidate_id: &str,
    pathway_mode: &str,
    reactor_type: &str,
    temperature_k: f64,
) -> Result<PathBuf, ContractError> {
    let p = Path::new(candidate_id);
    if candidate_id.is_empty() || p.file_name().and_then(|n| n.to_str()) != Some(candidate_id) {
        return Err(ContractError::UnsafeCandidateId);
    }
    Ok(root
        .as_ref()
        .join(candidate_id)
        .join(pathway_mode)
        .join(format!("{reactor_type}_{}K.json", temperature_k as i64)))
}
