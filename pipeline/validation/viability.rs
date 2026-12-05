//! Thermodynamic and kinetic viability gates for validated catalysts.

use serde::{Deserialize, Serialize};

/// Summary of whether a catalyst candidate passes thermodynamic and kinetic viability gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViabilityReport {
    /// Whether all viability gates passed.
    pub viable: bool,
    /// Human-readable descriptions of any failed viability gates.
    pub reasons: Vec<String>,
}

/// Evaluate whether a candidate passes pyrolysis thermodynamic & kinetic viability gates.
pub fn evaluate_pyrolysis_viability(
    e_act_ev: f64,
    coking_index_ev: f64,
    conversion: f64,
    h2_selectivity: f64,
) -> ViabilityReport {
    let mut reasons = Vec::new();
    if !e_act_ev.is_finite() || e_act_ev > 1.8 {
        reasons.push(format!("activation barrier {e_act_ev:.3} eV exceeds 1.80 eV"));
    }
    if !coking_index_ev.is_finite() || coking_index_ev < -1.5 {
        reasons.push(format!("coking index {coking_index_ev:.3} eV indicates severe coking"));
    }
    if !conversion.is_finite() || conversion < 0.05 {
        reasons.push(format!("conversion {conversion:.3} below 5% viability floor"));
    }
    if !h2_selectivity.is_finite() || h2_selectivity < 0.70 {
        reasons.push(format!("H2 selectivity {h2_selectivity:.3} below 70% floor"));
    }
    ViabilityReport {
        viable: reasons.is_empty(),
        reasons,
    }
}
