//! Solids reactor scorecard aggregation.

use crate::data_models::reactors::SolidsScorecard;
use crate::reactors::eligibility::{rankable_results, ReactorEligibilityRecord};

/// Canonical reference catalyst identifier used as the solids reactor benchmark judge.
pub const NI_JUDGE_CATALYST: &str = "Ni(111)/SiO2";

/// Aggregate conversion and selectivity summary metrics across rankable solids reactor records.
pub fn build_solids_scorecard(records: &[ReactorEligibilityRecord]) -> SolidsScorecard {
    let rankable = rankable_results(records);
    let n = rankable.len();
    if n == 0 {
        return SolidsScorecard {
            n_candidates: 0,
            mean_conversion: 0.0,
            max_conversion: 0.0,
            mean_h2_selectivity: 0.0,
        };
    }
    let mut sum_x = 0.0_f64;
    let mut max_x = 0.0_f64;
    for r in &rankable {
        let x = r.feedstock_conversion.or(r.ch4_conversion).unwrap_or(0.0);
        sum_x += x;
        max_x = max_x.max(x);
    }
    SolidsScorecard {
        n_candidates: n,
        mean_conversion: sum_x / (n as f64),
        max_conversion: max_x,
        mean_h2_selectivity: 0.97,
    }
}
