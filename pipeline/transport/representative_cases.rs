//! Representative physical-case design points for surrogate training & holdout.

use crate::data_models::multifidelity::RepresentativeCase;
use std::collections::BTreeMap;

/// Construct the default temperature-stratified representative cases for a pathway and reactor.
pub fn default_representative_cases(pathway_mode: &str, reactor_type: &str) -> Vec<RepresentativeCase> {
    let temps = [873.15, 973.15, 1073.15, 1173.15, 1273.15];
    temps
        .iter()
        .enumerate()
        .map(|(i, &t_k)| {
            let mut features = BTreeMap::new();
            features.insert("operating.temperature_K".to_owned(), t_k);
            features.insert("operating.pressure_Pa".to_owned(), 101_325.0);
            features.insert("geometry.column_diameter_m".to_owned(), 0.25);
            RepresentativeCase {
                case_id: format!("{reactor_type}-rep-{i}"),
                pathway_mode: pathway_mode.to_owned(),
                reactor_type: reactor_type.to_owned(),
                features,
                design_role: if i == 0 || i == temps.len() - 1 {
                    "regime_anchor".to_owned()
                } else {
                    "stratified_coverage".to_owned()
                },
            }
        })
        .collect()
}
