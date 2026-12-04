//! ORR DFT validation slate selection.

use crate::search::scope::{pemfc_cathode_scope, GenomeElement, ScopeStatus};

pub fn is_orr_slate_eligible(genome: &[GenomeElement]) -> bool {
    pemfc_cathode_scope(genome).status == ScopeStatus::Candidate
}
