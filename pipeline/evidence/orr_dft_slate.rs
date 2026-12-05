//! ORR DFT validation slate selection.

use crate::search::scope::{pemfc_cathode_scope, GenomeElement, ScopeStatus};

/// Return `true` when `genome` satisfies PEMFC cathode scope eligibility for the ORR DFT slate.
pub fn is_orr_slate_eligible(genome: &[GenomeElement]) -> bool {
    pemfc_cathode_scope(genome).status == ScopeStatus::Candidate
}
