//! Campaign qualification gates for production runs.

use crate::data_models::campaigns::SixPointCriteriaStatus;

pub fn is_campaign_qualified(criteria: &SixPointCriteriaStatus) -> bool {
    criteria.complete_search
        && criteria.validated_champions
        && criteria.validated_reactor
        && criteria.validated_pemfc
        && criteria.defensible_novelty
}
