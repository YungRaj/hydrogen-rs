//! Reference benchmark comparison against published DFT/experimental values.

use crate::data_models::reference_validation::{ComputedObservation, ReferenceComparison, ReferenceObservation};

/// Compare a [`ComputedObservation`] against a [`ReferenceObservation`] and return a [`ReferenceComparison`].
pub fn compare_observation(
    reference: &ReferenceObservation,
    computed: &ComputedObservation,
) -> ReferenceComparison {
    let err = (computed.value - reference.value).abs();
    ReferenceComparison {
        reference_id: reference.reference_id.clone(),
        absolute_error: err,
        tolerance: reference.tolerance,
        passed: computed.converged && !computed.mock && err <= reference.tolerance,
    }
}
