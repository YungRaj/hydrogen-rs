//! Design-space provenance policy version and digest.

use crate::io::hashing::bytes_sha256;
use crate::search::indexed_space::{total_size, ADMISSIBILITY_POLICY_VERSION};

/// Compute the SHA-256 provenance digest from the admissibility policy version and total space size.
pub fn design_space_provenance_id() -> String {
    let payload = format!("{ADMISSIBILITY_POLICY_VERSION}:{}", total_size());
    bytes_sha256(payload.as_bytes())
}
