//! Evidence provenance record helpers.

use crate::io::hashing::canonical_json_sha256;
use serde::Serialize;

pub fn record_provenance_sha256<T: Serialize>(record: &T) -> serde_json::Result<String> {
    canonical_json_sha256(record)
}
