//! Append-only content-addressed campaign ledger.

use crate::data_models::evidence::{LedgerDocument, LedgerEvent};
use crate::io::hashing::canonical_json_sha256;
use serde_json::Value;
use std::collections::BTreeMap;

/// Hash `payload` with SHA-256 and append a new `LedgerEvent` to `doc`.
pub fn append_ledger_event(
    doc: &mut LedgerDocument,
    event_type: &str,
    timestamp: &str,
    payload: BTreeMap<String, Value>,
) -> serde_json::Result<()> {
    let sha256 = canonical_json_sha256(&payload)?;
    doc.events.push(LedgerEvent {
        event_type: event_type.to_owned(),
        timestamp: timestamp.to_owned(),
        payload,
        sha256,
    });
    Ok(())
}
