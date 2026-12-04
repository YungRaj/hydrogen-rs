//! Evidence manifest validation.

use crate::io::hashing::file_sha256;
use std::path::Path;

pub fn verify_manifest_entries(entries: &[(&Path, &str)]) -> Vec<String> {
    let mut errors = Vec::new();
    for &(path, expected_sha) in entries {
        match file_sha256(path) {
            Ok(actual) if actual == expected_sha => {}
            Ok(actual) => errors.push(format!("{}: sha mismatch ({actual} != {expected_sha})", path.display())),
            Err(err) => errors.push(format!("{}: {err}", path.display())),
        }
    }
    errors
}
