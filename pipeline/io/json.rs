//! Small atomic JSON persistence primitive.

use serde::Serialize;
use std::io::Write as _;
use std::path::Path;

/// Pretty-print `payload` to a temporary file, sync to disk, and atomically rename to `path`.
pub fn write_atomic_json<T: Serialize>(path: impl AsRef<Path>, payload: &T) -> std::io::Result<()> {
    let dest = path.as_ref();
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension("json.tmp");
    {
        let mut file = std::fs::File::create(&tmp)?;
        let json = serde_json::to_string_pretty(payload)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        file.write_all(json.as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, dest)?;
    Ok(())
}
