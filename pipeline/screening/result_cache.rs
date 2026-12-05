//! Content-addressed screening result cache.

use std::collections::HashMap;

/// In-memory content-addressed cache mapping string keys to screening results.
#[derive(Debug, Default)]
pub struct ResultCache<V> {
    entries: HashMap<String, V>,
}

impl<V> ResultCache<V> {
    /// Look up a cached result by `key`.
    pub fn get(&self, key: &str) -> Option<&V> {
        self.entries.get(key)
    }

    /// Insert or overwrite a cached result under `key`.
    pub fn insert(&mut self, key: String, val: V) {
        self.entries.insert(key, val);
    }

    /// Return the number of cached entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if the cache contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
