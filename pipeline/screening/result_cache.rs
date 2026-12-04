//! Content-addressed screening result cache.

use std::collections::HashMap;

#[derive(Debug, Default)]
pub struct ResultCache<V> {
    entries: HashMap<String, V>,
}

impl<V> ResultCache<V> {
    pub fn get(&self, key: &str) -> Option<&V> {
        self.entries.get(key)
    }

    pub fn insert(&mut self, key: String, val: V) {
        self.entries.insert(key, val);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
