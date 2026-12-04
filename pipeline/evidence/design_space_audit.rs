//! Design space coverage audit across all 14 material classes.

use crate::search::design_space::ALL_MATERIAL_CLASSES;
use crate::search::indexed_space::{class_size, total_size};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesignSpaceAudit {
    pub total_size: u64,
    pub class_sizes: BTreeMap<String, u64>,
}

pub fn audit_design_space() -> DesignSpaceAudit {
    let mut class_sizes = BTreeMap::new();
    for &cls in ALL_MATERIAL_CLASSES {
        class_sizes.insert(cls.to_owned(), class_size(cls).unwrap_or(0));
    }
    DesignSpaceAudit {
        total_size: total_size(),
        class_sizes,
    }
}
