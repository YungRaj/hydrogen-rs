//! Active-space Hamiltonian builder metadata for VQE transition-state correction.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateHamiltonianSpec {
    pub catalyst_name: String,
    pub n_qubits: usize,
    pub n_electrons: usize,
    pub basis: String,
    pub reaction_type: String,
}

pub fn build_candidate_hamiltonian_spec(
    catalyst_name: &str,
    n_qubits: usize,
    reaction_type: &str,
) -> CandidateHamiltonianSpec {
    CandidateHamiltonianSpec {
        catalyst_name: catalyst_name.to_owned(),
        n_qubits: n_qubits.max(4),
        n_electrons: n_qubits.max(4),
        basis: "def2-svp".to_owned(),
        reaction_type: reaction_type.to_owned(),
    }
}
