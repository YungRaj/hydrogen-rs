//! Active-space Hamiltonian builder metadata for VQE transition-state correction.

use serde::{Deserialize, Serialize};

/// Active-space Hamiltonian specification for a catalyst transition-state VQE run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateHamiltonianSpec {
    /// Name of the catalyst candidate.
    pub catalyst_name: String,
    /// Number of spin-orbital qubits in the active space.
    pub n_qubits: usize,
    /// Number of active-space electrons.
    pub n_electrons: usize,
    /// Gaussian basis set identifier (e.g., `"def2-svp"`).
    pub basis: String,
    /// Target reaction pathway label.
    pub reaction_type: String,
}

/// Construct a [`CandidateHamiltonianSpec`] with `n_qubits` clamped to at least 4 and `"def2-svp"` basis.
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
