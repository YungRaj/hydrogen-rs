//! Direct Rust <-> C++/CUDA FFI bridge to CUDA-Q + NVIDIA cuQuantum (`libcudaq` / `custatevec`).

use crate::data_models::quantum::VQEResult;
use thiserror::Error;

/// Errors returned by the CUDA-Q + cuQuantum C++ FFI VQE bridge.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CudaqFfiError {
    /// Binary was built without the `cudaq-ffi` Cargo feature.
    #[error("hydrogen was compiled without `--features cudaq-ffi` (CUDA-Q + cuQuantum C++ FFI)")]
    NotCompiledWithCudaqFfi,
    /// Error raised across the `cxx` boundary from C++/CUDA-Q.
    #[error("CUDA-Q C++ FFI error: {0}")]
    Cxx(String),
}

#[cfg(feature = "cudaq-ffi")]
#[cxx::bridge(namespace = "hydrogen::cudaq_bridge")]
mod ffi {
    struct CudaqVqeOutput {
        energy_ha: f64,
        energy_ev: f64,
        n_qubits: u32,
        n_layers: u32,
        converged: bool,
        gpu_cuquantum: bool,
    }

    unsafe extern "C++" {
        include!("pipeline/validation/cudaq_bridge.hpp");

        fn run_vqe_pauli_hamiltonian(
            pauli_terms_json: &CxxString,
            n_qubits: u32,
            n_layers: u32,
            max_iter: u32,
            use_cuquantum_gpu: bool,
        ) -> Result<CudaqVqeOutput>;
    }
}

/// Run a Pauli-Hamiltonian VQE optimization via the CUDA-Q C++ FFI bridge (requires `cudaq-ffi` feature).
pub fn run_cudaq_cuquantum_vqe(
    pauli_terms_json: &str,
    n_qubits: u32,
    n_layers: u32,
    max_iter: u32,
    use_cuquantum_gpu: bool,
) -> Result<VQEResult, CudaqFfiError> {
    #[cfg(feature = "cudaq-ffi")]
    {
        cxx::let_cxx_string!(terms = pauli_terms_json);
        let out = ffi::run_vqe_pauli_hamiltonian(
            &terms,
            n_qubits,
            n_layers,
            max_iter,
            use_cuquantum_gpu,
        )
        .map_err(|e| CudaqFfiError::Cxx(e.what().to_owned()))?;
        return Ok(VQEResult {
            energy_ha: out.energy_ha,
            energy_ev: out.energy_ev,
            n_qubits: out.n_qubits as usize,
            n_layers: out.n_layers as usize,
            evidence_level: if out.gpu_cuquantum {
                "cudaq_cuquantum_gpu"
            } else {
                "cudaq_cpu"
            }
            .to_owned(),
            catalyst_specific_hamiltonian: true,
            benchmarked: out.converged,
            hamiltonian: None,
            hf_energy_ha: None,
            correlation_energy_ev: None,
        });
    }
    #[cfg(not(feature = "cudaq-ffi"))]
    {
        let _ = (
            pauli_terms_json,
            n_qubits,
            n_layers,
            max_iter,
            use_cuquantum_gpu,
        );
        Err(CudaqFfiError::NotCompiledWithCudaqFfi)
    }
}
