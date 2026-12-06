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
mod ffi {
    use std::os::raw::c_char;

    unsafe extern "C" {
        pub fn hydrogen_cudaq_run_vqe(
            pauli_terms_json: *const c_char,
            n_qubits: u32,
            n_layers: u32,
            max_iter: u32,
            use_cuquantum_gpu: u8,
            out_energy_ha: *mut f64,
            out_energy_ev: *mut f64,
            out_converged: *mut u8,
            out_gpu_cuquantum: *mut u8,
            err_buf: *mut c_char,
            err_buf_len: u32,
        ) -> i32;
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
        use std::ffi::{CStr, CString};

        let c_terms = CString::new(pauli_terms_json)
            .map_err(|e| CudaqFfiError::Cxx(format!("invalid JSON string: {e}")))?;
        let mut energy_ha = 0.0_f64;
        let mut energy_ev = 0.0_f64;
        let mut converged = 0_u8;
        let mut gpu_cuquantum = 0_u8;
        let mut err_buf = vec![0_i8; 512];
        let rc = unsafe {
            ffi::hydrogen_cudaq_run_vqe(
                c_terms.as_ptr(),
                n_qubits,
                n_layers,
                max_iter,
                u8::from(use_cuquantum_gpu),
                &mut energy_ha,
                &mut energy_ev,
                &mut converged,
                &mut gpu_cuquantum,
                err_buf.as_mut_ptr() as *mut std::os::raw::c_char,
                err_buf.len() as u32,
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const std::os::raw::c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(CudaqFfiError::Cxx(msg));
        }
        return Ok(VQEResult {
            energy_ha,
            energy_ev,
            n_qubits: n_qubits as usize,
            n_layers: n_layers as usize,
            evidence_level: if gpu_cuquantum != 0 {
                "cudaq_cuquantum_gpu"
            } else {
                "cudaq_cpu"
            }
            .to_owned(),
            catalyst_specific_hamiltonian: true,
            benchmarked: converged != 0,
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
