#pragma once

#include <cstdint>

extern "C" {

int hydrogen_cudaq_run_vqe(
    const char* pauli_terms_json,
    uint32_t n_qubits,
    uint32_t n_layers,
    uint32_t max_iter,
    uint8_t use_cuquantum_gpu,
    double* out_energy_ha,
    double* out_energy_ev,
    uint8_t* out_converged,
    uint8_t* out_gpu_cuquantum,
    char* err_buf,
    uint32_t err_buf_len);

}  // extern "C"
