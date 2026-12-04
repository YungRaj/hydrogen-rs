#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "hydrogen/pipeline/validation/cudaq_ffi.rs.h"

namespace hydrogen::cudaq_bridge {

CudaqVqeOutput run_vqe_pauli_hamiltonian(
    const std::string& pauli_terms_json,
    uint32_t n_qubits,
    uint32_t n_layers,
    uint32_t max_iter,
    bool use_cuquantum_gpu);

}  // namespace hydrogen::cudaq_bridge
