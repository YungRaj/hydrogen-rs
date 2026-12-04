#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hydrogen::cudaq_bridge {

struct CudaqVqeOutput {
    double energy_ha;
    double energy_ev;
    uint32_t n_qubits;
    uint32_t n_layers;
    bool converged;
    bool gpu_cuquantum;
};

CudaqVqeOutput run_vqe_pauli_hamiltonian(
    const std::string& pauli_terms_json,
    uint32_t n_qubits,
    uint32_t n_layers,
    uint32_t max_iter,
    bool use_cuquantum_gpu);

}  // namespace hydrogen::cudaq_bridge
