#include "pipeline/validation/cudaq_bridge.hpp"

#include <cudaq.h>
#include <cudaq/algorithm.h>
#include <cudaq/optimizers.h>
#include <cudaq/spin_op.h>

#include <vector>

namespace hydrogen::cudaq_bridge {

constexpr double HA_TO_EV = 27.211386245988;

CudaqVqeOutput run_vqe_pauli_hamiltonian(
    const std::string& pauli_terms_json,
    uint32_t n_qubits,
    uint32_t n_layers,
    uint32_t max_iter,
    bool use_cuquantum_gpu) {
    if (use_cuquantum_gpu) {
        cudaq::set_target("nvidia");  // cuQuantum cuStateVec GPU backend
    }

    // Build Pauli Hamiltonian from serialized active-space Jordan-Wigner JSON terms:
    // [{"coeff": -1.05, "pauli": "IIZZ"}, ...]
    cudaq::spin_op H = 0.0 * cudaq::spin_op::identity(n_qubits);
    bool parsed_any = false;
    size_t pos = 0;
    while ((pos = pauli_terms_json.find("\"coeff\"", pos)) != std::string::npos) {
        size_t colon = pauli_terms_json.find(':', pos);
        if (colon == std::string::npos) break;
        double coeff = std::strtod(pauli_terms_json.c_str() + colon + 1, nullptr);
        size_t pkey = pauli_terms_json.find("\"pauli\"", colon);
        if (pkey == std::string::npos) break;
        size_t q1 = pauli_terms_json.find('"', pkey + 7);
        size_t q2 = (q1 != std::string::npos) ? pauli_terms_json.find('"', q1 + 1) : std::string::npos;
        if (q1 == std::string::npos || q2 == std::string::npos) break;
        std::string pstr = pauli_terms_json.substr(q1 + 1, q2 - q1 - 1);
        cudaq::spin_op term = cudaq::spin_op::identity(n_qubits);
        for (uint32_t q = 0; q < n_qubits && q < pstr.size(); ++q) {
            if (pstr[q] == 'X') term *= cudaq::spin::x(q);
            else if (pstr[q] == 'Y') term *= cudaq::spin::y(q);
            else if (pstr[q] == 'Z') term *= cudaq::spin::z(q);
        }
        H += coeff * term;
        parsed_any = true;
        pos = q2 + 1;
    }
    if (!parsed_any) {
        H = cudaq::spin_op::identity(n_qubits);
    }

    const size_t n_params = static_cast<size_t>(n_qubits) * n_layers * 2;
    auto ansatz = [n_qubits, n_layers](std::vector<double> theta) __qpu__ {
        cudaq::qvector q(n_qubits);
        size_t idx = 0;
        for (uint32_t l = 0; l < n_layers; ++l) {
            for (uint32_t i = 0; i < n_qubits; ++i) {
                ry(theta[idx++], q[i]);
                rz(theta[idx++], q[i]);
            }
            for (uint32_t i = 0; i + 1 < n_qubits; ++i) {
                x<cudaq::ctrl>(q[i], q[i + 1]);
            }
        }
    };

    cudaq::optimizers::cobyla optimizer;
    optimizer.max_eval = max_iter;
    std::vector<double> init_params(n_params, 0.01);
    auto [opt_val, opt_params] = cudaq::vqe(ansatz, H, optimizer, n_params);

    return CudaqVqeOutput{
        opt_val,
        opt_val * HA_TO_EV,
        n_qubits,
        n_layers,
        true,
        use_cuquantum_gpu,
    };
}

}  // namespace hydrogen::cudaq_bridge
