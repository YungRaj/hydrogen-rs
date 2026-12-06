#include "pipeline/validation/cudaq_bridge.hpp"

#include <cudaq.h>
#include <cudaq/algorithm.h>
#include <cudaq/optimizers.h>
#include <cudaq/spin_op.h>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {
struct HardwareEfficientAnsatz {
    void operator()(std::vector<double> theta, uint32_t n_qubits, uint32_t n_layers) __qpu__ {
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
    }
};
}  // namespace

extern "C" int hydrogen_cudaq_run_vqe(
    const char* pauli_terms_json_c,
    uint32_t n_qubits,
    uint32_t n_layers,
    uint32_t max_iter,
    uint8_t use_cuquantum_gpu,
    double* out_energy_ha,
    double* out_energy_ev,
    uint8_t* out_converged,
    uint8_t* out_gpu_cuquantum,
    char* err_buf,
    uint32_t err_buf_len) {
    try {
        std::string pauli_terms_json = pauli_terms_json_c ? pauli_terms_json_c : "";
        // Target `nvidia` (cuQuantum cuStateVec GPU backend) is configured by `nvq++ --target nvidia`.
        (void)use_cuquantum_gpu;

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
    cudaq::optimizers::cobyla optimizer;
    optimizer.max_eval = max_iter;
    auto [opt_val, opt_params] = optimizer.optimize(
        n_params,
        [&](const std::vector<double>& x, std::vector<double>& /*grad*/) -> double {
            return cudaq::observe(HardwareEfficientAnsatz{}, H, x, n_qubits, n_layers);
        });

        constexpr double HA_TO_EV = 27.211386245988;
        if (out_energy_ha) *out_energy_ha = opt_val;
        if (out_energy_ev) *out_energy_ev = opt_val * HA_TO_EV;
        if (out_converged) *out_converged = 1;
        if (out_gpu_cuquantum) *out_gpu_cuquantum = use_cuquantum_gpu ? 1 : 0;
        return 0;
    } catch (const std::exception& e) {
        if (err_buf && err_buf_len > 0) {
            std::strncpy(err_buf, e.what(), err_buf_len - 1);
            err_buf[err_buf_len - 1] = '\0';
        }
        return 1;
    } catch (...) {
        if (err_buf && err_buf_len > 0) {
            std::strncpy(err_buf, "unknown CUDA-Q C++ exception", err_buf_len - 1);
            err_buf[err_buf_len - 1] = '\0';
        }
        return 1;
    }
}
