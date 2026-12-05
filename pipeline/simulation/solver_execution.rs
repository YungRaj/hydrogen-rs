//! Solver execution service descriptors and resource allocation.

use crate::data_models::quantum::SolverExecution;

/// Build a default [`SolverExecution`] descriptor clamped to at least 1 MPI rank and 1 OpenMP thread.
pub fn default_solver_execution(mpi_ranks: usize, omp_threads: usize) -> SolverExecution {
    SolverExecution {
        mpi_ranks: mpi_ranks.max(1),
        omp_threads: omp_threads.max(1),
        kpoint_pools: 1,
        image_groups: 1,
        require_gpu: true,
    }
}
