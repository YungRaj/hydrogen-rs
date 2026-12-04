# Architecture and Workflow Visual Atlas (`hydrogen-rs`)

These Mermaid diagrams describe what the Rust engine executes, which solvers own which physics, how evidence gains authority, and where components are wired across the pure-Rust/C++/CUDA boundary.

## End-to-End Catalyst Discovery Engine

```mermaid
flowchart TB
    subgraph EXPLORE["1 · Explore the design space (Rust + rayon)"]
        direction LR
        SPACE["25.3B indexed candidates<br/>across 14 material classes"]
        SEARCH["Catalyst-guided, coverage-safe<br/>branch-and-bound search"]
        SCREEN["Physical descriptors +<br/>ONNX Runtime (ort) MLIP"]
        ARCHIVE["Diverse Pareto archive<br/>and regional champions"]
        SPACE --> SEARCH --> SCREEN --> ARCHIVE
    end

    subgraph VALIDATE["2 · Evaluate independent scientific objectives"]
        direction LR
        REACTOR["Cantera 3.2 C++ FFI +<br/>OpenFOAM / MOOSE"]
        ATOMISTIC["Quantum ESPRESSO (pw.x)<br/>DFT / NEB + CUDA-Q VQE"]
        POWER["CHE ORR, PEMFC &<br/>400-cell stack"]
    end

    subgraph EVIDENCE["3 · Establish evidence and decide what runs next"]
        direction LR
        NOVELTY["Prior-art and<br/>DOI checks"]
        EXPERIMENT["Experimental calibration<br/>and blinded holdouts"]
        REPORT["Six-point readiness report<br/>with fail-closed claim gates"]
        NOVELTY --> REPORT
        EXPERIMENT --> REPORT
    end

    ARCHIVE --> REACTOR --> REPORT
    ARCHIVE --> ATOMISTIC --> REPORT
    ARCHIVE --> POWER --> REPORT
    ARCHIVE --> NOVELTY
    REPORT -. "finished catalyst outcomes guide the next round" .-> SEARCH

    classDef explore fill:#e8f1ff,stroke:#2563eb,color:#172554
    classDef validate fill:#e8f8ee,stroke:#15803d,color:#052e16
    classDef evidence fill:#fff7dc,stroke:#b45309,color:#451a03
    class SPACE,SEARCH,SCREEN,ARCHIVE explore
    class REACTOR,ATOMISTIC,POWER validate
    class NOVELTY,EXPERIMENT,REPORT evidence
```

## Divide-and-Conquer Traversal (`search/indexed_space.rs`, `search/discovery.rs`)

```mermaid
flowchart TB
    ROOT["Index the 25,297,023,331-candidate space in O(1)"]
    PARTITION["Partition by 14 material classes<br/>and chemical region"]
    PROBE["Probe every region with<br/>rayon parallel schedules"]
    PRIORITY{"Do surrogate/MLIP models predict<br/>better catalyst performance?"}
    REFINE["Subdivide and evaluate sooner"]
    DEFER["Lower priority<br/>but retain coverage"]
    FLOOR["Apply fixed regional budget"]
    LEAF["Run resumable shard scans"]
    RESULTS["Update regional champions<br/>and Pareto archive"]
    CERTIFICATE["Issue coverage certificate<br/>and atomic JSON state"]

    ROOT --> PARTITION --> PROBE --> PRIORITY
    PRIORITY -- "Yes" --> REFINE --> LEAF
    PRIORITY -- "Not yet" --> DEFER --> FLOOR --> LEAF
    LEAF --> RESULTS
    LEAF --> CERTIFICATE
    RESULTS -. "primary-metric feedback" .-> PROBE

    classDef structure fill:#eef2ff,stroke:#4338ca,color:#1e1b4b
    classDef decision fill:#fff1f2,stroke:#be123c,color:#4c0519
    classDef execution fill:#ecfdf5,stroke:#047857,color:#022c22
    classDef proof fill:#fffbeb,stroke:#b45309,color:#451a03
    class ROOT,PARTITION,PROBE structure
    class PRIORITY,REFINE,DEFER,FLOOR decision
    class LEAF execution
    class RESULTS,CERTIFICATE proof
```

## Multi-Fidelity Solver & FFI Ownership

```mermaid
flowchart LR
    subgraph RUST["Pure-Rust Core (pipeline/lib.rs)"]
        ORCH["stages/orchestration.rs"]
        REACTOR_DISPATCH["reactors/models.rs"]
        SCREENING["screening/surface_screener.rs"]
        ELECTRO["fuel_cell/stack.rs"]
    end

    subgraph FFI["cxx C++/CUDA FFI & ONNX Runtime"]
        CANTERA["cantera_ffi.rs ↔ cantera_bridge.cpp<br/>(libcantera 3.2)"]
        CUDAQ["cudaq_ffi.rs ↔ cudaq_bridge.cpp<br/>(CUDA-Q + cuStateVec)"]
        ORT["screening/esen_ort.rs<br/>(ort ONNX Runtime)"]
    end

    subgraph SUBPROC["std::process::Command (Zero Shell)"]
        QE["validation/qe_workflows.rs<br/>(pw.x / neb.x)"]
        MOOSE["simulation/moose_backend.rs<br/>(moose-opt)"]
        OPENFOAM["simulation/external_runner.rs<br/>(multiphaseEulerFoam)"]
    end

    ORCH --> REACTOR_DISPATCH --> CANTERA
    ORCH --> SCREENING --> ORT
    ORCH --> QE
    ORCH --> CUDAQ
    ORCH --> ELECTRO
    REACTOR_DISPATCH -.-> MOOSE
    REACTOR_DISPATCH -.-> OPENFOAM
```
