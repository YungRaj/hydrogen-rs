//! Solver case directory preparation for OpenFOAM and MOOSE.

use crate::data_models::artifacts::PhysicalCaseDocument;
use crate::io::json::write_atomic_json;
use std::path::{Path, PathBuf};

/// Create `case_dir` if missing and write `physical_case.json` inside it, returning the written path.
pub fn prepare_case_directory(
    case_dir: &Path,
    physical_case: &PhysicalCaseDocument,
) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(case_dir)?;
    let case_path = case_dir.join("physical_case.json");
    write_atomic_json(&case_path, physical_case)?;
    Ok(case_path)
}

/// Write minimal OpenFOAM `multiphaseEulerFoam` case directories (`system/`, `constant/`) into `case_dir`.
pub fn prepare_openfoam_fluidized_case(
    case_dir: &Path,
    u_g_m_s: f64,
    temperature_k: f64,
    pressure_pa: f64,
) -> std::io::Result<PathBuf> {
    let sys_dir = case_dir.join("system");
    let const_dir = case_dir.join("constant");
    std::fs::create_dir_all(&sys_dir)?;
    std::fs::create_dir_all(&const_dir)?;

    std::fs::write(
        sys_dir.join("controlDict"),
        "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n\
         application multiphaseEulerFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\n\
         endTime 0.5;\ndeltaT 0.001;\nwriteControl timeStep;\nwriteInterval 100;\n",
    )?;
    std::fs::write(
        sys_dir.join("fvSchemes"),
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }\n\
         ddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; }\n\
         divSchemes { default none; }\nlaplacianSchemes { default Gauss linear corrected; }\n",
    )?;
    std::fs::write(
        sys_dir.join("fvSolution"),
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\n\
         PIMPLE { nOuterCorrectors 1; nCorrectors 2; }\n",
    )?;
    std::fs::write(
        const_dir.join("phaseProperties"),
        format!(
            "FoamFile {{ version 2.0; format ascii; class dictionary; object phaseProperties; }}\n\
             phases (gas particles);\n// T_K = {temperature_k:.2}, P_Pa = {pressure_pa:.1}, u_g = {u_g_m_s:.4}\n"
        ),
    )?;
    Ok(sys_dir.join("controlDict"))
}

/// Write a MOOSE `ntec_coupled.i` input deck into `case_dir`.
pub fn prepare_moose_ntec_case(
    case_dir: &Path,
    temperature_k: f64,
    shear_rate_s: f64,
) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(case_dir)?;
    let input_path = case_dir.join("ntec_coupled.i");
    std::fs::write(
        &input_path,
        format!(
            "[Mesh]\n  type = GeneratedMesh\n  dim = 2\n  nx = 20\n  ny = 20\n[]\n\
             [Variables]\n  [ch4] initial_condition = 1.0 []\n[]\n\
             [Executioner]\n  type = Steady\n  solve_type = PJFNK\n[]\n\
             # T_K={temperature_k:.2} shear_rate_1_s={shear_rate_s:.2}\n"
        ),
    )?;
    Ok(input_path)
}
