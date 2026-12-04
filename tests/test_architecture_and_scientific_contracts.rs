use hydrogen::reactors::mechanism_yaml::render_surface_mechanism_yaml;
use hydrogen::screening::esen_ort::{evaluate_esen_onnx, MlipError};
use hydrogen::screening::structure_builders::build_fcc111_slab;
use hydrogen::simulation::executables::resolve_executable;
use std::path::Path;

#[test]
fn test_portable_executable_resolution_and_cantera_yaml_contract() {
    let missing = resolve_executable(
        "hydrogen_nonexistent_solver_binary_xyz",
        Some("HYDROGEN_NONEXISTENT_ENV"),
        None,
    );
    assert!(missing.is_none());

    let yaml = render_surface_mechanism_yaml("Ni-Co", 0.85, -0.25, -0.40);
    assert!(yaml.contains("thermo: ideal-gas"));
    assert!(yaml.contains("thermo: ideal-surface"));
    assert!(yaml.contains("reactions: none"));
    assert!(yaml.contains("reactions: [surface-reactions]"));
    assert!(yaml.contains("surface-reactions:"));
    assert!(yaml.contains("model: NASA7"));
}

#[test]
fn test_esen_missing_checkpoint_fails_closed() {
    let slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap();
    let err = evaluate_esen_onnx(Path::new("/tmp/does_not_exist_12345.onnx"), &slab, "eSen");
    assert_eq!(
        err,
        Err(MlipError::CheckpointNotFound(
            "/tmp/does_not_exist_12345.onnx".to_owned()
        ))
    );
}
