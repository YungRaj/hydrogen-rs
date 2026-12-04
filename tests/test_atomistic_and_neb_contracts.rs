use hydrogen::screening::structure_builders::build_fcc111_slab;
use hydrogen::validation::neb_path::interpolate_linear_neb_path;
use hydrogen::validation::qe_workflows::{render_pw_input, QEConfig};

#[test]
fn test_neb_interpolation_preserves_constraints_and_endpoints() {
    let initial = build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap();
    let mut final_st = initial.clone();
    final_st.atoms.last_mut().unwrap().position[2] += 1.2;

    let path = interpolate_linear_neb_path(&initial, &final_st, 5);
    assert_eq!(path.len(), 5);
    assert_eq!(path[0].atoms.last().unwrap().position, initial.atoms.last().unwrap().position);
    assert_eq!(path[4].atoms.last().unwrap().position, final_st.atoms.last().unwrap().position);
    assert!(path[2].atoms.iter().zip(&initial.atoms).all(|(a, b)| a.fixed == b.fixed));

    let cfg = QEConfig {
        nspin: 1,
        ..QEConfig::default()
    };
    let inp = render_pw_input(&path[2], &cfg);
    assert!(inp.contains("nspin = 1"));
    assert!(!inp.contains("starting_magnetization"));
}
