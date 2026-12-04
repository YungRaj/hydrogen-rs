use hydrogen::evidence::experimental_dataset::{
    validate_experimental_dataset, ExperimentalBenchmarkRow, ExperimentalDatasetError,
};

#[test]
fn test_experimental_dataset_rejects_synthetic_de_novo_and_missing_doi() {
    let valid = vec![ExperimentalBenchmarkRow {
        catalyst: "27% Ni-73% Bi".to_owned(),
        reactor_type: "MMBCR".to_owned(),
        temperature_k: 1338.15,
        conversion: 0.95,
        source_doi: "10.1126/science.aao5023".to_owned(),
        synthetic_de_novo: false,
    }];
    assert!(validate_experimental_dataset(&valid).is_ok());

    let contaminated = vec![ExperimentalBenchmarkRow {
        catalyst: "de_novo_Ni".to_owned(),
        reactor_type: "PFR".to_owned(),
        temperature_k: 1073.15,
        conversion: 0.85,
        source_doi: "de_novo_predicted".to_owned(),
        synthetic_de_novo: true,
    }];
    assert_eq!(
        validate_experimental_dataset(&contaminated),
        Err(ExperimentalDatasetError::SyntheticContamination(
            "de_novo_Ni".to_owned()
        ))
    );
}
