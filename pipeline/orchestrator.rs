//! Pure-Rust CLI entrypoint for the Hydrogen pipeline (zero Python).

use hydrogen::stages::orchestration::{
    run_candidate_pipeline, run_full_campaign, PipelineRunConfig,
};
use std::path::PathBuf;

fn main() {
    let mut cfg = PipelineRunConfig {
        global_index: 0,
        mode: "thermocatalytic".to_owned(),
        feedstock: "CH4".to_owned(),
        temperature_k: None,
        pressure_pa: 101_325.0,
    };
    let mut campaign: Option<String> = None;
    let mut results_dir = PathBuf::from("results");
    let mut samples_per_class: u64 = 64;
    let mut top_k: usize = 10;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--campaign" => {
                campaign = args.next();
            }
            "--results-dir" => {
                if let Some(v) = args.next() {
                    results_dir = PathBuf::from(v);
                }
            }
            "--samples-per-class" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    samples_per_class = v;
                }
            }
            "--top-k" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    top_k = v;
                }
            }
            "--esen-onnx" => {
                if let Some(v) = args.next() {
                    std::env::set_var("HYDROGEN_ESEN_ONNX", v);
                }
            }
            "--index" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    cfg.global_index = v;
                }
            }
            "--mode" => {
                if let Some(v) = args.next() {
                    cfg.mode = v;
                }
            }
            "--feedstock" => {
                if let Some(v) = args.next() {
                    cfg.feedstock = v;
                }
            }
            "--temperature-k" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    cfg.temperature_k = Some(v);
                }
            }
            "--pressure-pa" => {
                if let Some(v) = args.next().and_then(|s| s.parse().ok()) {
                    cfg.pressure_pa = v;
                }
            }
            "--help" | "-h" => {
                println!(
                    "hydrogen [--campaign production|validation] [--results-dir DIR] [--samples-per-class N] [--top-k K] [--esen-onnx PATH] [--index N] [--mode MODE] [--feedstock NAME] [--temperature-k T] [--pressure-pa P]"
                );
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    if let Some(kind) = campaign {
        match run_full_campaign(&kind, &results_dir, samples_per_class, top_k) {
            Ok(res) => {
                println!("{}", serde_json::to_string_pretty(&res).unwrap());
            }
            Err(err) => {
                eprintln!("campaign error: {err}");
                std::process::exit(1);
            }
        }
        return;
    }

    match run_candidate_pipeline(&cfg) {
        Ok(summary) => {
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        }
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}
