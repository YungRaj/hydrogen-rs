//! Pure-Rust CLI entrypoint for the Hydrogen pipeline (zero Python).

use hydrogen::stages::orchestration::{run_candidate_pipeline, PipelineRunConfig};

fn main() {
    let mut cfg = PipelineRunConfig {
        global_index: 0,
        mode: "thermocatalytic".to_owned(),
        feedstock: "CH4".to_owned(),
        temperature_k: None,
        pressure_pa: 101_325.0,
    };

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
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
                    "hydrogen [--index N] [--mode MODE] [--feedstock NAME] [--temperature-k T] [--pressure-pa P]"
                );
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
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
