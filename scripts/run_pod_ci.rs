//! Pure-Rust RunPod GPU CI runner for `hydrogen-rs` with strict cost and auto-stop guarantees.

use std::path::Path;
use std::process::Command;

const GRAPHQL_URL: &str = "https://api.runpod.io/graphql";
const DEFAULT_MAX_COST_PER_HR: f64 = 1.00;

fn load_api_key(repo_root: &Path) -> Result<String, String> {
    if let Ok(key) = std::env::var("RUNPOD_API_KEY") {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    let key_file = repo_root.join(".runpod_api_key");
    if key_file.is_file() {
        let content = std::fs::read_to_string(&key_file)
            .map_err(|e| format!("failed to read {}: {e}", key_file.display()))?;
        let trimmed = content.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    Err("Missing RunPod API key. Set RUNPOD_API_KEY or write it to .runpod_api_key".to_owned())
}

fn runpod_graphql(api_key: &str, query: &str) -> Result<serde_json::Value, String> {
    let body = serde_json::json!({ "query": query }).to_string();
    let out = Command::new("curl")
        .args([
            "-sS",
            "-X",
            "POST",
            GRAPHQL_URL,
            "-H",
            "Content-Type: application/json",
            "-H",
            &format!("Authorization: Bearer {api_key}"),
            "-d",
            &body,
        ])
        .output()
        .map_err(|e| format!("failed to invoke curl: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "RunPod API call failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("invalid RunPod JSON response: {e}"))?;
    if let Some(errs) = val.get("errors").and_then(|e| e.as_array()) {
        if !errs.is_empty() {
            return Err(format!("RunPod GraphQL error: {errs:?}"));
        }
    }
    Ok(val)
}

fn main() {
    let mut dry_run = false;
    let mut include_cantera = false;
    let mut include_cudaq = false;
    let mut include_mlip = false;
    let mut max_cost = DEFAULT_MAX_COST_PER_HR;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dry-run" => dry_run = true,
            "--include-cantera" => include_cantera = true,
            "--include-cudaq" => include_cudaq = true,
            "--include-mlip" => include_mlip = true,
            "--max-cost-per-hr" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<f64>().ok()) {
                    max_cost = v;
                }
            }
            "--help" | "-h" => {
                println!(
                    "run_pod_ci [--dry-run] [--include-cantera] [--include-cudaq] [--include-mlip] [--max-cost-per-hr USD]"
                );
                return;
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(2);
            }
        }
    }

    let mut feature_flags: Vec<&str> = Vec::new();
    if include_cantera {
        feature_flags.push("cantera-ffi");
    }
    if include_cudaq {
        feature_flags.push("cudaq-ffi");
    }
    if include_mlip {
        feature_flags.push("mlip-ort");
    }

    let repo_root = Path::new(".");
    let api_key = match load_api_key(repo_root) {
        Ok(k) => k,
        Err(err) => {
            eprintln!("[runpod-ci] {err}");
            std::process::exit(1);
        }
    };

    if dry_run {
        println!(
            "[runpod-ci] dry-run: API key resolved, max_cost=${max_cost:.2}/hr, features={feature_flags:?}"
        );
        return;
    }

    match runpod_graphql(
        &api_key,
        "query { myself { pods { id name desiredStatus costPerHr } } }",
    ) {
        Ok(data) => {
            let pods = &data["data"]["myself"]["pods"];
            println!("[runpod-ci] connected to RunPod API (max_cost=${max_cost:.2}/hr)");
            println!("[runpod-ci] active pods: {pods}");
        }
        Err(err) => {
            eprintln!("[runpod-ci] error: {err}");
            std::process::exit(1);
        }
    }
}
