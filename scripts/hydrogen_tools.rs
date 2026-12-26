//! Pure-Rust scientific analysis, DFT parsing, thermodynamics, wet-lab ingestion,
//! and multi-seed mega-sweep CLI (`hydrogen_tools`).
//!
//! Replaces the legacy Python helper scripts (`ingest_wet_lab_csv.py`, `parse_neb_dft.py`,
//! `parse_orr_dft.py`, `ab_initio_thermo.py`, `fit_spin_calibration.py`, `mega_sweep.py`)
//! with zero Python runtime dependencies.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const RY_TO_EV: f64 = 13.605693122994;
const KB_EV_K: f64 = 8.617333262e-5;
const REF_H2_EV_50RY: f64 = -31.7431;
const REF_H2O_EV_50RY: f64 = -599.1663;

fn usage() {
    eprintln!(
        "Usage: hydrogen_tools <subcommand> [options]\n\n\
         Subcommands:\n\
           ingest-wet-lab       Validate & ingest a wet-lab instrument CSV with SHA-256 + closure checks\n\
           parse-neb-dft        Parse 50 Ry QE IS/TS/FS outputs against neb_results.json\n\
           parse-orr-dft        Parse 50 Ry QE ORR CHE (clean/OH/O/OOH) into vacuum & solvated U_L\n\
           ab-initio-thermo     Compute 1073.15 K NIST-JANAF Gibbs free energies & oxidation tiers\n\
           fit-spin-calibration Parse 50 Ry DFT suites & fit OLS residual = b0 + b1 * |mag|\n\
           mega-sweep           Fault-tolerant multi-seed Rust hydrogen campaign orchestrator"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        usage();
        return;
    }
    let res = match args[0].as_str() {
        "ingest-wet-lab" => cmd_ingest_wet_lab(&args[1..]),
        "parse-neb-dft" => cmd_parse_neb_dft(&args[1..]),
        "parse-orr-dft" => cmd_parse_orr_dft(&args[1..]),
        "ab-initio-thermo" => cmd_ab_initio_thermo(&args[1..]),
        "fit-spin-calibration" => cmd_fit_spin_calibration(&args[1..]),
        "mega-sweep" => cmd_mega_sweep(&args[1..]),
        other => Err(format!("unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

fn now_utc_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // Civil date from Unix days (Howard Hinnant algorithm, UTC)
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{yr:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

fn write_atomic_json(path: &Path, val: &Value) -> Result<(), String> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
    }
    let tmp = path.with_extension("tmp");
    let text = serde_json::to_string_pretty(val).map_err(|e| e.to_string())? + "\n";
    fs::write(&tmp, text).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(())
}

fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    (v * f).round() / f
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

#[derive(Debug, Clone)]
struct PwParsed {
    conv: bool,
    done: bool,
    e_ev: Option<f64>,
    mag: Option<f64>,
    absmag: Option<f64>,
    acc: Option<f64>,
}

fn parse_last_number_before(line: &str, unit: &str) -> Option<f64> {
    let before = line.split(unit).next()?;
    let tok = before.split_whitespace().last()?;
    tok.parse::<f64>().ok()
}

fn parse_pw_out(path: &Path) -> Option<PwParsed> {
    if !path.is_file() {
        return None;
    }
    let txt = fs::read_to_string(path).ok()?;
    let conv = txt.contains("convergence has been achieved");
    let done = txt.contains("JOB DONE.");
    let mut e_bang: Option<f64> = None;
    let mut e_any: Option<f64> = None;
    let mut mag: Option<f64> = None;
    let mut absmag: Option<f64> = None;
    let mut acc: Option<f64> = None;
    for line in txt.lines() {
        let trim = line.trim_start();
        if trim.starts_with('!') && trim.contains("total energy") && trim.contains("Ry") {
            if let Some(v) = parse_last_number_before(trim, "Ry") {
                e_bang = Some(v * RY_TO_EV);
            }
        } else if trim.contains("total energy") && trim.contains('=') && trim.contains("Ry") {
            if let Some(v) = parse_last_number_before(trim, "Ry") {
                e_any = Some(v * RY_TO_EV);
            }
        } else if trim.contains("total magnetization") && trim.contains("Bohr") {
            if let Some(v) = parse_last_number_before(trim, "Bohr") {
                mag = Some(v);
            }
        } else if trim.contains("absolute magnetization") && trim.contains("Bohr") {
            if let Some(v) = parse_last_number_before(trim, "Bohr") {
                absmag = Some(v);
            }
        } else if trim.contains("estimated scf accuracy") && trim.contains("Ry") {
            if let Some(v) = parse_last_number_before(trim, "Ry") {
                acc = Some(v);
            }
        }
    }
    Some(PwParsed {
        conv,
        done,
        e_ev: e_bang.or(e_any),
        mag,
        absmag,
        acc,
    })
}

// ============================================================================
// 1. ingest-wet-lab (replaces scripts/ingest_wet_lab_csv.py)
// ============================================================================
fn cmd_ingest_wet_lab(args: &[String]) -> Result<(), String> {
    let mut raw_csv: Option<PathBuf> = None;
    let mut dataset = PathBuf::from("results/experimental/literature_experimental_dataset.json");
    let mut catalyst: Option<String> = None;
    let mut reactor: Option<String> = None;
    let mut split: Option<String> = None;
    let mut temp_k: Option<f64> = None;
    let mut conversion: Option<f64> = None;
    let mut h2_sel: f64 = 0.98;
    let mut c_sel: f64 = 0.98;
    let mut c_closure: Option<f64> = None;
    let mut h_closure: Option<f64> = None;
    let mut raman_id_ig: Option<f64> = None;
    let mut tos_h: f64 = 24.0;
    let mut doi: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let k = args[i].as_str();
        let next = || {
            args.get(i + 1)
                .cloned()
                .ok_or_else(|| format!("missing value for {k}"))
        };
        match k {
            "--raw-csv" => { raw_csv = Some(PathBuf::from(next()?)); i += 2; }
            "--dataset" => { dataset = PathBuf::from(next()?); i += 2; }
            "--catalyst" => { catalyst = Some(next()?); i += 2; }
            "--reactor" => { reactor = Some(next()?); i += 2; }
            "--split" => { split = Some(next()?); i += 2; }
            "--temp-k" => { temp_k = Some(next()?.parse().map_err(|_| "invalid --temp-k")?); i += 2; }
            "--conversion" => { conversion = Some(next()?.parse().map_err(|_| "invalid --conversion")?); i += 2; }
            "--h2-sel" => { h2_sel = next()?.parse().map_err(|_| "invalid --h2-sel")?; i += 2; }
            "--c-sel" => { c_sel = next()?.parse().map_err(|_| "invalid --c-sel")?; i += 2; }
            "--c-closure" => { c_closure = Some(next()?.parse().map_err(|_| "invalid --c-closure")?); i += 2; }
            "--h-closure" => { h_closure = Some(next()?.parse().map_err(|_| "invalid --h-closure")?); i += 2; }
            "--raman-id-ig" => { raman_id_ig = Some(next()?.parse().map_err(|_| "invalid --raman-id-ig")?); i += 2; }
            "--tos-h" => { tos_h = next()?.parse().map_err(|_| "invalid --tos-h")?; i += 2; }
            "--doi" => { doi = Some(next()?); i += 2; }
            other => return Err(format!("unknown option for ingest-wet-lab: {other}")),
        }
    }

    let raw_csv = raw_csv.ok_or("missing --raw-csv")?;
    let catalyst = catalyst.ok_or("missing --catalyst")?;
    let reactor = reactor.ok_or("missing --reactor")?;
    let split = split.ok_or("missing --split")?;
    let temp_k = temp_k.ok_or("missing --temp-k")?;
    let conversion = conversion.ok_or("missing --conversion")?;
    let c_closure = c_closure.ok_or("missing --c-closure")?;
    let h_closure = h_closure.ok_or("missing --h-closure")?;
    let doi = doi.ok_or("missing --doi")?;

    if !matches!(reactor.as_str(), "PFR" | "PBR" | "Fluidized" | "MMBCR" | "NTEC" | "PEMFC") {
        return Err(format!("invalid --reactor: {reactor}"));
    }
    if !matches!(split.as_str(), "calibration" | "holdout") {
        return Err(format!("invalid --split: {split} (must be calibration or holdout)"));
    }
    if !raw_csv.is_file() {
        return Err(format!("raw instrument CSV not found: {}", raw_csv.display()));
    }
    if doi.trim().is_empty() || doi.to_lowercase().contains("de_novo") {
        return Err("source_doi must be non-empty and cannot contain 'de_novo'".to_owned());
    }
    if !(0.0..=1.0).contains(&conversion) {
        return Err(format!("conversion {conversion} outside [0, 1]"));
    }
    if !(0.95..=1.05).contains(&c_closure) || !(0.95..=1.05).contains(&h_closure) {
        return Err(format!(
            "atom balance closure out of [0.95, 1.05]: C={c_closure}, H={h_closure}"
        ));
    }

    let digest = sha256_file_hex(&raw_csv)?;
    let record = json!({
        "catalyst": catalyst,
        "reactor_type": reactor,
        "temperature_k": temp_k,
        "conversion": conversion,
        "source_doi": doi,
        "synthetic_de_novo": false,
        "split": split,
        "split_assigned_at_utc": now_utc_iso(),
        "h2_selectivity_fraction": h2_sel,
        "solid_carbon_yield_fraction": c_sel,
        "carbon_balance_closure_fraction": c_closure,
        "hydrogen_balance_closure_fraction": h_closure,
        "tos_hours": tos_h,
        "raman_id_ig": raman_id_ig,
        "raw_source_path": raw_csv.to_string_lossy(),
        "raw_source_sha256": digest,
    });

    let mut rows: Vec<Value> = if dataset.is_file() {
        serde_json::from_str(&fs::read_to_string(&dataset).map_err(|e| e.to_string())?)
            .map_err(|e| format!("parse {}: {e}", dataset.display()))?
    } else {
        Vec::new()
    };
    rows.push(record);
    write_atomic_json(&dataset, &Value::Array(rows.clone()))?;

    let cal_n = rows
        .iter()
        .filter(|r| r.get("catalyst").and_then(Value::as_str) == Some(catalyst.as_str())
            && r.get("split").and_then(Value::as_str) == Some("calibration"))
        .count();
    let hold_n = rows
        .iter()
        .filter(|r| r.get("catalyst").and_then(Value::as_str) == Some(catalyst.as_str())
            && r.get("split").and_then(Value::as_str) == Some("holdout"))
        .count();
    println!(
        "Ingested {catalyst} ({split}, sha256={}...) -> {}",
        &digest[..12],
        dataset.display()
    );
    println!("Split status for {catalyst}: calibration={cal_n}/3, holdout={hold_n}/3");
    if cal_n >= 3 && hold_n >= 3 {
        println!("READY: Split-completeness gate satisfied (>=3 calibration & >=3 holdout units).");
    }
    Ok(())
}

// ============================================================================
// 2. parse-neb-dft (replaces scripts/parse_neb_dft.py)
// ============================================================================
fn cmd_parse_neb_dft(args: &[String]) -> Result<(), String> {
    let mut neb_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--out" {
            out_path = Some(PathBuf::from(args.get(i + 1).ok_or("missing --out")?));
            i += 2;
        } else if neb_dir.is_none() {
            neb_dir = Some(PathBuf::from(&args[i]));
            i += 1;
        } else {
            return Err(format!("unexpected argument: {}", args[i]));
        }
    }
    let neb_dir = neb_dir.ok_or("usage: parse-neb-dft <neb_dir> [--out FILE]")?;
    let meta_str = fs::read_to_string(neb_dir.join("neb_results.json"))
        .map_err(|e| format!("read neb_results.json: {e}"))?;
    let neb_meta: Map<String, Value> =
        serde_json::from_str(&meta_str).map_err(|e| e.to_string())?;

    println!(
        "{:<22} | {:<4} | {:<4} | {:>5} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7}",
        "System", "Flg2", "Flg1", "|mag|", "Ea_BEP", "Ea_MLIP", "Ea_DFT1", "Ea_DFT2", "dRxn_D2", "D2-MLIP"
    );
    println!("{}", "-".repeat(108));

    let mut rows = Vec::new();
    let mut conv_diffs = Vec::new();
    for (sys_name, m) in &neb_meta {
        if m.get("error").is_some() {
            continue;
        }
        let tags = ["IS", "TS", "FS"];
        let r2: Vec<Option<PwParsed>> = tags
            .iter()
            .map(|t| parse_pw_out(&neb_dir.join(format!("{sys_name}__{t}")).join("pw.out")))
            .collect();
        let r1: Vec<Option<PwParsed>> = tags
            .iter()
            .map(|t| parse_pw_out(&neb_dir.join(format!("{sys_name}__{t}")).join("pw_warm.out")))
            .collect();
        if r2.iter().all(Option::is_none) && r1.iter().all(Option::is_none) {
            continue;
        }
        let flg = |rs: &[Option<PwParsed>]| -> String {
            rs.iter()
                .map(|o| match o {
                    Some(p) if p.conv => 'C',
                    Some(_) => 'R',
                    None => '-',
                })
                .collect()
        };
        let flg2 = flg(&r2);
        let flg1 = flg(&r1);
        let is_mag = r2.iter().any(|o| o.as_ref().and_then(|p| p.mag).is_some());
        let e2 = |idx: usize| r2[idx].as_ref().and_then(|p| p.e_ev);
        let e1 = |idx: usize| r1[idx].as_ref().and_then(|p| p.e_ev);

        let (ea_dft1, ea_dft2, drxn_dft2, mag) = if is_mag {
            let ea2 = e2(1).zip(e2(0)).map(|(ts, is_)| ts - is_);
            let dr2 = e2(2).zip(e2(0)).map(|(fs_, is_)| fs_ - is_);
            let ea1 = e1(1).zip(e1(0)).map(|(ts, is_)| ts - is_);
            let m0 = r2[0].as_ref().and_then(|p| p.mag).map(f64::abs).unwrap_or(0.0);
            (ea1, ea2, dr2, m0)
        } else {
            let ea1 = e2(1).zip(e2(0)).map(|(ts, is_)| ts - is_);
            let dr2 = e2(2).zip(e2(0)).map(|(fs_, is_)| fs_ - is_);
            (ea1, ea1, dr2, 0.0)
        };
        let ea_mlip = m.get("ea_neb_ev").and_then(Value::as_f64);
        let ea_bep = m.get("ea_bep_iso_ev").and_then(Value::as_f64);
        let diff = ea_dft2.zip(ea_mlip).map(|(d, ml)| d - ml);
        let all_conv = r2.iter().all(|o| o.as_ref().is_some_and(|p| p.conv));

        let fmt_opt = |v: Option<f64>, w: usize, signed: bool| match v {
            None => format!("{:>w$}", "-"),
            Some(x) if signed => format!("{x:+w$.3}"),
            Some(x) => format!("{x:w$.3}"),
        };
        println!(
            "{:<22} | {:<4} | {:<4} | {:>5.2} | {} | {} | {} | {} | {} | {}",
            sys_name,
            flg2,
            flg1,
            mag,
            fmt_opt(ea_bep, 6, false),
            fmt_opt(ea_mlip, 7, false),
            fmt_opt(ea_dft1, 7, false),
            fmt_opt(ea_dft2, 7, false),
            fmt_opt(drxn_dft2, 7, true),
            fmt_opt(diff, 7, true),
        );
        if all_conv {
            if let Some(d) = diff {
                conv_diffs.push(d);
            }
        }
        rows.push(json!({
            "system": sys_name,
            "flags_ns2": flg2,
            "flags_ns1": flg1,
            "all_conv": all_conv,
            "is_mag": is_mag,
            "abs_mag_is": round_n(mag, 3),
            "mlip_neb_conv": m.get("converged").and_then(Value::as_bool).unwrap_or(false),
            "ea_bep_mlip_ev": ea_bep,
            "ea_neb_mlip_ev": ea_mlip,
            "ea_ts_dft_ns1_ev": ea_dft1.map(|v| round_n(v, 4)),
            "ea_ts_dft_ns2_ev": ea_dft2.map(|v| round_n(v, 4)),
            "drxn_coads_dft_ns2_ev": drxn_dft2.map(|v| round_n(v, 4)),
            "dft_minus_mlip_ev": diff.map(|v| round_n(v, 4)),
            "d_ch_ts_ang": m.get("d_ch_ts_ang"),
        }));
    }

    let stats = if !conv_diffs.is_empty() {
        let n = conv_diffs.len() as f64;
        let mean = conv_diffs.iter().sum::<f64>() / n;
        let mae = conv_diffs.iter().map(|d| d.abs()).sum::<f64>() / n;
        let rmse = (conv_diffs.iter().map(|d| d * d).sum::<f64>() / n).sqrt();
        println!(
            "\nConverged 50 Ry DFT TS barriers (n={}): mean(DFT-MLIP)={mean:+.3} eV, MAE={mae:.3} eV, RMSE={rmse:.3} eV",
            conv_diffs.len()
        );
        json!({
            "n_converged": conv_diffs.len(),
            "mean_dft_minus_mlip_ev": round_n(mean, 4),
            "mae_ev": round_n(mae, 4),
            "rmse_ev": round_n(rmse, 4),
        })
    } else {
        json!({})
    };

    if let Some(out) = out_path {
        write_atomic_json(&out, &json!({ "rows": rows, "stats": stats }))?;
        println!("Wrote {}", out.display());
    }
    Ok(())
}

// ============================================================================
// 3. parse-orr-dft (replaces scripts/parse_orr_dft.py)
// ============================================================================
fn cmd_parse_orr_dft(args: &[String]) -> Result<(), String> {
    let mut dft_dir: Option<PathBuf> = None;
    let mut mlip_json: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mlip-json" => { mlip_json = Some(PathBuf::from(args.get(i + 1).ok_or("missing --mlip-json")?)); i += 2; }
            "--out" => { out_path = Some(PathBuf::from(args.get(i + 1).ok_or("missing --out")?)); i += 2; }
            other if dft_dir.is_none() => { dft_dir = Some(PathBuf::from(other)); i += 1; }
            other => return Err(format!("unexpected argument: {other}")),
        }
    }
    let dft_dir = dft_dir.ok_or("usage: parse-orr-dft <dft_dir> [--mlip-json FILE] [--out FILE]")?;
    let mut mlip_map: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(mp) = mlip_json.filter(|p| p.is_file()) {
        if let Ok(arr) = serde_json::from_str::<Vec<Value>>(&fs::read_to_string(&mp).unwrap_or_default()) {
            for row in arr {
                if let Some(name) = row.get("name").and_then(Value::as_str) {
                    mlip_map.insert(name.to_owned(), row);
                }
            }
        }
    }

    let mut bases = BTreeSet::new();
    for entry in fs::read_dir(&dft_dir).map_err(|e| format!("read_dir {}: {e}", dft_dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let name = if path.is_dir() && path.join("pw.out").is_file() {
            path.file_name().and_then(|s| s.to_str()).map(str::to_owned)
        } else if path.extension().and_then(|s| s.to_str()) == Some("out") {
            path.file_stem().and_then(|s| s.to_str()).map(str::to_owned)
        } else {
            None
        };
        if let Some(mut stem) = name {
            for suf in ["__OOH", "__OH", "__O"] {
                if let Some(stripped) = stem.strip_suffix(suf) {
                    stem = stripped.to_owned();
                    break;
                }
            }
            if !stem.starts_with("ref_") {
                bases.insert(stem);
            }
        }
    }

    let resolve = |job: &str| -> Option<PwParsed> {
        let sub = dft_dir.join(job).join("pw.out");
        if sub.is_file() {
            parse_pw_out(&sub)
        } else {
            parse_pw_out(&dft_dir.join(format!("{job}.out")))
        }
    };
    let e_oh_ref = REF_H2O_EV_50RY - 0.5 * REF_H2_EV_50RY;
    let e_o_ref = REF_H2O_EV_50RY - REF_H2_EV_50RY;
    let e_ooh_ref = 2.0 * REF_H2O_EV_50RY - 1.5 * REF_H2_EV_50RY;

    let to_json = |p: &Option<PwParsed>| match p {
        None => json!({ "exists": false }),
        Some(x) => json!({
            "exists": true,
            "converged": x.conv,
            "job_done": x.done,
            "energy_ev": x.e_ev.map(|v| round_n(v, 5)),
            "total_mag_bohr": round_n(x.mag.unwrap_or(0.0), 3),
            "scf_acc_ry": x.acc,
        }),
    };

    let mut rows = Vec::new();
    for base in bases {
        let clean = resolve(&base);
        let oh = resolve(&format!("{base}__OH"));
        let o = resolve(&format!("{base}__O"));
        let ooh = resolve(&format!("{base}__OOH"));
        let status: String = [&clean, &oh, &o, &ooh]
            .iter()
            .map(|p| match p {
                Some(x) if x.conv => 'C',
                Some(_) => 'R',
                None => '.',
            })
            .collect();
        let mut obj = Map::new();
        obj.insert("name".into(), json!(base));
        obj.insert("scf_status".into(), json!(status));
        obj.insert("all_converged".into(), json!(status == "CCCC"));
        obj.insert("clean".into(), to_json(&clean));
        obj.insert("oh".into(), to_json(&oh));
        obj.insert("o".into(), to_json(&o));
        obj.insert("ooh".into(), to_json(&ooh));
        if let (Some(e0), Some(eoh), Some(eo), Some(eooh)) = (
            clean.as_ref().and_then(|x| x.e_ev),
            oh.as_ref().and_then(|x| x.e_ev),
            o.as_ref().and_then(|x| x.e_ev),
            ooh.as_ref().and_then(|x| x.e_ev),
        ) {
            let dg_oh = (eoh - e0 - e_oh_ref) + 0.35;
            let dg_o = (eo - e0 - e_o_ref) + 0.05;
            let dg_ooh = (eooh - e0 - e_ooh_ref) + 0.40;
            let best_step = |oh_v: f64, o_v: f64, ooh_v: f64| -> (&'static str, f64) {
                let steps = [
                    ("O2->OOH*", 4.92 - ooh_v),
                    ("OOH*->O*", ooh_v - o_v),
                    ("O*->OH*", o_v - oh_v),
                    ("OH*->H2O", oh_v),
                ];
                *steps.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap()
            };
            let (pds, u_l) = best_step(dg_oh, dg_o, dg_ooh);
            let (pds_s, u_l_s) = best_step(dg_oh - 0.30, dg_o, dg_ooh - 0.30);
            obj.insert(
                "dft_50ry".into(),
                json!({
                    "dg_oh_ev": round_n(dg_oh, 4),
                    "dg_o_ev": round_n(dg_o, 4),
                    "dg_ooh_ev": round_n(dg_ooh, 4),
                    "u_l_v": round_n(u_l, 4),
                    "eta_orr_v": round_n(1.23 - u_l, 4),
                    "pds": pds,
                    "u_l_solv_v": round_n(u_l_s, 4),
                    "eta_orr_solv_v": round_n(1.23 - u_l_s, 4),
                    "pds_solv": pds_s,
                }),
            );
        }
        if let Some(m) = mlip_map.get(&base) {
            obj.insert(
                "mlip".into(),
                json!({
                    "esen_u_l_v": m["esen_conserving"]["u_l_v"],
                    "esen_eta_v": m["esen_conserving"]["eta_orr_v"],
                    "uma_u_l_v": m["uma_s_1p2"]["u_l_v"],
                    "uma_eta_v": m["uma_s_1p2"]["eta_orr_v"],
                }),
            );
        }
        rows.push(Value::Object(obj));
    }

    rows.sort_by(|a, b| {
        let ea = a["dft_50ry"]["eta_orr_v"].as_f64().unwrap_or(99.0);
        let eb = b["dft_50ry"]["eta_orr_v"].as_f64().unwrap_or(99.0);
        ea.total_cmp(&eb)
    });

    println!(
        "{:<18} {:<5} {:>7} {:>7} {:>7} {:>8} {:>9} {:>9} {:<10}",
        "Catalyst", "SCF", "dG_OH", "dG_O", "dG_OOH", "U_L(vac)", "U_L(solv)", "eta(solv)", "PDS(solv)"
    );
    println!("{}", "-".repeat(88));
    for r in &rows {
        let name = r["name"].as_str().unwrap_or("");
        let scf = r["scf_status"].as_str().unwrap_or("");
        if let Some(d) = r.get("dft_50ry").and_then(Value::as_object) {
            println!(
                "{:<18} {:<5} {:>7.3} {:>7.3} {:>7.3} {:>8.3} {:>9.3} {:>9.3} {:<10}",
                name,
                scf,
                d["dg_oh_ev"].as_f64().unwrap_or(0.0),
                d["dg_o_ev"].as_f64().unwrap_or(0.0),
                d["dg_ooh_ev"].as_f64().unwrap_or(0.0),
                d["u_l_v"].as_f64().unwrap_or(0.0),
                d["u_l_solv_v"].as_f64().unwrap_or(0.0),
                d["eta_orr_solv_v"].as_f64().unwrap_or(0.0),
                d["pds_solv"].as_str().unwrap_or(""),
            );
        } else {
            println!("{name:<18} {scf:<5} (incomplete)");
        }
    }

    if let Some(out) = out_path {
        write_atomic_json(&out, &Value::Array(rows))?;
        println!("Wrote {}", out.display());
    }
    Ok(())
}

// ============================================================================
// 4. ab-initio-thermo (replaces scripts/ab_initio_thermo.py)
// ============================================================================
fn dmu_std_1073k(species: &str) -> f64 {
    match species {
        "H2" => 0.273 + 0.321 - 1.870,
        "CH4" => 1.199 + 0.569 - 2.783,
        "H2O" => 0.568 + 0.399 - 2.623,
        "graphene_C" => 0.165 + 0.125 - 0.302,
        _ => 0.0,
    }
}

fn corr_dg_o_1073k() -> f64 {
    -0.203 + dmu_std_1073k("H2") - dmu_std_1073k("H2O")
}

fn critical_h2o_h2_ratio_1073k(de_o_ev: f64) -> f64 {
    ((de_o_ev + corr_dg_o_1073k()) / (KB_EV_K * 1073.15)).exp()
}

fn classify_ox_1073k(de_o_ev: f64) -> (&'static str, f64) {
    let ratio = critical_h2o_h2_ratio_1073k(de_o_ev);
    let tier = if ratio >= 1e-2 {
        "wet_feed_ok (>=1%)"
    } else if ratio >= 1e-4 {
        "pipeline_ok (>=100ppm)"
    } else if ratio >= 1e-6 {
        "dry_feed_ok (>=1ppm)"
    } else {
        "uhp_only (<1ppm)"
    };
    (tier, ratio)
}

fn fmt_ratio(r: f64) -> String {
    if r >= 10.0 {
        format!("{r:.1e}")
    } else if r >= 1e-2 {
        format!("{:.2}%", r * 100.0)
    } else if r >= 1e-6 {
        format!("{:.1}ppm", r * 1e6)
    } else {
        format!("{r:.1e}")
    }
}

fn cmd_ab_initio_thermo(args: &[String]) -> Result<(), String> {
    let mut stress_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut top_n: usize = 30;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--stress" => { stress_path = Some(PathBuf::from(args.get(i + 1).ok_or("missing --stress")?)); i += 2; }
            "--out" => { out_path = Some(PathBuf::from(args.get(i + 1).ok_or("missing --out")?)); i += 2; }
            "--top" => { top_n = args.get(i + 1).ok_or("missing --top")?.parse().map_err(|_| "bad --top")?; i += 2; }
            other => return Err(format!("unknown option for ab-initio-thermo: {other}")),
        }
    }

    let corr_o = corr_dg_o_1073k();
    let corr_h = 0.133 - 0.5 * dmu_std_1073k("H2");
    let corr_c = -0.168 - dmu_std_1073k("graphene_C");
    let kt = KB_EV_K * 1073.15;
    let corrections = json!({
        "dmu_H2_1073K_eV": round_n(dmu_std_1073k("H2"), 4),
        "dmu_CH4_1073K_eV": round_n(dmu_std_1073k("CH4"), 4),
        "dmu_H2O_1073K_eV": round_n(dmu_std_1073k("H2O"), 4),
        "dmu_graphene_C_1073K_eV": round_n(dmu_std_1073k("graphene_C"), 4),
        "corr_dG_O_minus_dE_O_at_ratio1_eV": round_n(corr_o, 4),
        "corr_dG_H_minus_dE_H_at_1bar_eV": round_n(corr_h, 4),
        "corr_dG_C_minus_dE_C_vs_gr_eV": round_n(corr_c, 4),
        "dE_O_threshold_1ppm_H2O_eV": round_n(kt * (1e-6_f64).ln() - corr_o, 4),
        "dE_O_threshold_100ppm_H2O_eV": round_n(kt * (1e-4_f64).ln() - corr_o, 4),
        "dE_O_threshold_1pct_H2O_eV": round_n(kt * (1e-2_f64).ln() - corr_o, 4),
    });

    println!("=== 1073.15 K (800 C) Thermal Corrections (eV) ===");
    for (k, v) in corrections.as_object().unwrap() {
        println!("  {k}: {:+.4}", v.as_f64().unwrap_or(0.0));
    }

    let mut out_obj = Map::new();
    out_obj.insert("corrections_1073k".into(), corrections);

    if let Some(sp) = stress_path.filter(|p| p.is_file()) {
        let raw: Map<String, Value> =
            serde_json::from_str(&fs::read_to_string(&sp).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let mut rows: Vec<Value> = Vec::new();
        let mut tier_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut c_sub_artifacts = 0usize;

        for (comp, rec) in raw {
            if rec.get("error").is_some() {
                continue;
            }
            let Some(deo_min) = rec.get("de_o_vs_h2o_ev").and_then(Value::as_f64) else {
                continue;
            };
            let deo_avg = rec.get("de_o_mean_ev").and_then(Value::as_f64).unwrap_or(deo_min);
            let (tier, r_crit) = classify_ox_1073k(deo_min);
            *tier_counts.entry(tier.to_owned()).or_insert(0) += 1;
            let c_sub = rec.get("de_c_sub_minus_surf_ev").and_then(Value::as_f64).unwrap_or(0.0);
            if c_sub > 2.5 {
                c_sub_artifacts += 1;
            }
            let dgc_gr = rec["de_c_mean_ev"].as_f64().unwrap_or(0.0) + corr_c;
            let dgh_05 = rec["de_h_mean_ev"].as_f64().unwrap_or(0.0) + corr_h - 0.5 * kt * (0.5_f64).ln();
            let dgo_100ppm = deo_min + corr_o - kt * (1e-4_f64).ln();
            let dgo_1pct = deo_min + corr_o - kt * (1e-2_f64).ln();

            let mut enriched = rec.as_object().cloned().unwrap_or_default();
            enriched.entry("composition".to_owned()).or_insert_with(|| json!(comp));
            enriched.insert("de_o_mean_ev".into(), json!(deo_avg));
            enriched.insert("c_sub_artifact".into(), json!(c_sub > 2.5));
            enriched.insert("dg_c_vs_gr_1073k_ev".into(), json!(round_n(dgc_gr, 3)));
            enriched.insert("dg_h_0p5bar_1073k_ev".into(), json!(round_n(dgh_05, 3)));
            enriched.insert("dg_o_100ppm_1073k_ev".into(), json!(round_n(dgo_100ppm, 3)));
            enriched.insert("dg_o_1pct_1073k_ev".into(), json!(round_n(dgo_1pct, 3)));
            enriched.insert("crit_h2o_h2_ratio_1073k".into(), json!(r_crit));
            enriched.insert("ox_tier_1073k".into(), json!(tier));
            rows.push(Value::Object(enriched));
        }

        println!(
            "\n=== Stress-Test 1073 K Summary ({} valid alloys, {c_sub_artifacts} C_sub steric artifacts) ===",
            rows.len()
        );
        for (t, c) in &tier_counts {
            println!("  {t:<26}: {c}");
        }

        rows.sort_by(|a, b| {
            let oa = a["de_o_vs_h2o_ev"].as_f64().unwrap_or(-99.0);
            let ob = b["de_o_vs_h2o_ev"].as_f64().unwrap_or(-99.0);
            ob.total_cmp(&oa).then_with(|| {
                let ea = a["ea_mean_ev"].as_f64().unwrap_or(99.0);
                let eb = b["ea_mean_ev"].as_f64().unwrap_or(99.0);
                ea.total_cmp(&eb)
            })
        });

        println!("\n=== Top {top_n} Most Oxidation-Resistant (4-site worst dE_O at 1073 K) ===");
        println!(
            "{:<20} | {:<3} | {:<10} | {:<11} | {:>10} | {:>6} | {:>6} | Tier",
            "Alloy", "Ph", "Ea_m±sd", "dEO_min/avg", "(H2O/H2)*", "dGC_gr", "dGH"
        );
        println!("{}", "-".repeat(105));
        for r in rows.iter().take(top_n) {
            let ph = if r["preferred_phase"].as_str() == Some("bcc110") { "BCC" } else { "FCC" };
            println!(
                "{:<20} | {:<3} | {:4.2}±{:4.2} | {:+5.2}/{:+5.2} | {:>10} | {:+6.2} | {:+6.2} | {}",
                r["composition"].as_str().unwrap_or(""),
                ph,
                r["ea_mean_ev"].as_f64().unwrap_or(0.0),
                r["ea_std_ev"].as_f64().unwrap_or(0.0),
                r["de_o_vs_h2o_ev"].as_f64().unwrap_or(0.0),
                r["de_o_mean_ev"].as_f64().unwrap_or(0.0),
                fmt_ratio(r["crit_h2o_h2_ratio_1073k"].as_f64().unwrap_or(0.0)),
                r["dg_c_vs_gr_1073k_ev"].as_f64().unwrap_or(0.0),
                r["dg_h_0p5bar_1073k_ev"].as_f64().unwrap_or(0.0),
                r["ox_tier_1073k"].as_str().unwrap_or(""),
            );
        }
        let mut by_comp = Map::new();
        for r in rows {
            if let Some(c) = r["composition"].as_str().map(str::to_owned) {
                by_comp.insert(c, r);
            }
        }
        out_obj.insert("stress_1073k".into(), Value::Object(by_comp));
        out_obj.insert("tier_counts_1073k".into(), json!(tier_counts));
    }

    if let Some(out) = out_path {
        write_atomic_json(&out, &Value::Object(out_obj))?;
        println!("\nWrote {}", out.display());
    }
    Ok(())
}

// ============================================================================
// 5. fit-spin-calibration (replaces scripts/fit_spin_calibration.py)
// ============================================================================
struct AdsSummary {
    flags: String,
    all_conv: bool,
    mag: Option<f64>,
    absmag: Option<f64>,
    de_c: Option<f64>,
    de_h: Option<f64>,
    de_o: Option<f64>,
    ea_bep: Option<f64>,
}

fn compute_ads_suite(
    base_dir: &Path,
    prefix: &str,
    refs: &BTreeMap<&str, f64>,
    fname: &str,
    suffix_tag: &str,
) -> Option<AdsSummary> {
    let load = |ad: &str| parse_pw_out(&base_dir.join(format!("{prefix}{ad}{suffix_tag}")).join(fname));
    let sl = load("")?;
    let e_sl = sl.e_ev?;
    let mut flags = String::new();
    flags.push(if sl.conv { 'C' } else { 'R' });
    let mut de_c = None;
    let mut de_h = None;
    let mut de_o = None;
    let mut e_h_ads = None;
    let mut e_ch3_ads = None;
    for ad in ["__C", "__H", "__CH3", "__O"] {
        match load(ad) {
            None => flags.push('-'),
            Some(r) => {
                flags.push(if r.conv { 'C' } else { 'R' });
                if let Some(er) = r.e_ev {
                    match ad {
                        "__C" => de_c = Some(er - e_sl - refs["C"]),
                        "__H" => {
                            de_h = Some(er - e_sl - 0.5 * refs["H2"]);
                            e_h_ads = Some(er - e_sl);
                        }
                        "__CH3" => e_ch3_ads = Some(er - e_sl),
                        "__O" => de_o = Some(er - e_sl - refs["O"]),
                        _ => {}
                    }
                }
            }
        }
    }
    let ea_bep = e_ch3_ads.zip(e_h_ads).map(|(c3, h)| {
        let drxn = c3 + h - refs["CH4"];
        (0.87 + 0.75 * drxn).max(drxn.max(0.05))
    });
    let all_conv = flags.chars().all(|c| c == 'C' || c == '-');
    Some(AdsSummary {
        flags,
        all_conv,
        mag: sl.mag,
        absmag: sl.absmag,
        de_c,
        de_h,
        de_o,
        ea_bep,
    })
}

fn ols_fit(xs: &[f64], ys: &[f64]) -> Option<Value> {
    let n = xs.len();
    if n < 3 || ys.len() != n {
        return None;
    }
    let nf = n as f64;
    let mx = xs.iter().sum::<f64>() / nf;
    let my = ys.iter().sum::<f64>() / nf;
    let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
    let sxy: f64 = xs.iter().zip(ys.iter()).map(|(x, y)| (x - mx) * (y - my)).sum();
    let slope = if sxx > 1e-12 { sxy / sxx } else { 0.0 };
    let intercept = my - slope * mx;
    let ss_res: f64 = xs
        .iter()
        .zip(ys.iter())
        .map(|(x, y)| (y - (intercept + slope * x)).powi(2))
        .sum();
    let ss_tot: f64 = ys.iter().map(|y| (y - my).powi(2)).sum();
    let r2 = if ss_tot > 0.0 { 1.0 - ss_res / ss_tot } else { 0.0 };
    let rmse = (ss_res / nf).sqrt();
    Some(json!({
        "intercept": intercept,
        "slope": slope,
        "r2": r2,
        "rmse": rmse,
        "n": n,
    }))
}

fn cmd_fit_spin_calibration(args: &[String]) -> Result<(), String> {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    let mut work_dir = PathBuf::from(home).join("hydrogen-work");
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--work-dir" => { work_dir = PathBuf::from(args.get(i + 1).ok_or("missing --work-dir")?); i += 2; }
            "--out" => { out_path = Some(PathBuf::from(args.get(i + 1).ok_or("missing --out")?)); i += 2; }
            other => return Err(format!("unknown option for fit-spin-calibration: {other}")),
        }
    }
    let h2 = parse_pw_out(&work_dir.join("dft_50ry_221/ref_H2/pw.out"))
        .and_then(|p| p.e_ev)
        .unwrap_or(REF_H2_EV_50RY);
    let gr = parse_pw_out(&work_dir.join("dft_50ry_221/ref_graphene/pw.out"))
        .and_then(|p| p.e_ev)
        .map(|e| e / 32.0)
        .unwrap_or(-250.9370);
    let ch4 = parse_pw_out(&work_dir.join("dft_bcc_reality_50ry/ref_CH4/pw.out"))
        .and_then(|p| p.e_ev)
        .unwrap_or(-315.7019);
    let h2o = parse_pw_out(&work_dir.join("dft_calib_v3_50ry/ref_H2O/pw.out"))
        .and_then(|p| p.e_ev)
        .unwrap_or(REF_H2O_EV_50RY);
    let mut refs = BTreeMap::new();
    refs.insert("H2", h2);
    refs.insert("C", gr);
    refs.insert("CH4", ch4);
    refs.insert("H2O", h2o);
    refs.insert("O", h2o - h2);

    let suites = [
        "dft_bcc_reality_50ry",
        "dft_calib_v3_50ry",
        "dft_calib_v4_50ry",
        "dft_frontier_50ry",
        "dft_cofenire_50ry",
        "dft_puremetals_50ry",
        "dft_survivors_50ry",
    ];
    let ns1_clone_dir = work_dir.join("dft_baselines_50ry");
    let mut rows = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();

    println!(
        "{:<20} | {:<20} | {:<5} | {:>5} | {:>5} | {:>5} | {:>5} | {:>5} | {:>6} | {:>6} | {:>6} | {:>6}",
        "Suite", "System", "Flg", "|mag|", "absm", "Ea_c", "Ea_1", "Ea_2", "dSpin", "dBase", "dTot", "dEO_2"
    );
    println!("{}", "-".repeat(124));

    for sname in suites {
        let sdir = work_dir.join(sname);
        let mpath = sdir.join("meta.json");
        if !mpath.is_file() {
            continue;
        }
        let meta: Map<String, Value> =
            serde_json::from_str(&fs::read_to_string(&mpath).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        for (sys_name, m) in meta {
            if !m.is_object() {
                continue;
            }
            let r2 = compute_ads_suite(&sdir, &sys_name, &refs, "pw.out", "");
            let mut r1 = compute_ads_suite(&sdir, &sys_name, &refs, "pw_warm.out", "");
            if r1.is_none() && ns1_clone_dir.is_dir() {
                r1 = compute_ads_suite(&ns1_clone_dir, &sys_name, &refs, "pw.out", "_ns1");
            }
            if r2.is_none() && r1.is_none() {
                continue;
            }
            let ea_c = m.get("ea_cons")
                .or_else(|| m.get("e_act_cons_ev"))
                .or_else(|| m.get("ea_esen_cons"))
                .and_then(Value::as_f64);
            let is_mag = r2.as_ref().and_then(|x| x.mag).is_some();
            let (ea_1, ea_2, mag, absm, deo_2, flg, conv_ok) = if is_mag {
                let x2 = r2.as_ref().unwrap();
                (
                    r1.as_ref().and_then(|x| x.ea_bep),
                    x2.ea_bep,
                    x2.mag.unwrap_or(0.0).abs(),
                    x2.absmag.unwrap_or(0.0),
                    x2.de_o,
                    x2.flags.clone(),
                    x2.all_conv,
                )
            } else {
                let x = r2.as_ref().or(r1.as_ref()).unwrap();
                (x.ea_bep, None, 0.0, 0.0, x.de_o, x.flags.clone(), x.all_conv)
            };
            let dspin = ea_2.zip(ea_1).map(|(a, b)| a - b);
            let dbase = ea_1.zip(ea_c).map(|(a, b)| a - b);
            let dtot = ea_2.or(ea_1).zip(ea_c).map(|(a, b)| a - b);

            let fmt_opt = |v: Option<f64>, w: usize, signed: bool| match v {
                None => format!("{:>w$}", "-"),
                Some(x) if signed => format!("{x:+w$.2}"),
                Some(x) => format!("{x:w$.2}"),
            };
            let short_sys: String = sys_name.chars().take(20).collect();
            println!(
                "{:<20} | {:<20} | {:<5} | {:>5.2} | {:>5.2} | {} | {} | {} | {} | {} | {} | {}",
                sname,
                short_sys,
                flg,
                mag,
                absm,
                fmt_opt(ea_c, 5, false),
                fmt_opt(ea_1, 5, false),
                fmt_opt(ea_2, 5, false),
                fmt_opt(dspin, 6, true),
                fmt_opt(dbase, 6, true),
                fmt_opt(dtot, 6, true),
                fmt_opt(deo_2, 6, true),
            );
            if let Some(dt) = dtot {
                if conv_ok && dt.abs() < 2.0 && !sys_name.contains("MAXPhase") && !sys_name.contains("SAC") {
                    xs.push(mag);
                    ys.push(dt);
                }
            }
            rows.push(json!({
                "suite": sname,
                "system": sys_name,
                "flags": flg,
                "all_conv": conv_ok,
                "r1_conv": r1.as_ref().is_some_and(|x| x.all_conv),
                "is_mag": is_mag,
                "abs_mag": mag,
                "absmag": absm,
                "ea_cons": ea_c,
                "ea_ns1": ea_1,
                "ea_ns2": ea_2,
                "dspin": dspin,
                "dbase": dbase,
                "dtot": dtot,
                "de_c_ns2": r2.as_ref().and_then(|x| x.de_c),
                "de_h_ns2": r2.as_ref().and_then(|x| x.de_h),
                "de_o_ns2": deo_2,
                "de_c_ns1": r1.as_ref().and_then(|x| x.de_c),
                "de_h_ns1": r1.as_ref().and_then(|x| x.de_h),
                "de_o_ns1": r1.as_ref().and_then(|x| x.de_o),
            }));
        }
    }

    let fit = ols_fit(&xs, &ys);
    if let Some(ref f) = fit {
        println!(
            "\nOLS (converged metallic/alloy/rocksalt, n={}): dE_act = {:+.3} + {:+.4} * |mag| (R^2={:.3}, RMSE={:.3} eV)",
            f["n"],
            f["intercept"].as_f64().unwrap_or(0.0),
            f["slope"].as_f64().unwrap_or(0.0),
            f["r2"].as_f64().unwrap_or(0.0),
            f["rmse"].as_f64().unwrap_or(0.0),
        );
    }
    if let Some(out) = out_path {
        write_atomic_json(&out, &json!({ "refs": refs, "rows": rows, "ols_dtot": fit }))?;
        println!("Wrote {}", out.display());
    }
    Ok(())
}

// ============================================================================
// 6. mega-sweep (replaces scripts/mega_sweep.py)
// ============================================================================
fn canon_key(row: &Value) -> String {
    let cls = row["material_class"].as_str().unwrap_or("");
    let comp = row["composition"].as_str().unwrap_or("");
    let mut parts: Vec<&str> = comp.split('-').filter(|p| !p.is_empty()).collect();
    parts.sort_unstable();
    let joined = if parts.is_empty() {
        comp.to_owned()
    } else {
        parts.join("-")
    };
    format!("{cls}::{joined}")
}

fn log_line(log_path: &Path, msg: &str) {
    let line = format!("[{}] {msg}", now_utc_iso());
    println!("{line}");
    if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(f, "{line}");
    }
}

fn cmd_mega_sweep(args: &[String]) -> Result<(), String> {
    let mut binary = "./target/release/hydrogen".to_owned();
    let mut out_dir: Option<PathBuf> = None;
    let mut start_seed: u64 = 1001;
    let mut num_chunks: u64 = 16;
    let mut samples_per_class: u64 = 25_000_000;
    let mut top_k: usize = 1000;
    let mut export_slabs: usize = 48;

    let mut i = 0;
    while i < args.len() {
        let k = args[i].as_str();
        let next = || args.get(i + 1).cloned().ok_or_else(|| format!("missing value for {k}"));
        match k {
            "--binary" => { binary = next()?; i += 2; }
            "--out-dir" => { out_dir = Some(PathBuf::from(next()?)); i += 2; }
            "--start-seed" => { start_seed = next()?.parse().map_err(|_| "bad --start-seed")?; i += 2; }
            "--num-chunks" => { num_chunks = next()?.parse().map_err(|_| "bad --num-chunks")?; i += 2; }
            "--samples-per-class" => { samples_per_class = next()?.parse().map_err(|_| "bad --samples-per-class")?; i += 2; }
            "--top-k" => { top_k = next()?.parse().map_err(|_| "bad --top-k")?; i += 2; }
            "--export-slabs" => { export_slabs = next()?.parse().map_err(|_| "bad --export-slabs")?; i += 2; }
            other => return Err(format!("unknown option for mega-sweep: {other}")),
        }
    }
    let out_dir = out_dir.ok_or("missing --out-dir")?;
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let log_path = out_dir.join("progress.log");
    log_line(
        &log_path,
        &format!(
            "MEGA_SWEEP START (Rust): chunks={num_chunks} seeds={start_seed}..{} samples/class={samples_per_class} top_k={top_k}",
            start_seed + num_chunks.saturating_sub(1)
        ),
    );

    let master_path = out_dir.join("master_leaderboard.json");
    let summary_path = out_dir.join("master_summary.json");

    for idx in 0..num_chunks {
        let seed = start_seed + idx;
        let explore_frac = if seed % 2 == 1 { "1.0" } else { "0.5" };
        let seed_dir = out_dir.join(format!("seed_{seed}"));
        let ok_marker = seed_dir.join("CHUNK_OK");
        if ok_marker.is_file() {
            log_line(&log_path, &format!("Seed {seed}: already has CHUNK_OK, skipping."));
            continue;
        }
        if seed_dir.exists() {
            fs::remove_dir_all(&seed_dir).map_err(|e| e.to_string())?;
        }
        fs::create_dir_all(&seed_dir).map_err(|e| e.to_string())?;

        let seen_keys_path = out_dir.join("seen_keys.txt");
        let mut cmd = Command::new(&binary);
        cmd.args([
            "--campaign",
            "full_14class",
            "--results-dir",
            &seed_dir.to_string_lossy(),
            "--samples-per-class",
            &samples_per_class.to_string(),
            "--top-k",
            &top_k.to_string(),
        ])
        .env("HYDROGEN_SEED", seed.to_string())
        .env("HYDROGEN_EXPLORE_FRACTION", explore_frac)
        .env("HYDROGEN_DFT_MAX_STRUCTURES", "0")
        .env("HYDROGEN_EXPORT_SLABS", export_slabs.to_string());

        if master_path.is_file() {
            if let Ok(rows_m) = serde_json::from_str::<Vec<Value>>(&fs::read_to_string(&master_path).unwrap_or_default()) {
                let keys: BTreeSet<String> = rows_m.iter().map(canon_key).collect();
                let joined = keys.into_iter().collect::<Vec<_>>().join("\n") + "\n";
                fs::write(&seen_keys_path, joined).map_err(|e| e.to_string())?;
                cmd.env("HYDROGEN_SEEN_KEYS_FILE", &seen_keys_path);
            }
        }

        let t0 = Instant::now();
        log_line(&log_path, &format!("Seed {seed} ({}/{num_chunks}): launching explore={explore_frac}", idx + 1));
        let fout = fs::File::create(seed_dir.join("stdout.json")).map_err(|e| e.to_string())?;
        let ferr = fs::File::create(seed_dir.join("stderr.log")).map_err(|e| e.to_string())?;
        let status = cmd
            .stdout(Stdio::from(fout))
            .stderr(Stdio::from(ferr))
            .status()
            .map_err(|e| format!("failed to spawn {binary}: {e}"))?;
        let dt = t0.elapsed().as_secs_f64();
        if !status.success() {
            log_line(&log_path, &format!("Seed {seed}: FAILED status={status} after {dt:.1}s"));
            let _ = fs::write(seed_dir.join("CHUNK_FAIL"), format!("{status}\n"));
            continue;
        }

        // Audit & merge into master_leaderboard.json
        let lb: Vec<Value> = serde_json::from_str(
            &fs::read_to_string(seed_dir.join("evidence/cross_class_leaderboard.json"))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let ps: Value = serde_json::from_str(
            &fs::read_to_string(seed_dir.join("pipeline_state.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let res: Value = serde_json::from_str(
            &fs::read_to_string(seed_dir.join("evidence/experimental_residuals.json"))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        let mut warnings = Vec::new();
        if !res["phase0_controls"]["passed"].as_bool().unwrap_or(false) {
            warnings.push("PHASE0_FAIL".to_owned());
        }
        let conv = ps["phase2"]["best_conversion"].as_f64().unwrap_or(0.0);
        if !conv.is_finite() || conv < 0.50 {
            warnings.push(format!("LOW_CANTERA_CONV: {conv}"));
        }

        let mut master: BTreeMap<String, Value> = BTreeMap::new();
        if master_path.is_file() {
            let prev: Vec<Value> = serde_json::from_str(&fs::read_to_string(&master_path).unwrap_or_default())
                .unwrap_or_default();
            for r in prev {
                master.insert(canon_key(&r), r);
            }
        }
        let mut new_unique = 0usize;
        let mut improved = 0usize;
        for mut r in lb.clone() {
            if let Some(o) = r.as_object_mut() {
                o.insert("source_seed".into(), json!(seed));
            }
            let k = canon_key(&r);
            let eff = r["e_act_eff_ev"].as_f64().or_else(|| r["e_act_ev"].as_f64()).unwrap_or(99.0);
            if let Some(prev) = master.get(&k) {
                let peff = prev["e_act_eff_ev"].as_f64().or_else(|| prev["e_act_ev"].as_f64()).unwrap_or(99.0);
                if eff.is_finite() && (!peff.is_finite() || eff < peff) {
                    if peff.is_finite() && (peff - eff) >= 0.02 {
                        improved += 1;
                    }
                    master.insert(k, r);
                }
            } else {
                master.insert(k, r);
                new_unique += 1;
            }
        }
        let mut ranked: Vec<Value> = master.into_values().collect();
        ranked.sort_by(|a, b| {
            let ea = a["e_act_eff_ev"].as_f64().or_else(|| a["e_act_ev"].as_f64()).unwrap_or(99.0);
            let eb = b["e_act_eff_ev"].as_f64().or_else(|| b["e_act_ev"].as_f64()).unwrap_or(99.0);
            ea.total_cmp(&eb)
        });
        for (rank_i, r) in ranked.iter_mut().enumerate() {
            if let Some(o) = r.as_object_mut() {
                o.insert("master_rank".into(), json!(rank_i + 1));
            }
        }
        write_atomic_json(&master_path, &Value::Array(ranked.clone()))?;

        let mut summary: Value = if summary_path.is_file() {
            serde_json::from_str(&fs::read_to_string(&summary_path).unwrap_or_default())
                .unwrap_or_else(|_| json!({"chunks": []}))
        } else {
            json!({"chunks": []})
        };
        if let Some(arr) = summary["chunks"].as_array_mut() {
            arr.retain(|c| c["seed"].as_u64() != Some(seed));
            arr.push(json!({
                "seed": seed,
                "finished_utc": now_utc_iso(),
                "rows": lb.len(),
                "evaluated": ps["phase1"]["total_evaluated"].as_u64().unwrap_or(0),
                "phase1_s": round_n(ps["phase1"]["elapsed_s"].as_f64().unwrap_or(0.0), 2),
                "phase2_conv": conv,
                "new_unique": new_unique,
                "improved": improved,
                "warnings": warnings,
            }));
        }
        summary["total_unique_candidates"] = json!(ranked.len());
        write_atomic_json(&summary_path, &summary)?;
        fs::write(&ok_marker, now_utc_iso() + "\n").map_err(|e| e.to_string())?;
        log_line(
            &log_path,
            &format!("Seed {seed}: OK in {dt:.1}s | +{new_unique} unique ({improved} improved), master={}", ranked.len()),
        );
    }

    fs::write(out_dir.join("MEGA_DONE"), now_utc_iso() + "\n").map_err(|e| e.to_string())?;
    log_line(&log_path, "MEGA_SWEEP COMPLETE.");
    Ok(())
}
