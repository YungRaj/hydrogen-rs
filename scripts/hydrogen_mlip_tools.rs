//! Pure-Rust ONNX MLIP benchmarking, stoichiometry optimization, 4e- CHE ORR screening,
//! Stage-2 reality stress testing, pre-carburization deep checks, CI-NEB BEP validation,
//! multi-checkpoint triangulation, and 50 Ry QE DFT suite export (`hydrogen_mlip_tools`).
//!
//! Replaces all 8 legacy Python FAIRChem/ASE scripts (`solid_alloy_benchmark.py`,
//! `stoichiometry_opt.py`, `orr_che_screener.py`, `reality_stress_test.py`,
//! `finalist_deep_check.py`, `neb_bep_check.py`, `dft_benchmark_suite.py`,
//! `triangulate_frontier.py`) with 100% pure Rust using `hydrogen::screening::esen_ort`,
//! `relaxation`, `mlip_neb`, `structure_builders`, `synthesizability`, `fc_cathode_screener`,
//! and `validation::qe_workflows`.

use hydrogen::screening::esen_ort::{evaluate_esen_onnx_batch, MlipError};
use hydrogen::screening::mlip_neb::run_ci_neb_detailed_onnx;
use hydrogen::screening::relaxation::{relax_structures_onnx_batch, RelaxationConfig};
use hydrogen::screening::structure_builders::{
    add_adsorbate_hollow, add_adsorbate_on_top, add_oh_adsorbate_on_top,
    add_ooh_adsorbate_on_top, build_bcc110_slab, build_fcc111_slab, build_gas_molecule,
    build_native_metal_slab, build_pristine_graphene, build_sac_graphene, default_magmom,
    lattice_constant_a, Atom, Structure,
};
use hydrogen::screening::synthesizability::evaluate_candidate_synthesizability;
use hydrogen::validation::qe_workflows::{atomic_mass_amu, render_pw_input, QEConfig};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const KB_EV_K: f64 = 8.617333262e-5;

fn usage() {
    eprintln!(
        "Usage: hydrogen_mlip_tools <subcommand> [options]\n\n\
         Subcommands (require --features mlip-ort or mlip-ort-cuda for live ONNX inference):\n\
           solid-alloy-benchmark  16-system peer-reviewed solid-alloy ROC-AUC & Spearman rho benchmark\n\
           stoichiometry-opt      Non-equiatomic 3x3x4 FCC stoichiometry optimization + Miedema + 1073 K\n\
           orr-che                18-cathode 4e- CHE ORR (Pt-skin, SAC, DAC) + Pourbaix + QE export\n\
           reality-stress         Stage-2 3x3x4 BCC vs FCC, disorder, 4-site O*, subsurface C*, segregation\n\
           finalist-deep-check    Clean vs pre-carburized 3x3x4 CH3*+H* & 4-site O* check\n\
           neb-bep-check          7-image Climbing-Image NEB (CH4* -> CH3* + H*) vs BEP + QE IS/TS/FS export\n\
           dft-benchmark          Relax 2x2x3 slabs + C*/H*/CH3*/O* & export 50 Ry QE 2-step spin suite\n\
           triangulate            Score exported slabs across 1+ ONNX checkpoints & flag high-disagreement"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        usage();
        return;
    }
    let res = match args[0].as_str() {
        "solid-alloy-benchmark" => cmd_solid_alloy_benchmark(&args[1..]),
        "stoichiometry-opt" => cmd_stoichiometry_opt(&args[1..]),
        "orr-che" => cmd_orr_che(&args[1..]),
        "reality-stress" => cmd_reality_stress(&args[1..]),
        "finalist-deep-check" => cmd_finalist_deep_check(&args[1..]),
        "neb-bep-check" => cmd_neb_bep_check(&args[1..]),
        "dft-benchmark" => cmd_dft_benchmark(&args[1..]),
        "triangulate" => cmd_triangulate(&args[1..]),
        other => Err(format!("unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}

fn round_n(v: f64, d: i32) -> f64 {
    let f = 10_f64.powi(d);
    (v * f).round() / f
}

fn write_atomic_json(path: &Path, val: &Value) -> Result<(), String> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
    }
    let tmp = path.with_extension("tmp");
    let text = serde_json::to_string_pretty(val).map_err(|e| e.to_string())? + "\n";
    fs::write(&tmp, text).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(())
}

/// Deterministic splitmix64 PRNG (zero external `rand` crate needed).
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e3779b97f4a7c15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn resolve_onnx(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("ONNX checkpoint not found: {}", p.display()));
    }
    if let Ok(env_p) = std::env::var("HYDROGEN_ESEN_ONNX") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Ok(p);
        }
    }
    for cand in ["models/esen_sm_batched.onnx", "models/esen_sm.onnx"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err("No ONNX model found (pass --onnx PATH or set HYDROGEN_ESEN_ONNX)".to_owned())
}

struct GasRefs {
    e_c_gr: f64,
    e_h2: f64,
    e_ch4: f64,
    e_h2o: f64,
    e_o: f64,
}

fn eval_gas_refs(onnx: &Path, model_name: &str) -> Result<GasRefs, String> {
    let gr = build_pristine_graphene(4, 4, 15.0);
    let h2 = build_gas_molecule("H2", 15.0);
    let ch4 = build_gas_molecule("CH4", 15.0);
    let h2o = build_gas_molecule("H2O", 15.0);
    let evs = evaluate_esen_onnx_batch(onnx, &[&gr, &h2, &ch4, &h2o], model_name)
        .map_err(|e| format!("gas ref eval failed: {e}"))?;
    let e_c_gr = evs[0].total_energy_ev / (gr.atoms.len() as f64);
    let e_h2 = evs[1].total_energy_ev;
    let e_ch4 = evs[2].total_energy_ev;
    let e_h2o = evs[3].total_energy_ev;
    Ok(GasRefs {
        e_c_gr,
        e_h2,
        e_ch4,
        e_h2o,
        e_o: e_h2o - e_h2,
    })
}

fn relax_one(onnx: &Path, st: &Structure, model_name: &str, steps: usize, fmax: f64) -> Result<(Structure, f64), String> {
    if steps == 0 {
        let evs = evaluate_esen_onnx_batch(onnx, &[st], model_name).map_err(|e| e.to_string())?;
        return Ok((st.clone(), evs[0].total_energy_ev));
    }
    let cfg = RelaxationConfig {
        max_steps: steps,
        fmax_ev_a: fmax,
        ..RelaxationConfig::default()
    };
    let mut out = relax_structures_onnx_batch(onnx, &[st], model_name, &[cfg]);
    let r = out.remove(0).map_err(|e: MlipError| e.to_string())?;
    Ok((r.structure, r.final_energy_ev))
}

fn bep_ch4_ea(drxn: f64) -> f64 {
    (0.87 + 0.75 * drxn).max(drxn.max(0.05))
}

fn dmu_std_1073k(sp: &str) -> f64 {
    match sp {
        "H2" => 0.273 + 0.321 - 1.870,
        "H2O" => 0.568 + 0.399 - 2.623,
        "graphene_C" => 0.165 + 0.125 - 0.302,
        _ => 0.0,
    }
}

fn classify_ox_1073k(de_o_ev: f64) -> (&'static str, f64) {
    let corr = -0.203 + dmu_std_1073k("H2") - dmu_std_1073k("H2O");
    let ratio = ((de_o_ev + corr) / (KB_EV_K * 1073.15)).exp();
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

fn dg_c_gr_1073k(de_c: f64) -> f64 {
    de_c + (-0.168 - dmu_std_1073k("graphene_C"))
}

fn dg_h_0p5bar_1073k(de_h: f64) -> f64 {
    de_h + (0.133 - 0.5 * dmu_std_1073k("H2")) - 0.5 * KB_EV_K * 1073.15 * (0.5_f64).ln()
}

fn vegard_dnn(elems: &[&str]) -> f64 {
    let sum: f64 = elems
        .iter()
        .map(|e| {
            let (a, lat) = lattice_constant_a(e).unwrap_or((3.52, "fcc"));
            match lat {
                "bcc" => a * (3.0_f64).sqrt() / 2.0,
                "hcp" => a,
                _ => a / (2.0_f64).sqrt(),
            }
        })
        .sum();
    sum / (elems.len().max(1) as f64)
}

fn build_alloy_slab_sized(
    elems: &[&str],
    phase: &str,
    nx: usize,
    ny: usize,
    nlayers: usize,
    rng: &mut Rng64,
) -> Structure {
    let mut sl = if elems.len() == 1 && phase == "hcp0001" {
        build_native_metal_slab(elems[0], nx, ny, nlayers, 12.0).unwrap()
    } else if elems.len() == 1 && phase == "bcc110" {
        build_bcc110_slab(elems[0], nx, ny, nlayers, 12.0).unwrap()
    } else if elems.len() == 1 {
        build_fcc111_slab(elems[0], nx, ny, nlayers, 12.0).unwrap()
    } else {
        let mut base = if phase == "bcc110" {
            build_bcc110_slab("Fe", nx, ny, nlayers, 12.0).unwrap()
        } else {
            build_fcc111_slab("Ni", nx, ny, nlayers, 12.0).unwrap()
        };
        let target_dnn = vegard_dnn(elems);
        let ref_dnn = if phase == "bcc110" { 2.866 * 3.0_f64.sqrt() / 2.0 } else { 3.524 / 2.0_f64.sqrt() };
        let scale = target_dnn / ref_dnn;
        for d in 0..2 {
            for c in 0..3 {
                base.cell[d][c] *= scale;
            }
        }
        for a in &mut base.atoms {
            a.position[0] *= scale;
            a.position[1] *= scale;
            a.position[2] *= scale;
        }
        let mut syms: Vec<String> = (0..base.atoms.len())
            .map(|i| elems[i % elems.len()].to_owned())
            .collect();
        rng.shuffle(&mut syms);
        for (a, s) in base.atoms.iter_mut().zip(syms) {
            a.symbol = s;
        }
        base
    };
    // Freeze bottom half of layers
    let mut zs: Vec<f64> = sl.atoms.iter().map(|a| a.position[2]).collect();
    zs.sort_by(f64::total_cmp);
    let z_cut = zs[zs.len() / 2 - 1] + 0.15;
    for a in &mut sl.atoms {
        a.fixed = a.position[2] <= z_cut;
    }
    sl
}

fn build_stoich_slab_3x3x4(counts: &[(&str, usize)], rng: &mut Rng64) -> Structure {
    let mut syms: Vec<&str> = Vec::new();
    for &(el, c) in counts {
        for _ in 0..c {
            syms.push(el);
        }
    }
    let target_dnn = vegard_dnn(&syms);
    let scale = target_dnn / (3.524 / 2.0_f64.sqrt());
    let mut sl = build_fcc111_slab("Ni", 3, 3, 4, 12.0).unwrap();
    for d in 0..2 {
        for c in 0..3 {
            sl.cell[d][c] *= scale;
        }
    }
    for a in &mut sl.atoms {
        a.position[0] *= scale;
        a.position[1] *= scale;
        a.position[2] *= scale;
    }
    rng.shuffle(&mut syms);
    for (a, s) in sl.atoms.iter_mut().zip(syms) {
        a.symbol = s.to_owned();
    }
    let mut zs: Vec<f64> = sl.atoms.iter().map(|a| a.position[2]).collect();
    zs.sort_by(f64::total_cmp);
    let z_cut = zs[zs.len() / 2 - 1] + 0.15;
    for a in &mut sl.atoms {
        a.fixed = a.position[2] <= z_cut;
    }
    sl
}

fn mic_delta_2d(st: &Structure, from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let a0 = st.cell[0];
    let a1 = st.cell[1];
    let mut best = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
    let mut best_d2 = best[0] * best[0] + best[1] * best[1] + best[2] * best[2];
    for si in -1..=1 {
        if !st.pbc[0] && si != 0 { continue; }
        for sj in -1..=1 {
            if !st.pbc[1] && sj != 0 { continue; }
            let dx = (to[0] - from[0]) + (si as f64) * a0[0] + (sj as f64) * a1[0];
            let dy = (to[1] - from[1]) + (si as f64) * a0[1] + (sj as f64) * a1[1];
            let dz = (to[2] - from[2]) + (si as f64) * a0[2] + (sj as f64) * a1[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best = [dx, dy, dz];
            }
        }
    }
    best
}

fn pick_active_top_index(sl: &Structure) -> usize {
    let zmax = sl.atoms.iter().map(|a| a.position[2]).fold(f64::NEG_INFINITY, f64::max);
    let top: Vec<usize> = sl
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.position[2] > zmax - 0.65)
        .map(|(i, _)| i)
        .collect();
    for &i in &top {
        if !matches!(sl.atoms[i].symbol.as_str(), "Cu" | "Ag" | "Au" | "C" | "N" | "O" | "H") {
            return i;
        }
    }
    *top.first().unwrap_or(&0)
}

fn hollow_around(sl: &Structure, anchor_i: usize, h: f64) -> [f64; 3] {
    let p0 = sl.atoms[anchor_i].position;
    let zmax = sl.atoms.iter().map(|a| a.position[2]).fold(f64::NEG_INFINITY, f64::max);
    let mut cands: Vec<(f64, [f64; 3], f64)> = sl
        .atoms
        .iter()
        .enumerate()
        .filter(|&(i, a)| i != anchor_i && a.position[2] > zmax - 1.2)
        .map(|(_, a)| {
            let dv = mic_delta_2d(sl, p0, a.position);
            let d = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
            (d, dv, a.position[2])
        })
        .collect();
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    if cands.len() >= 2 {
        let zloc = p0[2].max(cands[0].2).max(cands[1].2);
        [
            p0[0] + (cands[0].1[0] + cands[1].1[0]) / 3.0,
            p0[1] + (cands[0].1[1] + cands[1].1[1]) / 3.0,
            zloc + h,
        ]
    } else {
        [p0[0], p0[1], p0[2] + h + 0.5]
    }
}

fn add_ads_at_hollow(sl: &Structure, sym: &str, h: f64, anchor_i: usize) -> Structure {
    let mut out = sl.clone();
    for a in &mut out.atoms {
        a.fixed = true;
    }
    out.atoms.push(Atom {
        symbol: sym.to_owned(),
        position: hollow_around(sl, anchor_i, h),
        fixed: false,
        magmom: default_magmom(sym),
    });
    out
}

fn add_ch3_at_anchor(sl: &Structure, anchor_i: usize) -> Structure {
    let mut out = sl.clone();
    for a in &mut out.atoms {
        a.fixed = true;
    }
    let [sx, sy, sz] = sl.atoms[anchor_i].position;
    for (sym, pos) in [
        ("C", [sx, sy, sz + 2.00]),
        ("H", [sx + 1.03, sy, sz + 2.36]),
        ("H", [sx - 0.51, sy + 0.89, sz + 2.36]),
        ("H", [sx - 0.51, sy - 0.89, sz + 2.36]),
    ] {
        out.atoms.push(Atom {
            symbol: sym.to_owned(),
            position: pos,
            fixed: false,
            magmom: default_magmom(sym),
        });
    }
    out
}

fn distinct_o_sites(sl: &Structure, anchor_i: usize, max_sites: usize) -> Vec<usize> {
    let zmax = sl.atoms.iter().map(|a| a.position[2]).fold(f64::NEG_INFINITY, f64::max);
    let top: Vec<usize> = sl
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.position[2] > zmax - 0.65)
        .map(|(i, _)| i)
        .collect();
    let mut sites = vec![anchor_i];
    let mut seen = BTreeSet::new();
    seen.insert(sl.atoms[anchor_i].symbol.clone());
    for &i in &top {
        if sites.len() >= max_sites { break; }
        if !seen.contains(&sl.atoms[i].symbol) && !sites.contains(&i) {
            sites.push(i);
            seen.insert(sl.atoms[i].symbol.clone());
        }
    }
    for &i in &top {
        if sites.len() >= max_sites { break; }
        if !sites.contains(&i) {
            sites.push(i);
        }
    }
    sites
}

fn write_qe_job_dir(
    jdir: &Path,
    st: &Structure,
    pseudo_dir: &Path,
    is_mag: bool,
    kpts: [usize; 3],
    ecutwfc: f64,
) -> Result<&'static str, String> {
    fs::create_dir_all(jdir).map_err(|e| e.to_string())?;
    let mut base_cfg = QEConfig {
        ecutwfc_ry: ecutwfc,
        ecutrho_ry: ecutwfc * 8.0,
        k_points: kpts,
        pseudo_dir: pseudo_dir.to_string_lossy().into_owned(),
        degauss_ry: 0.030,
        ..QEConfig::default()
    };
    if is_mag {
        let mut warm = base_cfg.clone();
        warm.nspin = 1;
        warm.conv_thr = 1.0e-4;
        warm.mixing_beta = 0.10;
        warm.disk_io = Some("low".to_owned());
        fs::write(jdir.join("pw_warm.in"), render_pw_input(st, &warm)).map_err(|e| e.to_string())?;

        base_cfg.nspin = 2;
        base_cfg.conv_thr = 1.0e-5;
        base_cfg.mixing_beta = 0.05;
        base_cfg.disk_io = Some("low".to_owned());
        base_cfg.startingwfc = Some("file".to_owned());
        let spin_in = render_pw_input(st, &base_cfg);
        fs::write(jdir.join("pw_spin.in"), &spin_in).map_err(|e| e.to_string())?;
        fs::write(jdir.join("pw.in"), &spin_in).map_err(|e| e.to_string())?;

        let mut fresh = base_cfg;
        fresh.disk_io = Some("none".to_owned());
        fresh.startingwfc = None;
        fs::write(jdir.join("pw_spin_fresh.in"), render_pw_input(st, &fresh)).map_err(|e| e.to_string())?;
        Ok("mag")
    } else {
        base_cfg.nspin = 1;
        base_cfg.conv_thr = 1.0e-5;
        base_cfg.mixing_beta = 0.10;
        base_cfg.disk_io = Some("none".to_owned());
        fs::write(jdir.join("pw.in"), render_pw_input(st, &base_cfg)).map_err(|e| e.to_string())?;
        Ok("nm")
    }
}

fn has_mag_element(st: &Structure) -> bool {
    st.atoms
        .iter()
        .any(|a| matches!(a.symbol.as_str(), "Fe" | "Co" | "Ni" | "Mn" | "Cr"))
}

// ============================================================================
// 1. solid-alloy-benchmark
// ============================================================================
fn roc_auc_lower_is_active(labels: &[bool], barriers: &[f64]) -> f64 {
    let pos: Vec<f64> = labels.iter().zip(barriers).filter(|(&l, _)| l).map(|(_, &b)| b).collect();
    let neg: Vec<f64> = labels.iter().zip(barriers).filter(|(&l, _)| !l).map(|(_, &b)| b).collect();
    if pos.is_empty() || neg.is_empty() { return 0.5; }
    let mut wins = 0.0;
    for &p in &pos {
        for &n in &neg {
            if p < n { wins += 1.0; } else if (p - n).abs() < 1e-12 { wins += 0.5; }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

fn spearman_rho(xs: &[f64], ys: &[f64]) -> f64 {
    let rank = |v: &[f64]| -> Vec<f64> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0; v.len()];
        for (pos, &i) in idx.iter().enumerate() {
            r[i] = pos as f64;
        }
        r
    };
    let rx = rank(xs);
    let ry = rank(ys);
    let mx = rx.iter().sum::<f64>() / (rx.len() as f64);
    let my = ry.iter().sum::<f64>() / (ry.len() as f64);
    let num: f64 = rx.iter().zip(&ry).map(|(a, b)| (a - mx) * (b - my)).sum();
    let dx: f64 = rx.iter().map(|a| (a - mx).powi(2)).sum();
    let dy: f64 = ry.iter().map(|b| (b - my).powi(2)).sum();
    let den = (dx * dy).sqrt();
    if den > 0.0 { num / den } else { 0.0 }
}

fn cmd_solid_alloy_benchmark(args: &[String]) -> Result<(), String> {
    let mut onnx_opt: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("solid_alloy_benchmark.json");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--onnx" => { onnx_opt = Some(PathBuf::from(args.get(i + 1).ok_or("missing --onnx")?)); i += 2; }
            "--out" => { out_path = PathBuf::from(args.get(i + 1).ok_or("missing --out")?); i += 2; }
            other => return Err(format!("unknown option: {other}")),
        }
    }
    let onnx = resolve_onnx(onnx_opt.as_deref())?;
    let refs = eval_gas_refs(&onnx, "eSen-ONNX")?;
    let systems: &[(&str, &[&str], &str, bool, f64, &str)] = &[
        ("Ru_hcp0001", &["Ru"], "hcp0001", true, 0.85, "Wei & Iglesia (2004)"),
        ("Rh_fcc111", &["Rh"], "fcc111", true, 0.82, "Wei & Iglesia (2004)"),
        ("Ni_fcc111", &["Ni"], "fcc111", true, 0.88, "Bengaard et al. (2002)"),
        ("Co_fcc111", &["Co"], "fcc111", true, 0.90, "Takenaka et al. (2004)"),
        ("Ni-Cu_fcc111", &["Ni", "Cu"], "fcc111", true, 0.92, "Saraswat & Pant (2013)"),
        ("Ni-Fe_fcc111", &["Ni", "Fe"], "fcc111", true, 0.86, "Chesnokov & Chichkan (2009)"),
        ("Fe-Co_bcc110", &["Fe", "Co"], "bcc110", true, 0.90, "Avdeeva et al. (2002)"),
        ("Fe_bcc110", &["Fe"], "bcc110", true, 0.98, "Ermakova & Ermakov (2002)"),
        ("Pt_fcc111", &["Pt"], "fcc111", true, 1.05, "Wei & Iglesia (2004)"),
        ("Pd_fcc111", &["Pd"], "fcc111", true, 1.15, "Abild-Pedersen et al. (2005)"),
        ("Cu_fcc111", &["Cu"], "fcc111", false, 1.75, "Abild-Pedersen et al. (2005)"),
        ("Cu-Au_fcc111", &["Cu", "Au"], "fcc111", false, 1.95, "Coinage inert control"),
        ("Cu-Ag_fcc111", &["Cu", "Ag"], "fcc111", false, 2.05, "Coinage inert control"),
        ("Au_fcc111", &["Au"], "fcc111", false, 2.20, "Abild-Pedersen et al. (2005)"),
        ("Ag-Au_fcc111", &["Ag", "Au"], "fcc111", false, 2.30, "Coinage inert control"),
        ("Ag_fcc111", &["Ag"], "fcc111", false, 2.35, "Abild-Pedersen et al. (2005)"),
    ];
    let mut rng = Rng64::new(42);
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    let mut lit_eas = Vec::new();
    let mut pred_eas = Vec::new();
    println!("{:<16} | {:<6} | {:>5} | {:>6} | {:>6} | {:>6} | {:>6}", "System", "Role", "LitEa", "PredEa", "dEC", "dEH", "dEO");
    println!("{}", "-".repeat(72));
    for &(name, elems, phase, active, lit_ea, reference) in systems {
        let sl0 = build_alloy_slab_sized(elems, phase, 2, 2, 3, &mut rng);
        let (sl, es) = relax_one(&onnx, &sl0, "eSen-ONNX", 20, 0.06)?;
        let anc = pick_active_top_index(&sl);
        let (_, ec) = relax_one(&onnx, &add_ads_at_hollow(&sl, "C", 1.15, anc), "eSen-ONNX", 20, 0.06)?;
        let (_, eh) = relax_one(&onnx, &add_ads_at_hollow(&sl, "H", 1.00, anc), "eSen-ONNX", 20, 0.06)?;
        let (_, ech3) = relax_one(&onnx, &add_ch3_at_anchor(&sl, anc), "eSen-ONNX", 20, 0.06)?;
        let (_, eo) = relax_one(&onnx, &add_ads_at_hollow(&sl, "O", 1.15, anc), "eSen-ONNX", 20, 0.06)?;
        let de_c = ec - es - refs.e_c_gr;
        let de_h = eh - es - 0.5 * refs.e_h2;
        let de_o = eo - es - refs.e_o;
        let ea = bep_ch4_ea((ech3 - es) + (eh - es) - refs.e_ch4);
        labels.push(active);
        lit_eas.push(lit_ea);
        pred_eas.push(ea);
        println!(
            "{:<16} | {:<6} | {:>5.2} | {:>6.3} | {:>+6.2} | {:>+6.2} | {:>+6.2}",
            name, if active { "active" } else { "inert" }, lit_ea, ea, de_c, de_h, de_o
        );
        rows.push(json!({
            "system": name, "elements": elems, "phase": phase, "active": active,
            "lit_ea_ev": lit_ea, "pred_ea_ev": round_n(ea, 4),
            "de_c_ev": round_n(de_c, 4), "de_h_ev": round_n(de_h, 4), "de_o_ev": round_n(de_o, 4),
            "reference": reference,
        }));
    }
    let auc = roc_auc_lower_is_active(&labels, &pred_eas);
    let rho = spearman_rho(&lit_eas, &pred_eas);
    let act_m = labels.iter().zip(&pred_eas).filter(|(&l, _)| l).map(|(_, &e)| e).sum::<f64>()
        / (labels.iter().filter(|&&l| l).count() as f64);
    let in_m = labels.iter().zip(&pred_eas).filter(|(&l, _)| !l).map(|(_, &e)| e).sum::<f64>()
        / (labels.iter().filter(|&&l| !l).count() as f64);
    println!("\nSOLID-ALLOY BENCHMARK (Rust ONNX): ROC-AUC={auc:.4}, Spearman rho={rho:.4}, active={act_m:.3} eV vs inert={in_m:.3} eV (gap={:+.3} eV)", in_m - act_m);
    write_atomic_json(
        &out_path,
        &json!({
            "model": onnx.file_name().and_then(|s| s.to_str()).unwrap_or("onnx"),
            "n_systems": rows.len(),
            "roc_auc": round_n(auc, 4),
            "spearman_rho": round_n(rho, 4),
            "active_mean_ea_ev": round_n(act_m, 4),
            "inert_mean_ea_ev": round_n(in_m, 4),
            "separation_ev": round_n(in_m - act_m, 4),
            "rows": rows,
        }),
    )?;
    println!("Wrote {}", out_path.display());
    Ok(())
}

// ============================================================================
// 2. stoichiometry-opt
// ============================================================================
fn cmd_stoichiometry_opt(args: &[String]) -> Result<(), String> {
    let mut onnx_opt: Option<PathBuf> = None;
    let mut n_orderings: usize = 3;
    let mut out_path = PathBuf::from("stoichiometry_opt.json");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--onnx" => { onnx_opt = Some(PathBuf::from(args.get(i + 1).ok_or("missing --onnx")?)); i += 2; }
            "--n-orderings" => { n_orderings = args.get(i + 1).ok_or("missing --n-orderings")?.parse().map_err(|_| "bad int")?; i += 2; }
            "--out" => { out_path = PathBuf::from(args.get(i + 1).ok_or("missing --out")?); i += 2; }
            other => return Err(format!("unknown option: {other}")),
        }
    }
    let onnx = resolve_onnx(onnx_opt.as_deref())?;
    let refs = eval_gas_refs(&onnx, "eSen-ONNX")?;
    let stoichs: &[(&str, &[(&str, usize)])] = &[
        ("Fe30Co30Ni30Mo10", &[("Fe", 11), ("Co", 11), ("Ni", 10), ("Mo", 4)]),
        ("Fe28Co28Ni28Mo17", &[("Fe", 10), ("Co", 10), ("Ni", 10), ("Mo", 6)]),
        ("Fe25Co25Ni25Mo25", &[("Fe", 9), ("Co", 9), ("Ni", 9), ("Mo", 9)]),
        ("Fe22Co22Ni22Mo33", &[("Fe", 8), ("Co", 8), ("Ni", 8), ("Mo", 12)]),
        ("Fe42Co22Ni20Mo17", &[("Fe", 15), ("Co", 8), ("Ni", 7), ("Mo", 6)]),
        ("Fe36Co14Ni33Mo17", &[("Fe", 13), ("Co", 5), ("Ni", 12), ("Mo", 6)]),
        ("Co44Fe44Cr11", &[("Co", 16), ("Fe", 16), ("Cr", 4)]),
        ("Co42Fe42Cr17", &[("Co", 15), ("Fe", 15), ("Cr", 6)]),
        ("Co33Fe33Cr33", &[("Co", 12), ("Fe", 12), ("Cr", 12)]),
        ("Co44Ni44Cr11", &[("Co", 16), ("Ni", 16), ("Cr", 4)]),
        ("Co42Ni42Cr17", &[("Co", 15), ("Ni", 15), ("Cr", 6)]),
        ("Co33Ni33Cr33", &[("Co", 12), ("Ni", 12), ("Cr", 12)]),
        ("Co30Fe30Ni28Cr11", &[("Co", 11), ("Fe", 11), ("Ni", 10), ("Cr", 4)]),
    ];
    let mut results = Map::new();
    println!("{:<18} | {:>10} | {:>6} | {:>6} | {:>6} | Tier", "Stoichiometry", "Ea_mean±sd", "dEO", "dEC", "dGH");
    println!("{}", "-".repeat(82));
    for &(name, counts) in stoichs {
        let seed: u64 = 101 + name.bytes().enumerate().map(|(i, b)| ((i + 1) as u64) * (b as u64)).sum::<u64>();
        let mut rng = Rng64::new(seed);
        let mut eas = Vec::new();
        let mut decs = Vec::new();
        let mut dehs = Vec::new();
        let mut deo_min = f64::INFINITY;
        for ord in 0..n_orderings.max(1) {
            let sl0 = build_stoich_slab_3x3x4(counts, &mut rng);
            let (sl, es) = relax_one(&onnx, &sl0, "eSen-ONNX", 16, 0.06)?;
            let anc = pick_active_top_index(&sl);
            let (_, ec) = relax_one(&onnx, &add_ads_at_hollow(&sl, "C", 1.15, anc), "eSen-ONNX", 16, 0.06)?;
            let (_, eh) = relax_one(&onnx, &add_ads_at_hollow(&sl, "H", 1.00, anc), "eSen-ONNX", 16, 0.06)?;
            let (_, ech3) = relax_one(&onnx, &add_ch3_at_anchor(&sl, anc), "eSen-ONNX", 16, 0.06)?;
            decs.push(ec - es - refs.e_c_gr);
            dehs.push(eh - es - 0.5 * refs.e_h2);
            eas.push(bep_ch4_ea((ech3 - es) + (eh - es) - refs.e_ch4));
            if ord == 0 {
                for oi in distinct_o_sites(&sl, anc, 4) {
                    let (_, eo) = relax_one(&onnx, &add_ads_at_hollow(&sl, "O", 1.15, oi), "eSen-ONNX", 14, 0.06)?;
                    deo_min = deo_min.min(eo - es - refs.e_o);
                }
            }
        }
        let n = eas.len() as f64;
        let ea_m = eas.iter().sum::<f64>() / n;
        let ea_sd = (eas.iter().map(|x| (x - ea_m).powi(2)).sum::<f64>() / n).sqrt();
        let dc_m = decs.iter().sum::<f64>() / n;
        let dh_m = dehs.iter().sum::<f64>() / n;
        let (tier, r_crit) = classify_ox_1073k(deo_min);
        let elems: Vec<&str> = counts.iter().map(|&(e, _)| e).collect();
        let synth = evaluate_candidate_synthesizability("HEA", &elems);
        println!("{:<18} | {:4.2} ± {:4.2} | {:>+6.2} | {:>+6.2} | {:>+6.2} | {tier}", name, ea_m, ea_sd, deo_min, dc_m, dg_h_0p5bar_1073k(dh_m));
        results.insert(name.to_owned(), json!({
            "counts": counts.iter().map(|&(e, c)| (e, c)).collect::<BTreeMap<_, _>>(),
            "synthesizability": synth,
            "ea_mean_ev": round_n(ea_m, 3),
            "ea_std_ev": round_n(ea_sd, 3),
            "de_c_mean_ev": round_n(dc_m, 3),
            "de_h_mean_ev": round_n(dh_m, 3),
            "de_o_min_ev": round_n(deo_min, 3),
            "dg_c_gr_1073k_ev": round_n(dg_c_gr_1073k(dc_m), 3),
            "dg_h_0p5bar_1073k_ev": round_n(dg_h_0p5bar_1073k(dh_m), 3),
            "crit_h2o_h2_ratio_1073k": r_crit,
            "ox_tier_1073k": tier,
        }));
    }
    write_atomic_json(&out_path, &Value::Object(results))?;
    println!("Wrote {}", out_path.display());
    Ok(())
}

// ============================================================================
// 3. orr-che
// ============================================================================
fn build_pt_skin_slab(host: &str, subs: &[&str]) -> Structure {
    let mut sl = build_fcc111_slab(host, 2, 2, 3, 12.0).unwrap();
    if !subs.is_empty() {
        for d in 0..2 {
            for c in 0..3 { sl.cell[d][c] *= 0.985; }
        }
        for a in &mut sl.atoms {
            a.position[0] *= 0.985;
            a.position[1] *= 0.985;
            a.position[2] *= 0.985;
        }
        let mut zs: Vec<f64> = sl.atoms.iter().map(|a| a.position[2]).collect();
        zs.sort_by(f64::total_cmp);
        let z_mid = zs[zs.len() / 2];
        let mut mid_idx: Vec<usize> = sl
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| (a.position[2] - z_mid).abs() < 0.35)
            .map(|(i, _)| i)
            .collect();
        mid_idx.sort_unstable();
        if subs.len() == 1 {
            for &idx in mid_idx.iter().take(2) {
                sl.atoms[idx].symbol = subs[0].to_owned();
            }
        } else {
            for (k, &idx) in mid_idx.iter().enumerate() {
                if k < subs.len() {
                    sl.atoms[idx].symbol = subs[k].to_owned();
                }
            }
        }
    }
    let zmin = sl.atoms.iter().map(|a| a.position[2]).fold(f64::INFINITY, f64::min);
    for a in &mut sl.atoms {
        a.fixed = a.position[2] <= zmin + 0.25;
    }
    sl
}

fn cmd_orr_che(args: &[String]) -> Result<(), String> {
    let mut onnx_opt: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("orr_che_results.json");
    let mut export_qe_dir: Option<PathBuf> = None;
    let mut pseudo_dir = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join("hydrogen-work/deps/qe_pseudos");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--onnx" => { onnx_opt = Some(PathBuf::from(args.get(i + 1).ok_or("missing --onnx")?)); i += 2; }
            "--out" => { out_path = PathBuf::from(args.get(i + 1).ok_or("missing --out")?); i += 2; }
            "--export-qe-dir" => { export_qe_dir = Some(PathBuf::from(args.get(i + 1).ok_or("missing --export-qe-dir")?)); i += 2; }
            "--pseudo-dir" => { pseudo_dir = PathBuf::from(args.get(i + 1).ok_or("missing --pseudo-dir")?); i += 2; }
            other => return Err(format!("unknown option: {other}")),
        }
    }
    let onnx = resolve_onnx(onnx_opt.as_deref())?;
    let refs = eval_gas_refs(&onnx, "eSen-ONNX")?;
    let e_oh_ref = refs.e_h2o - 0.5 * refs.e_h2;
    let e_o_ref = refs.e_h2o - refs.e_h2;
    let e_ooh_ref = 2.0 * refs.e_h2o - 1.5 * refs.e_h2;

    let cands: Vec<(&str, &str, bool, Structure)> = vec![
        ("Pt_fcc111", "noble_acid_stable", false, build_pt_skin_slab("Pt", &[])),
        ("Pt3Ni_skin", "pt_skin_protected_alloy", false, build_pt_skin_slab("Pt", &["Ni"])),
        ("Pt3Co_skin", "pt_skin_protected_alloy", false, build_pt_skin_slab("Pt", &["Co"])),
        ("Pt3Fe_skin", "pt_skin_protected_alloy", false, build_pt_skin_slab("Pt", &["Fe"])),
        ("Pt3Cu_skin", "pt_skin_protected_alloy", false, build_pt_skin_slab("Pt", &["Cu"])),
        ("Pt-Co-Ni_skin", "pt_skin_protected_alloy", false, build_pt_skin_slab("Pt", &["Co", "Ni"])),
        ("Pt-Fe-Co-Ni_skin", "pt_skin_protected_alloy", false, build_pt_skin_slab("Pt", &["Fe", "Co", "Ni"])),
        ("Pd3Co_skin", "pt_skin_protected_alloy", false, build_pt_skin_slab("Pd", &["Co"])),
        ("Ir3Co_skin", "pt_skin_protected_alloy", false, build_pt_skin_slab("Ir", &["Co"])),
        ("SAC_Fe-N4-C", "m_nx_carbon_stabilized", true, build_sac_graphene("Fe", 15.0)),
        ("SAC_Co-N4-C", "m_nx_carbon_stabilized", true, build_sac_graphene("Co", 15.0)),
        ("SAC_Mn-N4-C", "m_nx_carbon_stabilized", true, build_sac_graphene("Mn", 15.0)),
        ("SAC_Ni-N4-C", "m_nx_carbon_stabilized", true, build_sac_graphene("Ni", 15.0)),
        ("SAC_Cr-N4-C", "m_nx_carbon_stabilized", true, build_sac_graphene("Cr", 15.0)),
        ("SAC_Cu-N4-C", "m_nx_carbon_stabilized", true, build_sac_graphene("Cu", 15.0)),
    ];

    let mut rows = Vec::new();
    println!("{:<18} | {:<8} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | Tier", "Cathode", "PGM-free", "dG_OH", "dG_O", "dG_OOH", "U_L(V)", "eta(V)");
    println!("{}", "-".repeat(92));
    for (name, tier, pgm_free, sl0) in cands {
        let (sl, es) = relax_one(&onnx, &sl0, "eSen-ONNX", 18, 0.06)?;
        let mut frozen = sl.clone();
        for a in &mut frozen.atoms { a.fixed = true; }
        let (st_oh, e_oh) = relax_one(&onnx, &add_oh_adsorbate_on_top(&frozen, 1.98), "eSen-ONNX", 22, 0.06)?;
        let (st_o, e_o) = if name.starts_with("SAC_") {
            relax_one(&onnx, &add_adsorbate_on_top(&frozen, "O", 1.65), "eSen-ONNX", 22, 0.06)?
        } else {
            relax_one(&onnx, &add_adsorbate_hollow(&frozen, "O", 1.25), "eSen-ONNX", 22, 0.06)?
        };
        let (st_ooh, e_ooh) = relax_one(&onnx, &add_ooh_adsorbate_on_top(&frozen, 1.98), "eSen-ONNX", 25, 0.06)?;
        let dg_oh = (e_oh - es - e_oh_ref) + 0.35;
        let dg_o = (e_o - es - e_o_ref) + 0.05;
        let dg_ooh = (e_ooh - es - e_ooh_ref) + 0.40;
        let steps = [4.92 - dg_ooh, dg_ooh - dg_o, dg_o - dg_oh, dg_oh];
        let u_l = steps.iter().copied().fold(f64::INFINITY, f64::min);
        let eta = (1.23 - u_l).max(0.0);
        println!("{:<18} | {:<8} | {:>+6.2} | {:>+6.2} | {:>+6.2} | {:>6.3} | {:>6.3} | {tier}", name, pgm_free, dg_oh, dg_o, dg_ooh, u_l, eta);
        if let Some(ref qdir) = export_qe_dir {
            let is_mag = has_mag_element(&sl);
            for (suf, st) in [("", &sl), ("__OH", &st_oh), ("__O", &st_o), ("__OOH", &st_ooh)] {
                let _ = write_qe_job_dir(&qdir.join(format!("{name}{suf}")), st, &pseudo_dir, is_mag, [2, 2, 1], 50.0)?;
            }
        }
        rows.push(json!({
            "name": name, "pgm_free": pgm_free, "pourbaix_tier": tier,
            "dg_oh_ev": round_n(dg_oh, 4), "dg_o_ev": round_n(dg_o, 4), "dg_ooh_ev": round_n(dg_ooh, 4),
            "u_l_v": round_n(u_l, 4), "eta_orr_v": round_n(eta, 4),
        }));
    }
    rows.sort_by(|a, b| a["eta_orr_v"].as_f64().unwrap_or(9.0).total_cmp(&b["eta_orr_v"].as_f64().unwrap_or(9.0)));
    write_atomic_json(&out_path, &Value::Array(rows))?;
    println!("Wrote {}", out_path.display());
    Ok(())
}

// ============================================================================
// 4. reality-stress
// ============================================================================
fn cmd_reality_stress(args: &[String]) -> Result<(), String> {
    let mut onnx_opt: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("reality_stress_test.json");
    let mut n_orderings: usize = 4;
    let mut comps: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--onnx" => { onnx_opt = Some(PathBuf::from(args.get(i + 1).ok_or("missing --onnx")?)); i += 2; }
            "--out" => { out_path = PathBuf::from(args.get(i + 1).ok_or("missing --out")?); i += 2; }
            "--n-orderings" => { n_orderings = args.get(i + 1).ok_or("missing --n-orderings")?.parse().map_err(|_| "bad int")?; i += 2; }
            other => { comps.push(other.to_owned()); i += 1; }
        }
    }
    if comps.is_empty() {
        return Err("usage: reality-stress [--onnx PATH] [--out FILE] <Fe-Co-Ni-Mo> ...".to_owned());
    }
    let onnx = resolve_onnx(onnx_opt.as_deref())?;
    let refs = eval_gas_refs(&onnx, "eSen-ONNX")?;
    let mut results = Map::new();
    println!("{:<18} | {:<6} | {:>6} | {:>10} | {:>6} | {:>6} | {:>6} | Tier", "Alloy", "Phase", "dE_B-F", "Ea_mean±sd", "dEC", "dEH", "dEO");
    println!("{}", "-".repeat(94));
    for comp in comps {
        let elems: Vec<&str> = comp.split('-').filter(|s| !s.is_empty()).collect();
        let seed: u64 = 7 + comp.bytes().enumerate().map(|(i, b)| ((i + 1) as u64) * (b as u64)).sum::<u64>();
        let mut rng = Rng64::new(seed);
        let (_, ef) = relax_one(&onnx, &build_alloy_slab_sized(&elems, "fcc111", 3, 3, 4, &mut rng), "eSen-ONNX", 16, 0.06)?;
        let (_, eb) = relax_one(&onnx, &build_alloy_slab_sized(&elems, "bcc110", 3, 3, 4, &mut rng), "eSen-ONNX", 16, 0.06)?;
        let de_bf = (eb - ef) / 36.0;
        let phase = if de_bf < 0.0 { "bcc110" } else { "fcc111" };
        let mut eas = Vec::new();
        let mut decs = Vec::new();
        let mut dehs = Vec::new();
        let mut deos = Vec::new();
        for ord in 0..n_orderings.max(1) {
            let (sl, es) = relax_one(&onnx, &build_alloy_slab_sized(&elems, phase, 3, 3, 4, &mut rng), "eSen-ONNX", 16, 0.06)?;
            let anc = pick_active_top_index(&sl);
            let (_, ec) = relax_one(&onnx, &add_ads_at_hollow(&sl, "C", 1.15, anc), "eSen-ONNX", 16, 0.06)?;
            let (_, eh) = relax_one(&onnx, &add_ads_at_hollow(&sl, "H", 1.00, anc), "eSen-ONNX", 16, 0.06)?;
            let (_, ech3) = relax_one(&onnx, &add_ch3_at_anchor(&sl, anc), "eSen-ONNX", 16, 0.06)?;
            decs.push(ec - es - refs.e_c_gr);
            dehs.push(eh - es - 0.5 * refs.e_h2);
            eas.push(bep_ch4_ea((ech3 - es) + (eh - es) - refs.e_ch4));
            if ord == 0 {
                for oi in distinct_o_sites(&sl, anc, 4) {
                    let (_, eo) = relax_one(&onnx, &add_ads_at_hollow(&sl, "O", 1.15, oi), "eSen-ONNX", 14, 0.06)?;
                    deos.push(eo - es - refs.e_o);
                }
            }
        }
        let n = eas.len() as f64;
        let ea_m = eas.iter().sum::<f64>() / n;
        let ea_sd = (eas.iter().map(|x| (x - ea_m).powi(2)).sum::<f64>() / n).sqrt();
        let dc_m = decs.iter().sum::<f64>() / n;
        let dh_m = dehs.iter().sum::<f64>() / n;
        let deo_min = deos.iter().copied().fold(f64::INFINITY, f64::min);
        let deo_avg = deos.iter().sum::<f64>() / (deos.len().max(1) as f64);
        let (tier, r_crit) = classify_ox_1073k(deo_min);
        println!("{:<18} | {:<6} | {:>+6.3} | {:4.2} ± {:4.2} | {:>+6.2} | {:>+6.2} | {:>+6.2} | {tier}", comp, phase, de_bf, ea_m, ea_sd, dc_m, dh_m, deo_min);
        results.insert(comp.clone(), json!({
            "composition": comp, "preferred_phase": phase, "de_bcc_minus_fcc_ev_atom": round_n(de_bf, 4),
            "ea_mean_ev": round_n(ea_m, 4), "ea_std_ev": round_n(ea_sd, 4),
            "de_c_mean_ev": round_n(dc_m, 4), "de_h_mean_ev": round_n(dh_m, 4),
            "de_o_vs_h2o_ev": round_n(deo_min, 4), "de_o_mean_ev": round_n(deo_avg, 4),
            "crit_h2o_h2_ratio_1073k": r_crit, "ox_tier_1073k": tier,
        }));
    }
    write_atomic_json(&out_path, &Value::Object(results))?;
    println!("Wrote {}", out_path.display());
    Ok(())
}

// ============================================================================
// 5. finalist-deep-check (clean vs pre-carburized 3x3x4)
// ============================================================================
fn cmd_finalist_deep_check(args: &[String]) -> Result<(), String> {
    let mut onnx_opt: Option<PathBuf> = None;
    let mut out_path = PathBuf::from("finalist_deep_check.json");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--onnx" => { onnx_opt = Some(PathBuf::from(args.get(i + 1).ok_or("missing --onnx")?)); i += 2; }
            "--out" => { out_path = PathBuf::from(args.get(i + 1).ok_or("missing --out")?); i += 2; }
            other => return Err(format!("unknown option: {other}")),
        }
    }
    let onnx = resolve_onnx(onnx_opt.as_deref())?;
    let refs = eval_gas_refs(&onnx, "eSen-ONNX")?;
    let finalists: &[(&str, &[&str], &str)] = &[
        ("Ni", &["Ni"], "fcc111"),
        ("Fe", &["Fe"], "bcc110"),
        ("Ru", &["Ru"], "hcp0001"),
        ("Fe-Co-Ni-Mo", &["Fe", "Co", "Ni", "Mo"], "fcc111"),
        ("Co-Cr-Fe", &["Co", "Cr", "Fe"], "fcc111"),
        ("Re-Co-Fe", &["Re", "Co", "Fe"], "fcc111"),
        ("W-Co-Re", &["W", "Co", "Re"], "fcc111"),
    ];
    let mut out = Map::new();
    println!("{:<14} | {:>6} | {:>7} | {:>6} | {:>6} | Tier", "Finalist", "Ea_cln", "Ea_carb", "dEO", "dEC");
    println!("{}", "-".repeat(66));
    for &(name, elems, phase) in finalists {
        let mut rng = Rng64::new(17 + name.len() as u64);
        let (sl, es) = relax_one(&onnx, &build_alloy_slab_sized(elems, phase, 3, 3, 4, &mut rng), "eSen-ONNX", 16, 0.06)?;
        let anc = pick_active_top_index(&sl);
        let (_, ec) = relax_one(&onnx, &add_ads_at_hollow(&sl, "C", 1.15, anc), "eSen-ONNX", 16, 0.06)?;
        let (_, eh) = relax_one(&onnx, &add_ads_at_hollow(&sl, "H", 1.00, anc), "eSen-ONNX", 16, 0.06)?;
        let (_, ech3) = relax_one(&onnx, &add_ch3_at_anchor(&sl, anc), "eSen-ONNX", 16, 0.06)?;
        let ea = bep_ch4_ea((ech3 - es) + (eh - es) - refs.e_ch4);
        let mut deo_min = f64::INFINITY;
        for oi in distinct_o_sites(&sl, anc, 4) {
            let (_, eo) = relax_one(&onnx, &add_ads_at_hollow(&sl, "O", 1.15, oi), "eSen-ONNX", 14, 0.06)?;
            deo_min = deo_min.min(eo - es - refs.e_o);
        }
        // Pre-carburized slab: place C* at farthest top site
        let zmax = sl.atoms.iter().map(|a| a.position[2]).fold(f64::NEG_INFINITY, f64::max);
        let far = sl.atoms.iter().enumerate()
            .filter(|&(i, a)| i != anc && a.position[2] > zmax - 0.65)
            .max_by(|(_, a), (_, b)| {
                let da = mic_delta_2d(&sl, sl.atoms[anc].position, a.position);
                let db = mic_delta_2d(&sl, sl.atoms[anc].position, b.position);
                (da[0]*da[0] + da[1]*da[1]).total_cmp(&(db[0]*db[0] + db[1]*db[1]))
            })
            .map(|(i, _)| i)
            .unwrap_or(anc);
        let (sl_c, es_c) = relax_one(&onnx, &add_ads_at_hollow(&sl, "C", 1.15, far), "eSen-ONNX", 16, 0.06)?;
        let (_, eh_c) = relax_one(&onnx, &add_ads_at_hollow(&sl_c, "H", 1.00, anc), "eSen-ONNX", 16, 0.06)?;
        let (_, ech3_c) = relax_one(&onnx, &add_ch3_at_anchor(&sl_c, anc), "eSen-ONNX", 16, 0.06)?;
        let ea_carb = bep_ch4_ea((ech3_c - es_c) + (eh_c - es_c) - refs.e_ch4);
        let (tier, _) = classify_ox_1073k(deo_min);
        println!("{:<14} | {:>6.3} | {:>7.3} | {:>+6.2} | {:>+6.2} | {tier}", name, ea, ea_carb, deo_min, ec - es - refs.e_c_gr);
        out.insert(name.to_owned(), json!({
            "ea_ev": round_n(ea, 4), "ea_carburized_ev": round_n(ea_carb, 4),
            "de_c_ev": round_n(ec - es - refs.e_c_gr, 4), "de_h_ev": round_n(eh - es - 0.5 * refs.e_h2, 4),
            "de_o_min_ev": round_n(deo_min, 4), "ox_tier_1073k": tier,
        }));
    }
    write_atomic_json(&out_path, &Value::Object(out))?;
    println!("Wrote {}", out_path.display());
    Ok(())
}

// ============================================================================
// 6. neb-bep-check (Pure-Rust 7-image CI-NEB + QE IS/TS/FS export)
// ============================================================================
fn build_is_ch4(sl: &Structure, anchor_i: usize) -> Structure {
    let mut out = sl.clone();
    for a in &mut out.atoms { a.fixed = true; }
    let [sx, sy, sz] = sl.atoms[anchor_i].position;
    let cz = sz + 3.25;
    for (sym, pos) in [
        ("C", [sx, sy, cz]),
        ("H", [sx + 0.63, sy + 0.63, cz + 0.63]),
        ("H", [sx - 0.63, sy - 0.63, cz + 0.63]),
        ("H", [sx - 0.63, sy + 0.63, cz - 0.63]),
        ("H", [sx + 0.63, sy - 0.63, cz - 0.63]),
    ] {
        out.atoms.push(Atom {
            symbol: sym.to_owned(),
            position: pos,
            fixed: false,
            magmom: default_magmom(sym),
        });
    }
    out
}

fn build_fs_ch3_h(sl: &Structure, anchor_i: usize) -> Structure {
    let mut out = add_ch3_at_anchor(sl, anchor_i);
    // Pick a hollow ~2.8 A away so dissociated H* does not recombine
    let zmax = sl.atoms.iter().map(|a| a.position[2]).fold(f64::NEG_INFINITY, f64::max);
    let mut best_hp = hollow_around(sl, anchor_i, 1.00);
    let mut best_err = f64::INFINITY;
    for (i, a) in sl.atoms.iter().enumerate() {
        if a.position[2] <= zmax - 0.65 { continue; }
        let hp = hollow_around(sl, i, 1.00);
        let dv = mic_delta_2d(sl, sl.atoms[anchor_i].position, hp);
        let d = (dv[0] * dv[0] + dv[1] * dv[1]).sqrt();
        let err = (d - 2.9).abs();
        if err < best_err {
            best_err = err;
            best_hp = hp;
        }
    }
    out.atoms.push(Atom {
        symbol: "H".to_owned(),
        position: best_hp,
        fixed: false,
        magmom: 0.0,
    });
    out
}

fn cmd_neb_bep_check(args: &[String]) -> Result<(), String> {
    let mut onnx_opt: Option<PathBuf> = None;
    let mut out_dir = PathBuf::from("neb_bep_out");
    let mut pseudo_dir = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join("hydrogen-work/deps/qe_pseudos");
    let mut n_images: usize = 7;
    let mut spring_k: f64 = 0.15;
    let mut export_qe = false;
    let mut systems: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--onnx" => { onnx_opt = Some(PathBuf::from(args.get(i + 1).ok_or("missing --onnx")?)); i += 2; }
            "--out-dir" => { out_dir = PathBuf::from(args.get(i + 1).ok_or("missing --out-dir")?); i += 2; }
            "--pseudo-dir" => { pseudo_dir = PathBuf::from(args.get(i + 1).ok_or("missing --pseudo-dir")?); i += 2; }
            "--n-images" => { n_images = args.get(i + 1).ok_or("missing --n-images")?.parse().map_err(|_| "bad int")?; i += 2; }
            "--spring-k" => { spring_k = args.get(i + 1).ok_or("missing --spring-k")?.parse().map_err(|_| "bad float")?; i += 2; }
            "--export-qe" => { export_qe = true; i += 1; }
            other => { systems.push(other.to_owned()); i += 1; }
        }
    }
    if systems.is_empty() {
        return Err("usage: neb-bep-check [--onnx PATH] [--out-dir DIR] [--export-qe] <Fe-Co-Ni-Mo_fcc111> ...".to_owned());
    }
    let onnx = resolve_onnx(onnx_opt.as_deref())?;
    let refs = eval_gas_refs(&onnx, "eSen-ONNX")?;
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let mut results = Map::new();
    println!("{:<20} | {:>7} | {:>7} | {:>7} | {:>7} | Conv", "System", "Ea_BEP", "Ea_NEB", "NEB-BEP", "d_CH_TS");
    println!("{}", "-".repeat(66));
    for name in systems {
        let (comp, phase) = match name.rsplit_once('_') {
            Some((c, p)) if matches!(p, "fcc111" | "bcc110" | "hcp0001") => (c, p),
            _ => (name.as_str(), "fcc111"),
        };
        let elems: Vec<&str> = comp.split('-').filter(|s| !s.is_empty()).collect();
        let mut rng = Rng64::new(42 + name.len() as u64);
        let (sl, es) = relax_one(&onnx, &build_alloy_slab_sized(&elems, phase, 2, 2, 3, &mut rng), "eSen-ONNX", 20, 0.05)?;
        let anc = pick_active_top_index(&sl);
        let (_, eh_iso) = relax_one(&onnx, &add_ads_at_hollow(&sl, "H", 1.00, anc), "eSen-ONNX", 20, 0.05)?;
        let (_, ech3_iso) = relax_one(&onnx, &add_ch3_at_anchor(&sl, anc), "eSen-ONNX", 20, 0.05)?;
        let drxn_iso = (ech3_iso - es) + (eh_iso - es) - refs.e_ch4;
        let ea_bep = bep_ch4_ea(drxn_iso);

        let (is_st, e_is) = relax_one(&onnx, &build_is_ch4(&sl, anc), "eSen-ONNX", 25, 0.05)?;
        let (mut fs_st, e_fs) = relax_one(&onnx, &build_fs_ch3_h(&sl, anc), "eSen-ONNX", 35, 0.05)?;
        // Wrap FS adsorbate atoms onto nearest MIC of IS with optimal 4! H-atom permutation matching
        let n_sl = sl.atoms.len();
        let dv_c = mic_delta_2d(&fs_st, is_st.atoms[n_sl].position, fs_st.atoms[n_sl].position);
        fs_st.atoms[n_sl].position = [
            is_st.atoms[n_sl].position[0] + dv_c[0],
            is_st.atoms[n_sl].position[1] + dv_c[1],
            is_st.atoms[n_sl].position[2] + dv_c[2],
        ];
        const PERMS4: [[usize; 4]; 24] = [
            [0,1,2,3],[0,1,3,2],[0,2,1,3],[0,2,3,1],[0,3,1,2],[0,3,2,1],
            [1,0,2,3],[1,0,3,2],[1,2,0,3],[1,2,3,0],[1,3,0,2],[1,3,2,0],
            [2,0,1,3],[2,0,3,1],[2,1,0,3],[2,1,3,0],[2,3,0,1],[2,3,1,0],
            [3,0,1,2],[3,0,2,1],[3,1,0,2],[3,1,2,0],[3,2,0,1],[3,2,1,0],
        ];
        let h_is: [[f64; 3]; 4] = std::array::from_fn(|k| is_st.atoms[n_sl + 1 + k].position);
        let h_fs_raw: [[f64; 3]; 4] = std::array::from_fn(|k| fs_st.atoms[n_sl + 1 + k].position);
        let mut best_cost = f64::INFINITY;
        let mut best_perm = PERMS4[0];
        let mut best_pos = h_fs_raw;
        for perm in PERMS4 {
            let mut cost = 0.0;
            let mut cand = [[0.0; 3]; 4];
            for k in 0..4 {
                let dv = mic_delta_2d(&fs_st, h_is[k], h_fs_raw[perm[k]]);
                cost += dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
                cand[k] = [h_is[k][0] + dv[0], h_is[k][1] + dv[1], h_is[k][2] + dv[2]];
            }
            if cost < best_cost {
                best_cost = cost;
                best_perm = perm;
                best_pos = cand;
            }
        }
        for k in 0..4 {
            fs_st.atoms[n_sl + 1 + k].position = best_pos[k];
        }
        let diss_h_idx = n_sl + 1 + best_perm.iter().position(|&p| p == 3).unwrap_or(3);

        let neb = run_ci_neb_detailed_onnx(
            &onnx, &is_st, &fs_st, n_images, spring_k, 30, 80, 0.06, "eSen-ONNX",
        )
        .map_err(|e| e.to_string())?;
        let ts = &neb.images[neb.ts_index];
        let dv_ch = mic_delta_2d(ts, ts.atoms[n_sl].position, ts.atoms[diss_h_idx].position);
        let d_ch = (dv_ch[0] * dv_ch[0] + dv_ch[1] * dv_ch[1] + dv_ch[2] * dv_ch[2]).sqrt();
        println!(
            "{:<20} | {:>7.3} | {:>7.3} | {:>+7.3} | {:>7.3} | {}",
            name, ea_bep, neb.forward_barrier_ev, neb.forward_barrier_ev - ea_bep, d_ch, neb.converged
        );
        if export_qe {
            let is_mag = has_mag_element(&sl);
            for (tag, st) in [("IS", &neb.images[0]), ("TS", ts), ("FS", &neb.images[neb.images.len() - 1])] {
                let _ = write_qe_job_dir(&out_dir.join(format!("{name}__{tag}")), st, &pseudo_dir, is_mag, [2, 2, 1], 50.0)?;
            }
        }
        results.insert(name.clone(), json!({
            "system": name,
            "drxn_iso_ev": round_n(drxn_iso, 4),
            "drxn_coads_ev": round_n(e_fs - e_is, 4),
            "ea_bep_iso_ev": round_n(ea_bep, 4),
            "ea_neb_ev": round_n(neb.forward_barrier_ev, 4),
            "neb_minus_bep_ev": round_n(neb.forward_barrier_ev - ea_bep, 4),
            "ts_image_idx": neb.ts_index,
            "d_ch_ts_ang": round_n(d_ch, 3),
            "converged": neb.converged,
            "profile_ev": neb.energies_ev.iter().map(|e| round_n(e - neb.energies_ev[0], 4)).collect::<Vec<_>>(),
        }));
    }
    write_atomic_json(&out_dir.join("neb_results.json"), &Value::Object(results))?;
    println!("Wrote {}", out_dir.join("neb_results.json").display());
    Ok(())
}

// ============================================================================
// 7. dft-benchmark (replaces scripts/dft_benchmark_suite.py)
// ============================================================================
fn cmd_dft_benchmark(args: &[String]) -> Result<(), String> {
    let mut onnx_opt: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut pseudo_dir = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join("hydrogen-work/deps/qe_pseudos");
    let mut ecutwfc: f64 = 50.0;
    let mut k4 = false;
    let mut systems: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--onnx" => { onnx_opt = Some(PathBuf::from(args.get(i + 1).ok_or("missing --onnx")?)); i += 2; }
            "--out-dir" => { out_dir = Some(PathBuf::from(args.get(i + 1).ok_or("missing --out-dir")?)); i += 2; }
            "--pseudo-dir" => { pseudo_dir = PathBuf::from(args.get(i + 1).ok_or("missing --pseudo-dir")?); i += 2; }
            "--ecutwfc" => { ecutwfc = args.get(i + 1).ok_or("missing --ecutwfc")?.parse().map_err(|_| "bad float")?; i += 2; }
            "--k4" => { k4 = true; i += 1; }
            other => { systems.push(other.to_owned()); i += 1; }
        }
    }
    let out_dir = out_dir.ok_or("missing --out-dir")?;
    let onnx = resolve_onnx(onnx_opt.as_deref())?;
    let refs = eval_gas_refs(&onnx, "eSen-ONNX")?;
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let mut meta = Map::new();
    let mut jobs = Vec::new();
    let kpts = if k4 { [4, 4, 1] } else { [2, 2, 1] };

    for name in systems {
        let (comp, phase) = match name.rsplit_once('_') {
            Some((c, p)) if matches!(p, "fcc111" | "bcc110" | "hcp0001") => (c, p),
            _ => (name.as_str(), "fcc111"),
        };
        let elems: Vec<&str> = comp.split('-').filter(|s| !s.is_empty()).collect();
        let mut rng = Rng64::new(42 + name.len() as u64);
        let (sl, es) = relax_one(&onnx, &build_alloy_slab_sized(&elems, phase, 2, 2, 3, &mut rng), "eSen-ONNX", 20, 0.05)?;
        let anc = pick_active_top_index(&sl);
        let (st_c, ec) = relax_one(&onnx, &add_ads_at_hollow(&sl, "C", 1.15, anc), "eSen-ONNX", 20, 0.05)?;
        let (st_h, eh) = relax_one(&onnx, &add_ads_at_hollow(&sl, "H", 1.00, anc), "eSen-ONNX", 20, 0.05)?;
        let (st_ch3, ech3) = relax_one(&onnx, &add_ch3_at_anchor(&sl, anc), "eSen-ONNX", 20, 0.05)?;
        let (st_o, eo) = relax_one(&onnx, &add_ads_at_hollow(&sl, "O", 1.15, anc), "eSen-ONNX", 20, 0.05)?;
        let is_mag = has_mag_element(&sl);
        for (suf, st) in [("", &sl), ("__C", &st_c), ("__H", &st_h), ("__CH3", &st_ch3), ("__O", &st_o)] {
            let jname = format!("{name}{suf}");
            let mode = write_qe_job_dir(&out_dir.join(&jname), st, &pseudo_dir, is_mag, kpts, ecutwfc)?;
            jobs.push(format!("{jname}\t{mode}"));
        }
        let dc = ec - es - refs.e_c_gr;
        let dh = eh - es - 0.5 * refs.e_h2;
        let do_ = eo - es - refs.e_o;
        let drxn = (ech3 - es) + (eh - es) - refs.e_ch4;
        let ea = bep_ch4_ea(drxn);
        let _ = atomic_mass_amu(&sl.atoms[0].symbol); // keep mass table linked
        println!("{:<22}: dEC={:+.3} dEH={:+.3} dEO={:+.3} Ea={:.3} (nspin={})", name, dc, dh, do_, ea, if is_mag { 2 } else { 1 });
        meta.insert(name, json!({
            "nat": sl.atoms.len(), "nspin": if is_mag { 2 } else { 1 }, "kpts": kpts, "ecutwfc": ecutwfc,
            "de_c_cons": round_n(dc, 4), "de_h_cons": round_n(dh, 4), "de_o_cons": round_n(do_, 4),
            "drxn_cons": round_n(drxn, 4), "ea_cons": round_n(ea, 4),
        }));
    }
    write_atomic_json(&out_dir.join("meta.json"), &Value::Object(meta))?;
    fs::write(out_dir.join("jobs.tsv"), jobs.join("\n") + "\n").map_err(|e| e.to_string())?;
    println!("Exported {} QE jobs -> {}", jobs.len(), out_dir.display());
    Ok(())
}

// ============================================================================
// 8. triangulate (multi-ONNX checkpoint triangulation over exported .extxyz)
// ============================================================================
fn parse_extxyz(path: &Path) -> Result<Structure, String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut lines = txt.lines();
    let nat: usize = lines
        .next()
        .ok_or("empty extxyz")?
        .trim()
        .parse()
        .map_err(|_| "bad extxyz atom count")?;
    let comment = lines.next().ok_or("missing extxyz header")?;
    let mut cell = [[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]];
    if let Some(pos) = comment.find("Lattice=\"") {
        let rest = &comment[pos + 9..];
        if let Some(end) = rest.find('"') {
            let nums: Vec<f64> = rest[..end]
                .split_whitespace()
                .filter_map(|t| t.parse().ok())
                .collect();
            if nums.len() == 9 {
                cell = [
                    [nums[0], nums[1], nums[2]],
                    [nums[3], nums[4], nums[5]],
                    [nums[6], nums[7], nums[8]],
                ];
            }
        }
    }
    let mut atoms = Vec::with_capacity(nat);
    for line in lines.take(nat) {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 4 { continue; }
        let x: f64 = toks[1].parse().map_err(|_| "bad x")?;
        let y: f64 = toks[2].parse().map_err(|_| "bad y")?;
        let z: f64 = toks[3].parse().map_err(|_| "bad z")?;
        atoms.push(Atom {
            symbol: toks[0].to_owned(),
            position: [x, y, z],
            fixed: false,
            magmom: default_magmom(toks[0]),
        });
    }
    Ok(Structure {
        atoms,
        cell,
        pbc: [true, true, false],
    })
}

fn cmd_triangulate(args: &[String]) -> Result<(), String> {
    let mut results_dir: Option<PathBuf> = None;
    let mut models: Vec<PathBuf> = Vec::new();
    let mut max_cands: usize = 0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { models.push(PathBuf::from(args.get(i + 1).ok_or("missing --model")?)); i += 2; }
            "--max-candidates" => { max_cands = args.get(i + 1).ok_or("missing --max-candidates")?.parse().map_err(|_| "bad int")?; i += 2; }
            other if results_dir.is_none() => { results_dir = Some(PathBuf::from(other)); i += 1; }
            other => return Err(format!("unknown option: {other}")),
        }
    }
    let results_dir = results_dir.ok_or("usage: triangulate <results_dir> [--model PATH ...] [--max-candidates N]")?;
    if models.is_empty() {
        models.push(resolve_onnx(None)?);
    }
    let slabs_dir = results_dir.join("screening/slabs");
    let mut files: Vec<PathBuf> = fs::read_dir(&slabs_dir)
        .map_err(|e| format!("read {}: {e}", slabs_dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("extxyz")
                && !p.file_stem().and_then(|s| s.to_str()).unwrap_or("").starts_with("ref_")
        })
        .collect();
    files.sort();
    if max_cands > 0 && files.len() > max_cands {
        files.truncate(max_cands);
    }

    let mut table: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    for mpath in &models {
        let mname = mpath.file_stem().and_then(|s| s.to_str()).unwrap_or("onnx").to_owned();
        let refs = eval_gas_refs(mpath, &mname)?;
        for f in &files {
            let cid = f.file_stem().and_then(|s| s.to_str()).unwrap_or("unknown").to_owned();
            let sl = parse_extxyz(f)?;
            let anc = pick_active_top_index(&sl);
            let (_, es) = relax_one(mpath, &sl, &mname, 0, 0.05)?;
            let (_, ec) = relax_one(mpath, &add_ads_at_hollow(&sl, "C", 1.15, anc), &mname, 16, 0.06)?;
            let (_, eh) = relax_one(mpath, &add_ads_at_hollow(&sl, "H", 1.00, anc), &mname, 16, 0.06)?;
            let (_, ech3) = relax_one(mpath, &add_ch3_at_anchor(&sl, anc), &mname, 16, 0.06)?;
            let drxn = (ech3 - es) + (eh - es) - refs.e_ch4;
            let ea = bep_ch4_ea(drxn);
            let entry = table.entry(cid).or_default();
            entry.insert(mname.clone(), json!({
                "de_c_ev": round_n(ec - es - refs.e_c_gr, 4),
                "de_h_ev": round_n(eh - es - 0.5 * refs.e_h2, 4),
                "de_rxn_ch3_h_ev": round_n(drxn, 4),
                "e_act_ev": round_n(ea, 4),
            }));
        }
    }
    let mut out_map = Map::new();
    for (cid, ms) in table {
        let eas: Vec<f64> = ms.values().filter_map(|v| v["e_act_ev"].as_f64()).collect();
        let lo = eas.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = eas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let spread = if eas.is_empty() { 0.0 } else { hi - lo };
        let tag = if spread > 0.35 {
            "HIGH-DISAGREEMENT (DFT!)"
        } else if hi <= 1.05 {
            "CONSENSUS ACTIVE"
        } else {
            "CONSENSUS MODERATE/SLOW"
        };
        out_map.insert(cid, json!({
            "models": ms,
            "e_act_spread_ev": round_n(spread, 4),
            "tag": tag,
        }));
    }
    let out_path = results_dir.join("evidence/triangulation_frontier.json");
    write_atomic_json(&out_path, &Value::Object(out_map))?;
    println!("Wrote {}", out_path.display());
    Ok(())
}
