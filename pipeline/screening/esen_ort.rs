//! Native Rust/C++/CUDA MLIP inference for eSen & FAIRChem models exported to ONNX (`ort`).
//!
//! Zero Python / zero PyO3: loads an exported `.onnx` eSen/FAIRChem checkpoint
//! via ONNX Runtime (`--features mlip-ort`) and evaluates total energy `[eV]` and
//! atomic forces `[eV/A]` from `Structure` atomic numbers, positions, and cell.

use crate::screening::structure_builders::Structure;
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

/// Output of an MLIP single-point energy and force evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlipEvaluation {
    /// Predicted total potential energy `[eV]`.
    pub total_energy_ev: f64,
    /// Predicted per-atom force vectors `[eV/A]`.
    pub forces_ev_a: Vec<[f64; 3]>,
    /// Name or identifier of the evaluated MLIP model.
    pub model_name: String,
    /// Inference backend identifier (e.g., `"onnxruntime"`).
    pub backend: String,
}

/// Errors produced during ONNX Runtime MLIP loading or inference.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum MlipError {
    /// Crate was built without the `mlip-ort` feature flag.
    #[error("hydrogen was compiled without `--features mlip-ort` (ONNX Runtime eSen/FAIRChem backend)")]
    NotCompiledWithMlipOrt,
    /// ONNX checkpoint file does not exist at the specified path.
    #[error("MLIP checkpoint not found: {0}")]
    CheckpointNotFound(String),
    /// Runtime error returned by ONNX Runtime or tensor extraction.
    #[error("MLIP inference error: {0}")]
    Inference(String),
}

/// Map a chemical element `symbol` to its atomic number (`0` if unmapped).
pub fn atomic_number(symbol: &str) -> i64 {
    match symbol {
        "H" => 1, "He" => 2, "Li" => 3, "Be" => 4, "B" => 5, "C" => 6, "N" => 7, "O" => 8,
        "F" => 9, "Ne" => 10, "Na" => 11, "Mg" => 12, "Al" => 13, "Si" => 14, "P" => 15,
        "S" => 16, "Cl" => 17, "Ar" => 18, "K" => 19, "Ca" => 20, "Sc" => 21, "Ti" => 22,
        "V" => 23, "Cr" => 24, "Mn" => 25, "Fe" => 26, "Co" => 27, "Ni" => 28, "Cu" => 29,
        "Zn" => 30, "Ga" => 31, "Ge" => 32, "As" => 33, "Se" => 34, "Br" => 35, "Kr" => 36,
        "Rb" => 37, "Sr" => 38, "Y" => 39, "Zr" => 40, "Nb" => 41, "Mo" => 42, "Tc" => 43,
        "Ru" => 44, "Rh" => 45, "Pd" => 46, "Ag" => 47, "Cd" => 48, "In" => 49, "Sn" => 50,
        "Sb" => 51, "Te" => 52, "I" => 53, "Xe" => 54, "Cs" => 55, "Ba" => 56, "La" => 57,
        "Ce" => 58, "Pr" => 59, "Nd" => 60, "Pm" => 61, "Sm" => 62, "Eu" => 63, "Gd" => 64,
        "Tb" => 65, "Dy" => 66, "Ho" => 67, "Er" => 68, "Tm" => 69, "Yb" => 70, "Lu" => 71,
        "Hf" => 72, "Ta" => 73, "W" => 74, "Re" => 75, "Os" => 76, "Ir" => 77, "Pt" => 78,
        "Au" => 79, "Hg" => 80, "Tl" => 81, "Pb" => 82, "Bi" => 83, "Po" => 84, "At" => 85,
        "Rn" => 86,
        _ => 0,
    }
}

/// MLIP-evaluated surface adsorption thermochemistry and BEP activation barrier `[eV]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdsorptionThermochemistry {
    /// Bare slab potential energy `[eV]`.
    pub e_slab_ev: f64,
    /// Carbon binding energy `ΔE_C = E(slab+C*) - E(slab) - (E(CH4) - 2*E(H2))` `[eV]`.
    pub de_c_ev: f64,
    /// Hydrogen binding energy `ΔE_H = E(slab+H*) - E(slab) - 0.5*E(H2)` `[eV]`.
    pub de_h_ev: f64,
    /// Slab coking susceptibility index `ΔE_C - 2*ΔE_H` `[eV]`.
    pub coking_index_ev: f64,
    /// Operating temperature `[K]` used for `ΔG(T)` ZPE + entropy corrections.
    pub temperature_k: f64,
    /// Operating-temperature carbon adsorption free energy `ΔG_C(T) = ΔE_C + ΔZPE - TΔS` `[eV]`.
    pub dg_c_ev: f64,
    /// Operating-temperature hydrogen adsorption free energy `ΔG_H(T) = ΔE_H + ΔZPE - TΔS` `[eV]`.
    pub dg_h_ev: f64,
    /// Free-energy coking susceptibility index `ΔG_C(T) - 2*ΔG_H(T)` `[eV]`.
    pub dg_coking_index_ev: f64,
    /// Class-aware BEP C–H activation barrier `[eV]`.
    pub e_act_bep_ev: f64,
}

/// Return the active ONNX Runtime session-pool stream count (`HYDROGEN_ORT_STREAMS` override,
/// or free-VRAM auto-scaled up to 16 streams on the selected CUDA GPU, `1` on CPU).
pub fn default_mlip_stream_count() -> usize {
    if let Ok(v) = std::env::var("HYDROGEN_ORT_STREAMS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.max(1);
        }
    }
    #[cfg(feature = "mlip-ort-cuda")]
    {
        use std::sync::OnceLock;
        static AUTO_STREAMS: OnceLock<usize> = OnceLock::new();
        *AUTO_STREAMS.get_or_init(|| {
            // Respect CUDA_VISIBLE_DEVICES since nvidia-smi ignores it and lists all GPUs.
            let gpu_sel = std::env::var("CUDA_VISIBLE_DEVICES")
                .ok()
                .and_then(|s| {
                    s.split(',')
                        .map(str::trim)
                        .find(|t| !t.is_empty())
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| "0".to_owned());
            let query_field = |field: &str| -> Option<usize> {
                std::process::Command::new("nvidia-smi")
                    .args([
                        "-i",
                        &gpu_sel,
                        &format!("--query-gpu={field}"),
                        "--format=csv,noheader,nounits",
                    ])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .and_then(|o| {
                        String::from_utf8_lossy(&o.stdout)
                            .lines()
                            .next()
                            .and_then(|line| line.trim().parse::<usize>().ok())
                    })
            };
            let vram_mib = query_field("memory.free").or_else(|| query_field("memory.total"));
            match vram_mib {
                Some(mib) => (mib / 5120).clamp(1, 16),
                None => 3,
            }
        })
    }
    #[cfg(not(feature = "mlip-ort-cuda"))]
    {
        1
    }
}

/// Evaluate `ΔE_C`, `ΔE_H`, `ΔG(T)` (at `1073.15 K`), coking index, and BEP activation barrier.
pub fn evaluate_adsorption_thermochemistry_onnx(
    onnx_path: &Path,
    slab: &Structure,
    material_class: &str,
    model_name: &str,
) -> Result<AdsorptionThermochemistry, MlipError> {
    evaluate_adsorption_thermochemistry_onnx_at_temp(
        onnx_path,
        slab,
        material_class,
        model_name,
        1073.15,
    )
}

#[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
fn cached_gas_references(onnx_path: &Path, model_name: &str) -> Result<(f64, f64), MlipError> {
    use crate::screening::structure_builders::{build_gas_molecule, build_sac_graphene};
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    static GAS_REF_CACHE: OnceLock<Mutex<HashMap<PathBuf, (f64, f64)>>> = OnceLock::new();
    let cache_key = std::fs::canonicalize(onnx_path).unwrap_or_else(|_| onnx_path.to_path_buf());
    let cache = GAS_REF_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pair) = cache.lock().ok().and_then(|g| g.get(&cache_key).copied()) {
        return Ok(pair);
    }
    let graphene = build_sac_graphene("C", 15.0);
    let n_c = graphene.atoms.len().max(1) as f64;
    let h2 = build_gas_molecule("H2", 15.0);
    let evals = evaluate_esen_onnx_batch(onnx_path, &[&graphene, &h2], model_name)?;
    let e_c_graphene = evals[0].total_energy_ev / n_c;
    let e2 = evals[1].total_energy_ev;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(cache_key, (e_c_graphene, e2));
    }
    Ok((e_c_graphene, e2))
}

#[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
fn build_adsorption_probe_slabs(slab: &Structure) -> (Structure, Structure, Structure) {
    use crate::screening::structure_builders::add_adsorbate_on_top;
    // Freeze substrate atoms during adsorbate relaxation so E(slab+ads) - E(slab)
    // measures pure adsorbate binding without substrate reconstruction drift.
    let mut frozen_slab = slab.clone();
    for atom in &mut frozen_slab.atoms {
        atom.fixed = true;
    }
    let ensure_clearance = |st: &mut Structure, min_dist_a: f64| {
        let n = st.atoms.len();
        if n < 2 {
            return;
        }
        let ads_pos = st.atoms[n - 1].position;
        let mut dz = 0.0_f64;
        for a in &st.atoms[..n - 1] {
            let dx = ads_pos[0] - a.position[0];
            let dy = ads_pos[1] - a.position[1];
            let dxy2 = dx * dx + dy * dy;
            if dxy2 < min_dist_a * min_dist_a {
                let req_z = a.position[2] + (min_dist_a * min_dist_a - dxy2).sqrt();
                if req_z > ads_pos[2] + dz {
                    dz = req_z - ads_pos[2];
                }
            }
        }
        if dz > 0.0 {
            st.atoms[n - 1].position[2] += dz;
        }
    };
    let mut slab_c_top = add_adsorbate_on_top(&frozen_slab, "C", 1.80);
    ensure_clearance(&mut slab_c_top, 1.55);
    let mut slab_c_hollow = slab_c_top.clone();
    if let Some(c_atom) = slab_c_hollow.atoms.last_mut() {
        c_atom.position[0] += 1.35;
        c_atom.position[1] += 0.78;
        c_atom.position[2] -= 0.35;
    }
    ensure_clearance(&mut slab_c_hollow, 1.55);
    let mut slab_h = add_adsorbate_on_top(&frozen_slab, "H", 1.55);
    ensure_clearance(&mut slab_h, 1.25);
    (slab_c_top, slab_c_hollow, slab_h)
}

#[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
fn assemble_adsorption_thermo(
    e_slab: f64,
    e_slab_c: f64,
    e_slab_h: f64,
    e_c_ref: f64,
    e_h2: f64,
    material_class: &str,
    temperature_k: f64,
) -> AdsorptionThermochemistry {
    use crate::utils::bep_activation_energy;
    let e_h_ref = 0.5 * e_h2;
    let de_c_ev = e_slab_c - e_slab - e_c_ref;
    let de_h_ev = e_slab_h - e_slab - e_h_ref;
    let coking_index_ev = de_c_ev - 2.0 * de_h_ev;
    let t_op = temperature_k.max(298.15);
    // Harmonic ZPE + gas-phase translational/rotational entropy corrections:
    // ΔZPE_H = ZPE(H*) - 0.5*ZPE(H2) ≈ +0.030 eV; -TΔS_H ≈ +0.00068*T (0.5*S_H2 loss)
    // ΔZPE_C = ZPE(C*) - ZPE(graphene) ≈ -0.085 eV; -TΔS_C ≈ -0.00005*T
    let dg_h_ev = de_h_ev + 0.030 + 0.00068 * t_op;
    let dg_c_ev = de_c_ev - 0.085 - 0.00005 * t_op;
    let dg_coking_index_ev = dg_c_ev - 2.0 * dg_h_ev;
    let delta_e_ch3_h = (0.25 * (de_c_ev - 3.5) + de_h_ev).clamp(-1.0, 1.0);
    let raw_bep = bep_activation_energy(delta_e_ch3_h, 0.87, 0.75, Some(material_class), true);
    let overbinding_penalty = if de_h_ev < -0.35 {
        0.55 * (-0.35 - de_h_ev)
    } else {
        0.0
    };
    let e_act_bep_ev = (raw_bep.max(0.45) + overbinding_penalty).clamp(0.45, 2.55);
    AdsorptionThermochemistry {
        e_slab_ev: e_slab,
        de_c_ev,
        de_h_ev,
        coking_index_ev,
        temperature_k: t_op,
        dg_c_ev,
        dg_h_ev,
        dg_coking_index_ev,
        e_act_bep_ev,
    }
}

/// Evaluate `ΔE_C`, `ΔE_H`, `ΔG(T)` at `temperature_k` `[K]` across multiple slabs in lock-step
/// batched ONNX relaxations (`3 * slabs.len()` adsorbate probes).
pub fn evaluate_adsorption_thermochemistry_onnx_batch(
    onnx_path: &Path,
    slabs: &[(&Structure, f64, &str)],
    model_name: &str,
    temperature_k: f64,
) -> Result<Vec<AdsorptionThermochemistry>, MlipError> {
    if !onnx_path.is_file() {
        return Err(MlipError::CheckpointNotFound(onnx_path.display().to_string()));
    }
    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    {
        use crate::screening::relaxation::{relax_structures_onnx_batch, RelaxationConfig};
        if slabs.is_empty() {
            return Ok(Vec::new());
        }
        let (e_c_ref, e_h2) = cached_gas_references(onnx_path, model_name)?;
        let relax_ads_cfg = RelaxationConfig {
            max_steps: 6,
            fmax_ev_a: 0.10,
            ..RelaxationConfig::default()
        };
        let mut all_probes: Vec<Structure> = Vec::with_capacity(slabs.len() * 3);
        for &(slab, _, _) in slabs {
            let (ct, ch, sh) = build_adsorption_probe_slabs(slab);
            all_probes.push(ct);
            all_probes.push(ch);
            all_probes.push(sh);
        }
        let probe_refs: Vec<&Structure> = all_probes.iter().collect();
        let cfgs = vec![relax_ads_cfg; all_probes.len()];
        let results = relax_structures_onnx_batch(onnx_path, &probe_refs, model_name, &cfgs);
        let mut out = Vec::with_capacity(slabs.len());
        for (idx, &(_, e_slab, mat_class)) in slabs.iter().enumerate() {
            let e_c_top = results[3 * idx]
                .as_ref()
                .map(|r| r.final_energy_ev)
                .unwrap_or(e_slab);
            let e_c_hollow = results[3 * idx + 1]
                .as_ref()
                .map(|r| r.final_energy_ev)
                .unwrap_or(e_c_top);
            let e_slab_h = results[3 * idx + 2]
                .as_ref()
                .map(|r| r.final_energy_ev)
                .unwrap_or(e_slab);
            out.push(assemble_adsorption_thermo(
                e_slab,
                e_c_top.min(e_c_hollow),
                e_slab_h,
                e_c_ref,
                e_h2,
                mat_class,
                temperature_k,
            ));
        }
        Ok(out)
    }
    #[cfg(not(any(feature = "mlip-ort", feature = "mlip-ort-cuda")))]
    {
        let _ = (slabs, model_name, temperature_k);
        Err(MlipError::NotCompiledWithMlipOrt)
    }
}

/// Evaluate `ΔE_C`, `ΔE_H`, `ΔG(T)` at `temperature_k` `[K]`, coking index, and BEP activation barrier.
pub fn evaluate_adsorption_thermochemistry_onnx_at_temp(
    onnx_path: &Path,
    slab: &Structure,
    material_class: &str,
    model_name: &str,
    temperature_k: f64,
) -> Result<AdsorptionThermochemistry, MlipError> {
    if !onnx_path.is_file() {
        return Err(MlipError::CheckpointNotFound(onnx_path.display().to_string()));
    }

    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    {
        use crate::screening::relaxation::{relax_structure_onnx, RelaxationConfig};
        let e_slab = evaluate_esen_onnx(onnx_path, slab, model_name)?.total_energy_ev;
        if model_supports_batching(onnx_path) {
            let mut batch_res = evaluate_adsorption_thermochemistry_onnx_batch(
                onnx_path,
                &[(slab, e_slab, material_class)],
                model_name,
                temperature_k,
            )?;
            return Ok(batch_res.remove(0));
        }
        let (e_c_ref, e_h2) = cached_gas_references(onnx_path, model_name)?;
        let relax_ads_cfg = RelaxationConfig {
            max_steps: 6,
            fmax_ev_a: 0.10,
            ..RelaxationConfig::default()
        };
        let (slab_c_top, slab_c_hollow, slab_h) = build_adsorption_probe_slabs(slab);
        let eval_ads_energy = |st: &Structure, fallback: f64| -> f64 {
            relax_structure_onnx(onnx_path, st, model_name, &relax_ads_cfg)
                .map(|r| r.final_energy_ev)
                .unwrap_or_else(|_| {
                    evaluate_esen_onnx(onnx_path, st, model_name)
                        .map(|e| e.total_energy_ev)
                        .unwrap_or(fallback)
                })
        };
        let (e_c_top, e_c_hollow, e_slab_h) = if default_mlip_stream_count() > 1 {
            let ((ct, ch), sh) = rayon::join(
                || {
                    rayon::join(
                        || eval_ads_energy(&slab_c_top, e_slab),
                        || eval_ads_energy(&slab_c_hollow, f64::INFINITY),
                    )
                },
                || eval_ads_energy(&slab_h, e_slab),
            );
            (ct, if ch.is_finite() { ch } else { ct }, sh)
        } else {
            let ct = eval_ads_energy(&slab_c_top, e_slab);
            let ch = eval_ads_energy(&slab_c_hollow, ct);
            let sh = eval_ads_energy(&slab_h, e_slab);
            (ct, ch, sh)
        };
        Ok(assemble_adsorption_thermo(
            e_slab,
            e_c_top.min(e_c_hollow),
            e_slab_h,
            e_c_ref,
            e_h2,
            material_class,
            temperature_k,
        ))
    }
    #[cfg(not(any(feature = "mlip-ort", feature = "mlip-ort-cuda")))]
    {
        let _ = (slab, material_class, model_name, temperature_k);
        Err(MlipError::NotCompiledWithMlipOrt)
    }
}

#[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
fn with_ort_session<R, F>(onnx_path: &Path, f: F) -> Result<R, MlipError>
where
    F: FnOnce(&mut ort::session::Session) -> Result<R, MlipError>,
{
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::{Condvar, Mutex, OnceLock};

    struct SessionPool {
        max_sessions: usize,
        idle: HashMap<PathBuf, Vec<ort::session::Session>>,
        created: HashMap<PathBuf, usize>,
    }

    static ORT_ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();
    let env = ORT_ENV
        .get_or_init(|| {
            #[cfg(feature = "mlip-ort-cuda")]
            {
                if let Ok(dylib_path) = std::env::var("ORT_DYLIB_PATH") {
                    return ort::init_from(&dylib_path)
                        .map_err(|e| e.to_string())?
                        .build()
                        .map_err(|e| e.to_string());
                }
            }
            ort::init().build().map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| MlipError::Inference(e.clone()))?;

    static SESSION_POOL: OnceLock<(Mutex<SessionPool>, Condvar)> = OnceLock::new();
    let max_streams = default_mlip_stream_count();
    let (pool_lock, pool_cv) = SESSION_POOL.get_or_init(|| {
        (
            Mutex::new(SessionPool {
                max_sessions: max_streams,
                idle: HashMap::new(),
                created: HashMap::new(),
            }),
            Condvar::new(),
        )
    });
    let cache_key = std::fs::canonicalize(onnx_path).unwrap_or_else(|_| onnx_path.to_path_buf());

    let session = {
        let mut pool = pool_lock
            .lock()
            .map_err(|e| MlipError::Inference(format!("session pool poisoned: {e}")))?;
        loop {
            if let Some(sess) = pool.idle.get_mut(&cache_key).and_then(|v| v.pop()) {
                break sess;
            }
            let count = pool.created.get(&cache_key).copied().unwrap_or(0);
            if count < pool.max_sessions {
                pool.created.insert(cache_key.clone(), count + 1);
                drop(pool);
                // Keep intra_threads = 1 by default: ORT's multi-threaded CPU ScatterND
                // has non-atomic reduction races on eSEN message-passing graphs.
                let intra_threads = std::env::var("HYDROGEN_ORT_THREADS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1);
                #[allow(unused_mut)]
                let mut builder = ort::session::Session::builder(env)
                    .map_err(|e| MlipError::Inference(e.to_string()))?
                    .with_intra_threads(intra_threads)
                    .map_err(|e| MlipError::Inference(e.to_string()))?;
                #[cfg(feature = "mlip-ort-cuda")]
                let mut builder = builder
                    .with_parallel_execution(false)
                    .map_err(|e| MlipError::Inference(e.to_string()))?
                    .with_execution_providers([
                        ort::ep::CUDA::default()
                            .with_tf32(true)
                            .with_prefer_nhwc(true)
                            .with_fuse_conv_bias(true)
                            .with_conv_algorithm_search(
                                ort::ep::cuda::ConvAlgorithmSearch::Heuristic,
                            )
                            .with_arena_extend_strategy(
                                ort::ep::ArenaExtendStrategy::SameAsRequested,
                            )
                            .build()
                            .error_on_failure(),
                    ])
                    .map_err(|e| MlipError::Inference(e.to_string()))?;
                match builder.commit_from_file(onnx_path) {
                    Ok(sess) => break sess,
                    Err(e) => {
                        if let Ok(mut p) = pool_lock.lock() {
                            if let Some(c) = p.created.get_mut(&cache_key) {
                                *c = c.saturating_sub(1);
                            }
                            pool_cv.notify_one();
                        }
                        return Err(MlipError::Inference(e.to_string()));
                    }
                }
            }
            pool = pool_cv
                .wait(pool)
                .map_err(|e| MlipError::Inference(format!("session pool wait poisoned: {e}")))?;
        }
    };

    struct PoolReturnGuard<'a> {
        key: PathBuf,
        session: Option<ort::session::Session>,
        lock: &'a Mutex<SessionPool>,
        cv: &'a Condvar,
    }
    impl Drop for PoolReturnGuard<'_> {
        fn drop(&mut self) {
            if let Some(sess) = self.session.take() {
                if let Ok(mut pool) = self.lock.lock() {
                    pool.idle.entry(self.key.clone()).or_default().push(sess);
                    self.cv.notify_one();
                }
            }
        }
    }
    let mut guard = PoolReturnGuard {
        key: cache_key,
        session: Some(session),
        lock: pool_lock,
        cv: pool_cv,
    };
    f(guard.session.as_mut().expect("session checked out"))
}

/// Return `true` if `onnx_path` exposes batched disjoint-graph inputs (`"batch"`).
pub fn model_supports_batching(onnx_path: &Path) -> bool {
    if !onnx_path.is_file() {
        return false;
    }
    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    {
        use std::collections::HashMap;
        use std::path::PathBuf;
        use std::sync::{Mutex, OnceLock};

        static BATCH_CAP_CACHE: OnceLock<Mutex<HashMap<PathBuf, bool>>> = OnceLock::new();
        let key = std::fs::canonicalize(onnx_path).unwrap_or_else(|_| onnx_path.to_path_buf());
        let cache = BATCH_CAP_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(flag) = cache.lock().ok().and_then(|g| g.get(&key).copied()) {
            return flag;
        }
        let has_batch = with_ort_session(onnx_path, |sess| {
            Ok(sess.inputs().iter().any(|i| i.name() == "batch"))
        })
        .unwrap_or(false);
        if let Ok(mut g) = cache.lock() {
            g.insert(key, has_batch);
        }
        has_batch
    }
    #[cfg(not(any(feature = "mlip-ort", feature = "mlip-ort-cuda")))]
    {
        false
    }
}

#[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
struct PackedGraphBatch {
    n_graphs: usize,
    n_atoms: usize,
    n_edges: usize,
    atomic_numbers: Vec<i64>,
    positions: Vec<f32>,
    cells: Vec<f32>,
    batch: Vec<i64>,
    natoms: Vec<i64>,
    edge_index: Vec<i64>,
    cell_offsets: Vec<f32>,
    nedges: Vec<i64>,
}

#[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
fn pack_periodic_graph_batch(structures: &[&Structure], cutoff_a: f64) -> PackedGraphBatch {
    let cutoff2 = cutoff_a * cutoff_a;
    let total_atoms: usize = structures.iter().map(|s| s.atoms.len()).sum();
    let mut atomic_numbers = Vec::with_capacity(total_atoms);
    let mut positions = Vec::with_capacity(total_atoms * 3);
    let mut cells = Vec::with_capacity(structures.len() * 9);
    let mut batch = Vec::with_capacity(total_atoms);
    let mut natoms = Vec::with_capacity(structures.len());
    let mut src_all = Vec::with_capacity(total_atoms * 48);
    let mut dst_all = Vec::with_capacity(total_atoms * 48);
    let mut cell_offsets = Vec::with_capacity(total_atoms * 48 * 3);
    let mut nedges = Vec::with_capacity(structures.len());

    let mut atom_offset = 0i64;
    for (b_idx, st) in structures.iter().enumerate() {
        let n = st.atoms.len();
        natoms.push(n as i64);
        for row in &st.cell {
            cells.extend_from_slice(&[row[0] as f32, row[1] as f32, row[2] as f32]);
        }
        for a in &st.atoms {
            atomic_numbers.push(atomic_number(&a.symbol));
            positions.extend_from_slice(&[
                a.position[0] as f32,
                a.position[1] as f32,
                a.position[2] as f32,
            ]);
            batch.push(b_idx as i64);
        }
        let mut cart_shifts = Vec::with_capacity(125);
        for si in -2..=2 {
            for sj in -2..=2 {
                for sk in -2..=2 {
                    let s = [si as f64, sj as f64, sk as f64];
                    let cx = s[0] * st.cell[0][0] + s[1] * st.cell[1][0] + s[2] * st.cell[2][0];
                    let cy = s[0] * st.cell[0][1] + s[1] * st.cell[1][1] + s[2] * st.cell[2][1];
                    let cz = s[0] * st.cell[0][2] + s[1] * st.cell[1][2] + s[2] * st.cell[2][2];
                    cart_shifts.push(([si as f32, sj as f32, sk as f32], [cx, cy, cz]));
                }
            }
        }
        let mut e_cnt = 0i64;
        for i in 0..n {
            let pi = st.atoms[i].position;
            for j in 0..n {
                let pj = st.atoms[j].position;
                let base_dx = pj[0] - pi[0];
                let base_dy = pj[1] - pi[1];
                let base_dz = pj[2] - pi[2];
                for &(frac_s, cs) in &cart_shifts {
                    let dx = base_dx + cs[0];
                    let dy = base_dy + cs[1];
                    let dz = base_dz + cs[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 > 1e-8 && d2 <= cutoff2 {
                        src_all.push(atom_offset + j as i64);
                        dst_all.push(atom_offset + i as i64);
                        cell_offsets.extend_from_slice(&frac_s);
                        e_cnt += 1;
                    }
                }
            }
        }
        nedges.push(e_cnt);
        atom_offset += n as i64;
    }
    let n_edges = src_all.len();
    let mut edge_index = Vec::with_capacity(n_edges * 2);
    edge_index.extend_from_slice(&src_all);
    edge_index.extend_from_slice(&dst_all);
    PackedGraphBatch {
        n_graphs: structures.len(),
        n_atoms: total_atoms,
        n_edges,
        atomic_numbers,
        positions,
        cells,
        batch,
        natoms,
        edge_index,
        cell_offsets,
        nedges,
    }
}

#[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
fn extract_f64_vec(val: &ort::value::DynValue) -> Result<Vec<f64>, MlipError> {
    if let Ok((_, data)) = val.try_extract_tensor::<f32>() {
        return Ok(data.iter().map(|&v| v as f64).collect());
    }
    if let Ok((_, data)) = val.try_extract_tensor::<f64>() {
        return Ok(data.to_vec());
    }
    Err(MlipError::Inference(
        "unsupported output tensor dtype (expected f32 or f64)".to_owned(),
    ))
}

#[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
fn evaluate_batched_chunk(
    onnx_path: &Path,
    structures: &[&Structure],
    model_name: &str,
) -> Result<Vec<MlipEvaluation>, MlipError> {
    use ort::value::{DynValue, Tensor};
    let cutoff = std::env::var("HYDROGEN_ESEN_CUTOFF_A")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(6.0);
    let packed = pack_periodic_graph_batch(structures, cutoff);
    with_ort_session(onnx_path, |session| {
        let mut feed: Vec<(String, DynValue)> = Vec::with_capacity(8);
        feed.push((
            "atomic_numbers".to_owned(),
            Tensor::from_array(([packed.n_atoms], packed.atomic_numbers.clone()))
                .map_err(|e| MlipError::Inference(e.to_string()))?
                .into_dyn(),
        ));
        feed.push((
            "positions".to_owned(),
            Tensor::from_array(([packed.n_atoms, 3], packed.positions.clone()))
                .map_err(|e| MlipError::Inference(e.to_string()))?
                .into_dyn(),
        ));
        feed.push((
            "cell".to_owned(),
            Tensor::from_array(([packed.n_graphs, 3, 3], packed.cells.clone()))
                .map_err(|e| MlipError::Inference(e.to_string()))?
                .into_dyn(),
        ));
        feed.push((
            "batch".to_owned(),
            Tensor::from_array(([packed.n_atoms], packed.batch.clone()))
                .map_err(|e| MlipError::Inference(e.to_string()))?
                .into_dyn(),
        ));
        feed.push((
            "natoms".to_owned(),
            Tensor::from_array(([packed.n_graphs], packed.natoms.clone()))
                .map_err(|e| MlipError::Inference(e.to_string()))?
                .into_dyn(),
        ));
        feed.push((
            "edge_index".to_owned(),
            Tensor::from_array(([2usize, packed.n_edges], packed.edge_index.clone()))
                .map_err(|e| MlipError::Inference(e.to_string()))?
                .into_dyn(),
        ));
        feed.push((
            "cell_offsets".to_owned(),
            Tensor::from_array(([packed.n_edges, 3], packed.cell_offsets.clone()))
                .map_err(|e| MlipError::Inference(e.to_string()))?
                .into_dyn(),
        ));
        feed.push((
            "nedges".to_owned(),
            Tensor::from_array(([packed.n_graphs], packed.nedges.clone()))
                .map_err(|e| MlipError::Inference(e.to_string()))?
                .into_dyn(),
        ));

        let outputs = session
            .run(feed)
            .map_err(|e| MlipError::Inference(e.to_string()))?;
        let energy_val = outputs
            .get("energy")
            .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
            .ok_or_else(|| MlipError::Inference("ONNX model returned no outputs".to_owned()))?;
        let energies = extract_f64_vec(energy_val)?;
        let forces_flat = outputs
            .get("forces")
            .or_else(|| (outputs.len() > 1).then(|| &outputs[1]))
            .map(extract_f64_vec)
            .transpose()?;

        let mut out = Vec::with_capacity(structures.len());
        let mut atom_off = 0usize;
        for (i, st) in structures.iter().enumerate() {
            let n = st.atoms.len();
            let mut forces_ev_a = vec![[0.0, 0.0, 0.0]; n];
            if let Some(ref flat) = forces_flat {
                for (a, chunk) in flat[atom_off * 3..(atom_off + n) * 3]
                    .chunks_exact(3)
                    .enumerate()
                {
                    forces_ev_a[a] = [chunk[0], chunk[1], chunk[2]];
                }
            }
            out.push(MlipEvaluation {
                total_energy_ev: energies.get(i).copied().unwrap_or(0.0),
                forces_ev_a,
                model_name: model_name.to_owned(),
                backend: "onnxruntime_batched".to_owned(),
            });
            atom_off += n;
        }
        Ok(out)
    })
}

/// Evaluate an exported eSen / FAIRChem `.onnx` model on a batch of `structures`.
/// Uses disjoint-graph batching (chunked by `HYDROGEN_ESEN_BATCH_SIZE`, default `32`)
/// when the model exposes a `"batch"` input, and falls back to single-structure calls otherwise.
pub fn evaluate_esen_onnx_batch(
    onnx_path: &Path,
    structures: &[&Structure],
    model_name: &str,
) -> Result<Vec<MlipEvaluation>, MlipError> {
    if !onnx_path.is_file() {
        return Err(MlipError::CheckpointNotFound(onnx_path.display().to_string()));
    }
    if structures.is_empty() {
        return Ok(Vec::new());
    }
    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    {
        if !model_supports_batching(onnx_path) {
            if default_mlip_stream_count() > 1 && structures.len() > 1 {
                use rayon::prelude::*;
                return structures
                    .par_iter()
                    .map(|st| evaluate_esen_onnx(onnx_path, st, model_name))
                    .collect();
            }
            return structures
                .iter()
                .map(|st| evaluate_esen_onnx(onnx_path, st, model_name))
                .collect();
        }
        let max_batch = std::env::var("HYDROGEN_ESEN_BATCH_SIZE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| (default_mlip_stream_count() * 6).clamp(8, 64))
            .max(1);
        let max_batch_atoms = std::env::var("HYDROGEN_ESEN_MAX_BATCH_ATOMS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(512)
            .max(16);
        let mut chunks: Vec<&[&Structure]> = Vec::new();
        let mut start = 0usize;
        while start < structures.len() {
            let mut end = start;
            let mut atom_sum = 0usize;
            while end < structures.len() && (end - start) < max_batch {
                let n = structures[end].atoms.len();
                if end > start && atom_sum + n > max_batch_atoms {
                    break;
                }
                atom_sum += n;
                end += 1;
            }
            chunks.push(&structures[start..end]);
            start = end;
        }
        if chunks.len() == 1 {
            return evaluate_batched_chunk(onnx_path, chunks[0], model_name);
        }
        // Default to 1 session for batched runs so multiple large ORT arenas do not compete for VRAM.
        let batch_streams = std::env::var("HYDROGEN_ORT_BATCH_STREAMS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1)
            .min(chunks.len());
        let chunk_results: Result<Vec<Vec<MlipEvaluation>>, MlipError> = if batch_streams > 1 {
            use rayon::prelude::*;
            if let Ok(pool) = rayon::ThreadPoolBuilder::new()
                .num_threads(batch_streams)
                .build()
            {
                pool.install(|| {
                    chunks
                        .par_iter()
                        .map(|c| evaluate_batched_chunk(onnx_path, c, model_name))
                        .collect()
                })
            } else {
                chunks
                    .iter()
                    .map(|c| evaluate_batched_chunk(onnx_path, c, model_name))
                    .collect()
            }
        } else {
            chunks
                .iter()
                .map(|c| evaluate_batched_chunk(onnx_path, c, model_name))
                .collect()
        };
        Ok(chunk_results?.into_iter().flatten().collect())
    }
    #[cfg(not(any(feature = "mlip-ort", feature = "mlip-ort-cuda")))]
    {
        let _ = (structures, model_name);
        Err(MlipError::NotCompiledWithMlipOrt)
    }
}

/// Evaluate an exported eSen / FAIRChem `.onnx` model on `structure`.
pub fn evaluate_esen_onnx(
    onnx_path: &Path,
    structure: &Structure,
    model_name: &str,
) -> Result<MlipEvaluation, MlipError> {
    if !onnx_path.is_file() {
        return Err(MlipError::CheckpointNotFound(onnx_path.display().to_string()));
    }
    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    {
        if model_supports_batching(onnx_path) {
            let mut v = evaluate_batched_chunk(onnx_path, &[structure], model_name)?;
            return Ok(v.remove(0));
        }
        use ort::value::{DynValue, Tensor};
        let n_atoms = structure.atoms.len();
        let atomic_nums: Vec<i64> = structure
            .atoms
            .iter()
            .map(|a| atomic_number(&a.symbol))
            .collect();
        let positions_f32: Vec<f32> = structure
            .atoms
            .iter()
            .flat_map(|a| [a.position[0] as f32, a.position[1] as f32, a.position[2] as f32])
            .collect();
        let cell_f32: Vec<f32> = structure
            .cell
            .iter()
            .flat_map(|row| [row[0] as f32, row[1] as f32, row[2] as f32])
            .collect();

        with_ort_session(onnx_path, |session| {
            let mut feed: Vec<(String, DynValue)> = Vec::new();
            for inp in session.inputs() {
                let name = inp.name();
                match name {
                    "atomic_numbers" | "numbers" | "z" => {
                        let t = Tensor::from_array(([n_atoms], atomic_nums.clone()))
                            .map_err(|e| MlipError::Inference(e.to_string()))?;
                        feed.push((name.to_owned(), t.into_dyn()));
                    }
                    "positions" | "pos" | "coords" => {
                        let t = Tensor::from_array(([n_atoms, 3], positions_f32.clone()))
                            .map_err(|e| MlipError::Inference(e.to_string()))?;
                        feed.push((name.to_owned(), t.into_dyn()));
                    }
                    "cell" => {
                        let t = Tensor::from_array(([3usize, 3usize], cell_f32.clone()))
                            .map_err(|e| MlipError::Inference(e.to_string()))?;
                        feed.push((name.to_owned(), t.into_dyn()));
                    }
                    _ => {}
                }
            }

            let outputs = session
                .run(feed)
                .map_err(|e| MlipError::Inference(e.to_string()))?;
            let energy_val = outputs
                .get("energy")
                .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
                .ok_or_else(|| MlipError::Inference("ONNX model returned no outputs".to_owned()))?;
            let energy_vec = extract_f64_vec(energy_val)?;
            let total_energy_ev = energy_vec.first().copied().unwrap_or(0.0);

            let mut forces_ev_a = vec![[0.0, 0.0, 0.0]; n_atoms];
            if let Some(forces_val) = outputs
                .get("forces")
                .or_else(|| (outputs.len() > 1).then(|| &outputs[1]))
            {
                let flat = extract_f64_vec(forces_val)?;
                for (i, chunk) in flat.chunks_exact(3).take(n_atoms).enumerate() {
                    forces_ev_a[i] = [chunk[0], chunk[1], chunk[2]];
                }
            }

            Ok(MlipEvaluation {
                total_energy_ev,
                forces_ev_a,
                model_name: model_name.to_owned(),
                backend: "onnxruntime".to_owned(),
            })
        })
    }
    #[cfg(not(any(feature = "mlip-ort", feature = "mlip-ort-cuda")))]
    {
        let _ = (structure, model_name);
        Err(MlipError::NotCompiledWithMlipOrt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screening::structure_builders::build_fcc111_slab;

    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    #[test]
    fn bundled_esen_sm_onnx_evaluates_ni_slab() {
        let model_path = Path::new("models/esen_sm.onnx");
        assert!(
            model_path.is_file(),
            "expected bundled ONNX model at {}",
            model_path.display()
        );
        let slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).expect("build Ni slab");
        let res = evaluate_esen_onnx(model_path, &slab, "eSen-SM").expect("evaluate eSen ONNX");
        assert_eq!(res.model_name, "eSen-SM");
        assert_eq!(res.backend, "onnxruntime");
        assert!(res.total_energy_ev.is_finite(), "energy must be finite");
        // Reference from FAIRChem `esen-md-direct-all-oc25` (`unit.predict`) on
        // ASE fcc111("Ni", size=(2, 2, 3), vacuum=12.0) is -58.310684 eV.
        assert!(
            (res.total_energy_ev - (-58.310684)).abs() < 0.12,
            "expected eSen-MD Ni(111) energy within 0.12 eV of -58.310684 eV, got {}",
            res.total_energy_ev
        );
        assert_eq!(res.forces_ev_a.len(), slab.atoms.len());
        let max_force = res
            .forces_ev_a
            .iter()
            .flat_map(|f| f.iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(
            max_force > 1e-3,
            "expected non-zero direct forces on Ni(111) slab, got max |F| = {max_force}"
        );
        for f in &res.forces_ev_a {
            assert!(
                f[0].is_finite() && f[1].is_finite() && f[2].is_finite(),
                "force components must be finite: {f:?}"
            );
        }
    }

    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    #[test]
    fn batched_esen_sm_onnx_matches_reference_if_present() {
        let model_path = Path::new("models/esen_sm_batched.onnx");
        if !model_path.is_file() {
            return;
        }
        assert!(model_supports_batching(model_path));
        let ni = build_fcc111_slab("Ni", 2, 2, 3, 12.0).expect("Ni");
        let pt = build_fcc111_slab("Pt", 2, 2, 3, 12.0).expect("Pt");
        let res = evaluate_esen_onnx_batch(model_path, &[&ni, &pt], "eSen-SM-Batched")
            .expect("batched eval");
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].backend, "onnxruntime_batched");
        assert!((res[0].total_energy_ev - (-58.310684)).abs() < 0.12);
        assert!((res[1].total_energy_ev - (-69.60009)).abs() < 0.12);
    }

    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    #[test]
    fn bundled_esen_sm_onnx_multi_material_parity() {
        use crate::screening::structure_builders::Atom;
        let model_path = Path::new("models/esen_sm.onnx");

        let pt_slab = build_fcc111_slab("Pt", 2, 2, 3, 12.0).expect("Pt");
        let ni_slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).expect("Ni");
        let pd_slab = build_fcc111_slab("Pd", 2, 2, 3, 12.0).expect("Pd");
        let cu_slab = build_fcc111_slab("Cu", 2, 2, 3, 12.0).expect("Cu");

        let mut ni3pt = ni_slab.clone();
        if let Some(last) = ni3pt.atoms.last_mut() {
            last.symbol = "Pt".to_owned();
        }

        let mut ni_h = ni_slab.clone();
        let top = ni_h
            .atoms
            .iter()
            .max_by(|a, b| a.position[2].total_cmp(&b.position[2]))
            .expect("top Ni")
            .position;
        ni_h.atoms.push(Atom {
            symbol: "H".to_owned(),
            position: [top[0], top[1], top[2] + 1.5],
            fixed: false,
            magmom: 0.0,
        });

        let cases = [
            ("Pt(111)", pt_slab, -69.60009_f64),
            ("Ni(111)+H*", ni_h, -61.95749_f64),
            ("Ni3Pt(111)", ni3pt, -59.85457_f64),
            ("Ni(111)", ni_slab, -58.31068_f64),
            ("Pd(111)", pd_slab, -58.12849_f64),
            ("Cu(111)", cu_slab, -41.33845_f64),
        ];

        let mut energies = Vec::with_capacity(cases.len());
        for (label, slab, ref_e) in &cases {
            let res = evaluate_esen_onnx(model_path, slab, "eSen-MD-Direct")
                .unwrap_or_else(|e| panic!("evaluate {label} failed: {e}"));
            assert!(
                (res.total_energy_ev - ref_e).abs() < 0.12,
                "{label}: expected within 0.12 eV of {ref_e} eV, got {} eV",
                res.total_energy_ev
            );
            let max_f = res
                .forces_ev_a
                .iter()
                .flat_map(|f| f.iter())
                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
            assert!(max_f > 1e-3, "{label}: expected non-zero direct forces, got {max_f}");
            println!("  {label}: got {:.6} eV (ref {ref_e:.5} eV), max|F|={max_f:.4} eV/A", res.total_energy_ev);
            energies.push((*label, res.total_energy_ev));
        }

        assert!(energies[0].1 < energies[1].1, "Pt < Ni+H*: {energies:?}");
        assert!(energies[1].1 < energies[2].1, "Ni+H* < Ni3Pt: {energies:?}");
        assert!(energies[2].1 < energies[3].1, "Ni3Pt < Ni: {energies:?}");
        assert!(energies[3].1 < energies[5].1, "Ni < Cu: {energies:?}");
    }

    #[cfg(any(feature = "mlip-ort", feature = "mlip-ort-cuda"))]
    #[test]
    fn bundled_esen_sm_onnx_distinguishes_metals() {
        let model_path = Path::new("models/esen_sm.onnx");
        let ni_slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).expect("build Ni slab");
        let pt_slab = build_fcc111_slab("Pt", 2, 2, 3, 12.0).expect("build Pt slab");
        let ni = evaluate_esen_onnx(model_path, &ni_slab, "eSen-SM").expect("evaluate Ni");
        let pt = evaluate_esen_onnx(model_path, &pt_slab, "eSen-SM").expect("evaluate Pt");
        assert!(
            (ni.total_energy_ev - pt.total_energy_ev).abs() > 1e-3,
            "expected distinct energies for Ni ({}) vs Pt ({})",
            ni.total_energy_ev,
            pt.total_energy_ev
        );
    }

    #[test]
    fn missing_onnx_model_returns_checkpoint_not_found() {
        let slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).expect("build Ni slab");
        let err = evaluate_esen_onnx(Path::new("models/does_not_exist.onnx"), &slab, "eSen-SM")
            .expect_err("missing path should error");
        assert!(matches!(err, MlipError::CheckpointNotFound(_)));
    }

    #[cfg(not(any(feature = "mlip-ort", feature = "mlip-ort-cuda")))]
    #[test]
    fn without_mlip_ort_feature_returns_not_compiled() {
        let slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).expect("build Ni slab");
        let err = evaluate_esen_onnx(Path::new("Cargo.toml"), &slab, "eSen-SM")
            .expect_err("non-ort build should error");
        assert!(matches!(err, MlipError::NotCompiledWithMlipOrt));
    }
}
