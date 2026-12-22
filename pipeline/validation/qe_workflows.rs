//! Quantum ESPRESSO (`pw.x`, `neb.x`) pure-Rust input generation, execution, and parsing.

use crate::screening::structure_builders::Structure;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;
use thiserror::Error;

/// Conversion factor from Rydberg (`[Ry]`) to electronvolt (`[eV]`).
pub const RY_TO_EV: f64 = 13.605693122994;

/// Configuration parameters for generating Quantum ESPRESSO `pw.x` input decks.
#[derive(Debug, Clone)]
pub struct QEConfig {
    /// QE calculation mode (e.g., `"scf"`, `"relax"`).
    pub calculation: String,
    /// Prefix used for scratch and wavefunction files.
    pub prefix: String,
    /// Plane-wave kinetic energy cutoff for wavefunctions in `[Ry]`.
    pub ecutwfc_ry: f64,
    /// Kinetic energy cutoff for charge density and potential in `[Ry]`.
    pub ecutrho_ry: f64,
    /// Marzari-Vanderbilt smearing width in `[Ry]`.
    pub degauss_ry: f64,
    /// Monkhorst-Pack k-point grid dimensions `[kx, ky, kz]`.
    pub k_points: [usize; 3],
    /// Directory containing UPF pseudopotential files.
    pub pseudo_dir: String,
    /// Spin polarization flag (`1` for non-spin-polarized, `2` for collinear spin-polarized).
    pub nspin: u8,
    /// Self-consistent field convergence threshold in `[Ry]`.
    pub conv_thr: f64,
    /// SCF charge-density mixing factor.
    pub mixing_beta: f64,
    /// Optional maximum ionic BFGS steps for `relax` calculations (`QE_NSTEP`).
    pub nstep: Option<usize>,
    /// Optional force convergence threshold in `[Ry/bohr]` for `relax` (`QE_FORC_CONV_THR`).
    pub forc_conv_thr: Option<f64>,
    /// Optional QE `disk_io` override (e.g. `"low"` when saving wavefunctions for a warmup restart).
    pub disk_io: Option<String>,
    /// Optional QE `startingwfc` override (e.g. `"file"` for `nspin = 1 -> 2` warmup restarts).
    pub startingwfc: Option<String>,
}

impl Default for QEConfig {
    fn default() -> Self {
        let pseudo_dir = std::env::var("QE_PSEUDO_DIR")
            .or_else(|_| std::env::var("ESPRESSO_PSEUDO"))
            .unwrap_or_else(|_| "./pseudos".to_owned());
        let calculation = std::env::var("QE_CALCULATION").unwrap_or_else(|_| "relax".to_owned());
        let ecutwfc_ry = std::env::var("QE_ECUTWFC")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(45.0);
        let ecutrho_ry = std::env::var("QE_ECUTRHO")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(ecutwfc_ry * 8.0);
        let k_points = std::env::var("QE_KPOINTS")
            .ok()
            .and_then(|s| {
                let parts: Vec<usize> = s
                    .split_whitespace()
                    .filter_map(|p| p.parse::<usize>().ok())
                    .collect();
                (parts.len() == 3).then(|| [parts[0], parts[1], parts[2]])
            })
            .unwrap_or([4, 4, 1]);
        let nspin = std::env::var("QE_NSPIN")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .filter(|&v| v == 1 || v == 2)
            .unwrap_or(2);
        let conv_thr = std::env::var("QE_CONV_THR")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(1.0e-6);
        let mixing_beta = std::env::var("QE_MIXING_BETA")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.3);
        let nstep = std::env::var("QE_NSTEP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0);
        let forc_conv_thr = std::env::var("QE_FORC_CONV_THR")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|&v| v > 0.0);
        Self {
            calculation,
            prefix: "hydrogen_cat".to_owned(),
            ecutwfc_ry,
            ecutrho_ry,
            degauss_ry: 0.020,
            k_points,
            pseudo_dir,
            nspin,
            conv_thr,
            mixing_beta,
            nstep,
            forc_conv_thr,
            disk_io: None,
            startingwfc: None,
        }
    }
}

/// Parsed convergence flags and energies extracted from Quantum ESPRESSO `pw.x` stdout.
#[derive(Debug, Clone, PartialEq)]
pub struct QEParseResult {
    /// Whether electronic SCF convergence was reported (false if any SCF step failed to converge).
    pub converged: bool,
    /// Whether ionic BFGS relaxation converged (`bfgs converged` observed; `false` for `scf` or unconverged `relax`).
    pub ionic_converged: bool,
    /// Whether `JOB DONE.` was observed in output.
    pub job_done: bool,
    /// Final total energy in `[Ry]`, if present.
    pub total_energy_ry: Option<f64>,
    /// Final total energy converted to `[eV]`, if present.
    pub total_energy_ev: Option<f64>,
    /// Fermi energy in `[eV]`, if present.
    pub fermi_energy_ev: Option<f64>,
}

/// Errors returned when preparing or executing Quantum ESPRESSO `pw.x` jobs.
#[derive(Debug, Error)]
pub enum QEError {
    /// Filesystem or subprocess I/O failure.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    /// `pw.x` process exited with a non-zero exit status.
    #[error("pw.x exited with code {code}: {stderr}")]
    ExecutionFailed {
        /// Process exit code (or `-1` if unavailable).
        code: i32,
        /// Standard error output captured from `pw.x`.
        stderr: String,
    },
}

/// Return the standard atomic mass in `[amu]` for chemical `symbol` (defaulting to `50.0` if unlisted).
pub fn atomic_mass_amu(symbol: &str) -> f64 {
    match symbol {
        "H" => 1.008, "He" => 4.0026, "Li" => 6.94, "Be" => 9.0122, "B" => 10.81,
        "C" => 12.011, "N" => 14.007, "O" => 15.999, "F" => 18.998, "Ne" => 20.180,
        "Na" => 22.990, "Mg" => 24.305, "Al" => 26.982, "Si" => 28.085, "P" => 30.974,
        "S" => 32.06, "Cl" => 35.45, "Ar" => 39.948, "K" => 39.098, "Ca" => 40.078,
        "Sc" => 44.956, "Ti" => 47.867, "V" => 50.942, "Cr" => 51.996, "Mn" => 54.938,
        "Fe" => 55.845, "Co" => 58.933, "Ni" => 58.693, "Cu" => 63.546, "Zn" => 65.38,
        "Ga" => 69.723, "Ge" => 72.630, "As" => 74.922, "Se" => 78.971, "Br" => 79.904,
        "Kr" => 83.798, "Rb" => 85.468, "Sr" => 87.62, "Y" => 88.906, "Zr" => 91.224,
        "Nb" => 92.906, "Mo" => 95.95, "Tc" => 98.0, "Ru" => 101.07, "Rh" => 102.91,
        "Pd" => 106.42, "Ag" => 107.87, "Cd" => 112.41, "In" => 114.82, "Sn" => 118.71,
        "Sb" => 121.76, "Te" => 127.60, "I" => 126.90, "Xe" => 131.29, "Cs" => 132.91,
        "Ba" => 137.33, "La" => 138.91, "Ce" => 140.12, "Pr" => 140.91, "Nd" => 144.24,
        "Pm" => 145.0, "Sm" => 150.36, "Eu" => 151.96, "Gd" => 157.25, "Tb" => 158.93,
        "Dy" => 162.50, "Ho" => 164.93, "Er" => 167.26, "Tm" => 168.93, "Yb" => 173.05,
        "Lu" => 174.97, "Hf" => 178.49, "Ta" => 180.95, "W" => 183.84, "Re" => 186.21,
        "Os" => 190.23, "Ir" => 192.22, "Pt" => 195.08, "Au" => 196.97, "Hg" => 200.59,
        "Tl" => 204.38, "Pb" => 207.2, "Bi" => 208.98, "Po" => 209.0, "At" => 210.0,
        "Rn" => 222.0,
        _ => 50.0,
    }
}

fn resolve_pseudo_filename(sym: &str, pseudo_dir: &str) -> String {
    if let Ok(entries) = std::fs::read_dir(pseudo_dir) {
        let prefix_dot = format!("{sym}.");
        let prefix_under = format!("{sym}_");
        let mut matches: Vec<String> = entries
            .flatten()
            .filter_map(|entry| {
                let s = entry.file_name().to_string_lossy().into_owned();
                ((s.starts_with(&prefix_dot) || s.starts_with(&prefix_under))
                    && s.to_ascii_uppercase().ends_with(".UPF"))
                .then_some(s)
            })
            .collect();
        matches.sort();
        if let Some(first) = matches.into_iter().next() {
            return first;
        }
    }
    match sym {
        "H" => "H.pbe-kjpaw_psl.1.0.0.UPF".to_owned(),
        "C" => "C.pbe-n-kjpaw_psl.1.0.0.UPF".to_owned(),
        "Fe" => "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF".to_owned(),
        "Co" => "Co.pbe-spn-kjpaw_psl.0.3.1.UPF".to_owned(),
        "Ni" => "Ni.pbe-spn-kjpaw_psl.1.0.0.UPF".to_owned(),
        "Cu" => "Cu.pbe-dn-kjpaw_psl.1.0.0.UPF".to_owned(),
        "Pt" => "Pt.pbe-n-kjpaw_psl.1.0.0.UPF".to_owned(),
        _ => format!("{sym}.pbe-n-kjpaw_psl.1.0.0.UPF"),
    }
}

/// Generate a Quantum ESPRESSO `pw.x` input file from a `Structure`.
pub fn render_pw_input(structure: &Structure, cfg: &QEConfig) -> String {
    let species: BTreeSet<&str> = structure.atoms.iter().map(|a| a.symbol.as_str()).collect();
    let mut out = String::new();
    let _ = writeln!(out, "&CONTROL");
    let _ = writeln!(out, "  calculation = '{}',", cfg.calculation);
    let _ = writeln!(out, "  prefix = '{}',", cfg.prefix);
    let _ = writeln!(out, "  pseudo_dir = '{}',", cfg.pseudo_dir);
    let _ = writeln!(out, "  outdir = './tmp',");
    if let Some(ref dio) = cfg.disk_io {
        let _ = writeln!(out, "  disk_io = '{dio}',");
    } else if cfg.calculation == "scf" {
        let _ = writeln!(out, "  disk_io = 'none',");
    }
    let _ = writeln!(out, "  tprnfor = .true.,");
    if cfg.calculation != "scf" {
        if let Some(ns) = cfg.nstep {
            let _ = writeln!(out, "  nstep = {ns},");
        }
        if let Some(ft) = cfg.forc_conv_thr {
            let _ = writeln!(out, "  forc_conv_thr = {ft:.1e},");
        }
    }
    let _ = writeln!(out, "/");
    let _ = writeln!(out, "&SYSTEM");
    let _ = writeln!(out, "  ibrav = 0,");
    let _ = writeln!(out, "  nat = {},", structure.atoms.len());
    let _ = writeln!(out, "  ntyp = {},", species.len());
    let _ = writeln!(out, "  ecutwfc = {:.2},", cfg.ecutwfc_ry);
    let _ = writeln!(out, "  ecutrho = {:.2},", cfg.ecutrho_ry);
    let _ = writeln!(out, "  occupations = 'smearing',");
    let _ = writeln!(out, "  smearing = 'mv',");
    let _ = writeln!(out, "  degauss = {:.4},", cfg.degauss_ry);
    let _ = writeln!(out, "  nspin = {},", cfg.nspin);
    if cfg.nspin == 2 {
        let any_nonzero = species
            .iter()
            .any(|sym| crate::screening::structure_builders::default_magmom(sym) > 0.0);
        for (idx, sym) in species.iter().enumerate() {
            let mut start_mag =
                (crate::screening::structure_builders::default_magmom(sym) / 5.0).clamp(0.0, 0.7);
            if !any_nonzero && idx == 0 {
                // Break spin symmetry for open-shell / non-magnetic species when nspin=2 is explicitly requested.
                start_mag = 0.1;
            }
            let _ = writeln!(out, "  starting_magnetization({}) = {start_mag:.3},", idx + 1);
        }
    }
    let _ = writeln!(out, "/");
    let _ = writeln!(out, "&ELECTRONS");
    let _ = writeln!(out, "  electron_maxstep = 200,");
    let _ = writeln!(out, "  conv_thr = {:.1e},", cfg.conv_thr);
    let mixing_mode = std::env::var("QE_MIXING_MODE").unwrap_or_else(|_| "local-TF".to_owned());
    let _ = writeln!(out, "  mixing_mode = '{mixing_mode}',");
    let _ = writeln!(out, "  mixing_beta = {:.2},", cfg.mixing_beta);
    if cfg.nspin == 2 {
        let _ = writeln!(out, "  mixing_ndim = 12,");
    }
    if let Some(ref swfc) = cfg.startingwfc {
        let _ = writeln!(out, "  startingwfc = '{swfc}',");
    }
    let _ = writeln!(out, "/");
    if cfg.calculation != "scf" {
        let _ = writeln!(out, "&IONS\n/");
    }
    if matches!(cfg.calculation.as_str(), "vc-relax" | "vc-md") {
        let _ = writeln!(out, "&CELL\n/");
    }

    let _ = writeln!(out, "ATOMIC_SPECIES");
    for sym in &species {
        let _ = writeln!(
            out,
            "  {sym:<3} {:8.4} {}",
            atomic_mass_amu(sym),
            resolve_pseudo_filename(sym, &cfg.pseudo_dir)
        );
    }

    let _ = writeln!(out, "CELL_PARAMETERS angstrom");
    for row in &structure.cell {
        let _ = writeln!(out, "  {:14.8} {:14.8} {:14.8}", row[0], row[1], row[2]);
    }

    let _ = writeln!(out, "ATOMIC_POSITIONS angstrom");
    for a in &structure.atoms {
        let mob = if a.fixed { "0 0 0" } else { "1 1 1" };
        let _ = writeln!(
            out,
            "  {:<3} {:14.8} {:14.8} {:14.8} {mob}",
            a.symbol, a.position[0], a.position[1], a.position[2]
        );
    }

    let _ = writeln!(
        out,
        "K_POINTS automatic\n  {} {} {} 0 0 0",
        cfg.k_points[0], cfg.k_points[1], cfg.k_points[2]
    );
    out
}

/// Parse Quantum ESPRESSO `pw.x` stdout for convergence, total energy, and Fermi energy.
pub fn parse_pw_output(stdout: &str) -> QEParseResult {
    let mut total_energy_ry = None;
    let mut fermi_energy_ev = None;
    let mut converged = false;
    let mut ionic_converged = false;
    let mut job_done = false;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if (trimmed.starts_with('!') && trimmed.contains("total energy"))
            || trimmed.starts_with("Final energy")
        {
            if let Some(val) = trimmed
                .split('=')
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
            {
                total_energy_ry = Some(val);
            }
        } else if trimmed.contains("the Fermi energy is") {
            if let Some(val) = trimmed
                .split("is")
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse::<f64>().ok())
            {
                fermi_energy_ev = Some(val);
            }
        } else if trimmed.contains("convergence NOT achieved") {
            converged = false;
        } else if trimmed.contains("convergence has been achieved") {
            converged = true;
        } else if trimmed.contains("bfgs converged") {
            ionic_converged = true;
        } else if trimmed.contains("JOB DONE.") {
            job_done = true;
        }
    }

    QEParseResult {
        converged,
        ionic_converged,
        job_done,
        total_energy_ry,
        total_energy_ev: total_energy_ry.map(|e| e * RY_TO_EV),
        fermi_energy_ev,
    }
}

/// Execute `pw.x -in pw.in` in `work_dir` via `std::process::Command` (zero Python).
pub fn run_pw_x(
    executable: &str,
    work_dir: &Path,
    structure: &Structure,
    cfg: &QEConfig,
) -> Result<QEParseResult, QEError> {
    std::fs::create_dir_all(work_dir)?;
    let mut resolved_cfg = cfg.clone();
    let p_path = Path::new(&cfg.pseudo_dir);
    if p_path.is_relative() {
        if let Ok(abs) = std::fs::canonicalize(p_path) {
            resolved_cfg.pseudo_dir = abs.display().to_string();
        }
    }
    let pw_in = work_dir.join("pw.in");
    std::fs::write(&pw_in, render_pw_input(structure, &resolved_cfg))?;

    let omp_threads = std::env::var("OMP_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4)
        .max(1);
    let out = Command::new(executable)
        .args(["-in", "pw.in"])
        .env("OMP_NUM_THREADS", omp_threads.to_string())
        .current_dir(work_dir)
        .output()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    std::fs::write(work_dir.join("pw.out"), stdout.as_ref())?;
    if !out.status.success() {
        let tail = if stderr.trim().is_empty() {
            stdout
                .lines()
                .rev()
                .take(12)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            stderr.into_owned()
        };
        return Err(QEError::ExecutionFailed {
            code: out.status.code().unwrap_or(-1),
            stderr: tail,
        });
    }
    Ok(parse_pw_output(&stdout))
}

/// Configuration for Quantum ESPRESSO `neb.x` climbing-image nudged elastic band runs.
#[derive(Debug, Clone)]
pub struct NebConfig {
    /// Underlying `pw.x` DFT configuration.
    pub pw: QEConfig,
    /// Number of NEB images along the path.
    pub num_of_images: usize,
    /// Maximum NEB ionic iterations.
    pub nstep_path: usize,
    /// Path force convergence threshold `[eV/A]`.
    pub path_thr: f64,
    /// Whether to enable climbing-image NEB (`CI_scheme = 'auto'`).
    pub climbing_image: bool,
}

impl Default for NebConfig {
    fn default() -> Self {
        Self {
            pw: QEConfig {
                calculation: "scf".to_owned(),
                ..QEConfig::default()
            },
            num_of_images: 5,
            nstep_path: 40,
            path_thr: 0.05,
            climbing_image: true,
        }
    }
}

/// Parsed output summary from Quantum ESPRESSO `neb.x`.
#[derive(Debug, Clone, PartialEq)]
pub struct NebParseResult {
    /// Whether path convergence was achieved.
    pub converged: bool,
    /// Whether `neb.x` exited with `JOB DONE.`.
    pub job_done: bool,
    /// Forward activation barrier `[eV]`.
    pub forward_barrier_ev: Option<f64>,
    /// Reverse activation barrier `[eV]`.
    pub reverse_barrier_ev: Option<f64>,
}

/// Generate a Quantum ESPRESSO `neb.x` input file from discrete `images`.
pub fn render_neb_input(images: &[Structure], cfg: &NebConfig) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "BEGIN");
    let _ = writeln!(out, "BEGIN_PATH_INPUT");
    let _ = writeln!(out, "&PATH");
    let _ = writeln!(out, "  string_method = 'neb',");
    let _ = writeln!(out, "  nstep_path = {},", cfg.nstep_path);
    let n_img = if images.len() > 2 {
        images.len()
    } else {
        images.len().max(cfg.num_of_images).max(2)
    };
    let _ = writeln!(out, "  num_of_images = {n_img},");
    let _ = writeln!(out, "  opt_scheme = 'broyden',");
    let _ = writeln!(
        out,
        "  CI_scheme = '{}',",
        if cfg.climbing_image { "auto" } else { "no-CI" }
    );
    let _ = writeln!(out, "  path_thr = {:.4},", cfg.path_thr);
    let _ = writeln!(out, "/");
    let _ = writeln!(out, "END_PATH_INPUT");
    let _ = writeln!(out, "BEGIN_ENGINE_INPUT");
    if let Some(first) = images.first() {
        // Strip ATOMIC_POSITIONS block from embedded pw.in (neb.x forbids it outside BEGIN_POSITIONS).
        let pw_deck = render_pw_input(first, &cfg.pw);
        let mut skipping_pos = false;
        for line in pw_deck.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("ATOMIC_POSITIONS") {
                skipping_pos = true;
                continue;
            }
            if skipping_pos
                && (trimmed.starts_with("K_POINTS")
                    || trimmed.starts_with("CELL_PARAMETERS")
                    || trimmed.starts_with("ATOMIC_SPECIES"))
            {
                skipping_pos = false;
            }
            if !skipping_pos {
                let _ = writeln!(out, "{line}");
            }
        }
    }
    let _ = writeln!(out, "BEGIN_POSITIONS");
    for (idx, img) in images.iter().enumerate() {
        let tag = if idx == 0 {
            "FIRST_IMAGE"
        } else if idx + 1 == images.len() {
            "LAST_IMAGE"
        } else {
            "INTERMEDIATE_IMAGE"
        };
        let _ = writeln!(out, "{tag}");
        let _ = writeln!(out, "ATOMIC_POSITIONS angstrom");
        for a in &img.atoms {
            let mob = if a.fixed { "0 0 0" } else { "1 1 1" };
            let _ = writeln!(
                out,
                "  {:<3} {:14.8} {:14.8} {:14.8} {mob}",
                a.symbol, a.position[0], a.position[1], a.position[2]
            );
        }
    }
    let _ = writeln!(out, "END_POSITIONS");
    let _ = writeln!(out, "END_ENGINE_INPUT");
    let _ = writeln!(out, "END");
    out
}

/// Parse Quantum ESPRESSO `neb.x` stdout for path convergence and forward/reverse barriers `[eV]`.
pub fn parse_neb_output(stdout: &str) -> NebParseResult {
    let mut converged = false;
    let mut job_done = false;
    let mut forward_barrier_ev = None;
    let mut reverse_barrier_ev = None;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.contains("convergence NOT achieved") {
            converged = false;
        } else if trimmed.contains("neb: convergence achieved")
            || trimmed.contains("convergence achieved")
        {
            converged = true;
        } else if trimmed.contains("JOB DONE.") {
            job_done = true;
        } else if trimmed.contains("activation energy (->)") {
            forward_barrier_ev = trimmed
                .split('=')
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse::<f64>().ok());
        } else if trimmed.contains("activation energy (<-)") {
            reverse_barrier_ev = trimmed
                .split('=')
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse::<f64>().ok());
        }
    }

    NebParseResult {
        converged,
        job_done,
        forward_barrier_ev,
        reverse_barrier_ev,
    }
}

/// Execute `neb.x -in neb.in` in `work_dir` via `std::process::Command` (zero Python).
pub fn run_neb_x(
    executable: &str,
    work_dir: &Path,
    images: &[Structure],
    cfg: &NebConfig,
) -> Result<NebParseResult, QEError> {
    std::fs::create_dir_all(work_dir)?;
    let neb_in = work_dir.join("neb.in");
    std::fs::write(&neb_in, render_neb_input(images, cfg))?;

    let out = Command::new(executable)
        .args(["-in", "neb.in"])
        .current_dir(work_dir)
        .output()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    std::fs::write(work_dir.join("neb.out"), stdout.as_ref())?;
    if !out.status.success() {
        return Err(QEError::ExecutionFailed {
            code: out.status.code().unwrap_or(-1),
            stderr: stderr.into_owned(),
        });
    }
    Ok(parse_neb_output(&stdout))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screening::structure_builders::build_fcc111_slab;

    #[test]
    fn renders_and_parses_pw_io() {
        let slab = build_fcc111_slab("Ni", 2, 2, 3, 12.0).unwrap();
        let inp = render_pw_input(&slab, &QEConfig::default());
        assert!(inp.contains("ATOMIC_POSITIONS angstrom"));
        assert!(inp.contains("Ni   58.6930"));

        let fake_out = "     convergence has been achieved in  14 iterations\n\
                        !    total energy              =    -123.45678900 Ry\n\
                             the Fermi energy is     9.1234 ev\n\
                             JOB DONE.\n";
        let parsed = parse_pw_output(fake_out);
        assert!(parsed.converged && parsed.job_done);
        assert!((parsed.total_energy_ry.unwrap() - (-123.456789)).abs() < 1e-9);
        assert!((parsed.fermi_energy_ev.unwrap() - 9.1234).abs() < 1e-6);
    }
}
