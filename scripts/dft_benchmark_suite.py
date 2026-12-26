#!/usr/bin/env python3
"""Generate and optionally prepare a 50 Ry QE pw.x benchmark suite.

Builds clean 2x2x3 (12-atom) literature-anchored metal slabs (Ni(111), Fe(110),
Co(111), Ru(0001)) or custom alloy slabs, relaxes clean + C*/H*/CH3*/O* with
eSEN-sm-conserving-all-oc25, records MLIP reference energies in meta.json, and
writes QE pw.in files using the 2-step nspin=1 warmup -> nspin=2 plain-mixing
protocol (preserving pw_warm.out so every magnetic slab yields both nspin=1
and nspin=2 energies for exact spin-polarization error decomposition).

Also supports exporting k-point convergence pairs (e.g. 4x4x1 on the exact same
relaxed geometries) and nspin=1-only clones of existing DFT directories.
"""
import argparse
import json
import os
import re
from pathlib import Path
import numpy as np
from ase import Atom
from ase.build import bcc110, fcc111, hcp0001, graphene, molecule
from ase.constraints import FixAtoms
from ase.data import atomic_masses, atomic_numbers
from ase.geometry import find_mic
from ase.optimize import BFGS
from fairchem.core import FAIRChemCalculator, pretrained_mlip

MAG_ELEMENTS = {"Fe": 0.40, "Co": 0.30, "Ni": 0.20, "Mn": 0.35, "Cr": 0.30}
DNN_FALLBACK = {
    "Ti": 2.89, "V": 2.62, "Cr": 2.50, "Mn": 2.54, "Fe": 2.48, "Co": 2.50, "Ni": 2.49,
    "Cu": 2.56, "Nb": 2.86, "Mo": 2.73, "Ru": 2.65, "Rh": 2.69, "Pd": 2.75, "Ta": 2.86,
    "W": 2.74, "Re": 2.74, "Ir": 2.71, "Pt": 2.77, "Au": 2.88, "Al": 2.86, "Si": 2.35,
}
PURE_LATTICE = {
    "Ni_fcc111": ("fcc111", "Ni", 3.524),
    "Co_fcc111": ("fcc111", "Co", 3.545),
    "Cu_fcc111": ("fcc111", "Cu", 3.615),
    "Pt_fcc111": ("fcc111", "Pt", 3.924),
    "Fe_bcc110": ("bcc110", "Fe", 2.866),
    "Ru_hcp0001": ("hcp0001", "Ru", (2.706, 4.282)),
}


def discover_upfs(pseudo_dir: Path) -> dict[str, str]:
    upfs = {}
    for p in sorted(pseudo_dir.glob("*.UPF")):
        el = p.name.split(".")[0]
        if el not in upfs:
            upfs[el] = p.name
    return upfs


def relax(st, calc, steps=25, fmax=0.05):
    at = st.copy()
    at.info.clear()
    at.calc = calc
    if steps > 0:
        BFGS(at, logfile=None).run(fmax=fmax, steps=steps)
    return at, float(at.get_potential_energy())


def build_slab(name: str, seed: int = 42):
    if name in PURE_LATTICE:
        kind, el, alat = PURE_LATTICE[name]
        if kind == "fcc111":
            sl = fcc111(el, size=(2, 2, 3), a=alat, vacuum=6.0)
        elif kind == "bcc110":
            sl = bcc110(el, size=(2, 2, 3), a=alat, vacuum=6.0, orthogonal=False)
        else:
            a, c = alat
            sl = hcp0001(el, size=(2, 2, 3), a=a, c=c, vacuum=6.0)
    else:
        # Format: Alloy_phase (e.g. Fe-Co-Ni-Cu_fcc111) or bare Alloy (defaults to fcc111)
        if "_" in name and name.rsplit("_", 1)[1] in ("fcc111", "bcc110"):
            comp, phase = name.rsplit("_", 1)
        else:
            comp, phase = name, "fcc111"
        elems = [e.strip() for e in comp.split("-") if e.strip()]
        dnn = float(np.mean([DNN_FALLBACK[e] for e in elems]))
        if phase == "bcc110":
            sl = bcc110("Fe", size=(2, 2, 3), a=2.0 * dnn / np.sqrt(3.0), vacuum=6.0, orthogonal=False)
        else:
            sl = fcc111("Ni", size=(2, 2, 3), a=dnn * np.sqrt(2.0), vacuum=6.0)
        rng = np.random.default_rng(seed + sum((i + 1) * ord(c) for i, c in enumerate(comp)))
        syms = [elems[i % len(elems)] for i in range(len(sl))]
        rng.shuffle(syms)
        sl.set_chemical_symbols(syms)
    sl.pbc = [True, True, False]
    sl.info.clear()
    # Fix bottom 1 layer (4 atoms out of 12) matching dft_cofenire_50ry
    zs = np.sort(np.unique(np.round(sl.positions[:, 2], 1)))
    z_cut = zs[0] + 0.35
    sl.set_constraint(FixAtoms(indices=[i for i, a in enumerate(sl) if a.position[2] <= z_cut]))
    return sl


def hollow_pos(sl, anchor_i: int, h: float):
    p0 = sl.positions[anchor_i]
    zmax = float(sl.positions[:, 2].max())
    top = [i for i, p in enumerate(sl.positions) if p[2] > zmax - 0.8 and i != anchor_i]
    if len(top) < 2:
        top = [i for i in range(len(sl)) if i != anchor_i]
    diffs, dists = find_mic(sl.positions[top] - p0, cell=sl.cell, pbc=[True, True, False])
    order = np.argsort(dists)[:2]
    c = p0 + (diffs[order[0]] + diffs[order[1]]) / 3.0
    z_loc = float(np.max(sl.positions[[anchor_i, top[int(order[0])], top[int(order[1])]], 2]))
    return [float(c[0]), float(c[1]), z_loc + h]


def add_ads(sl, kind: str, anchor_i: int):
    at = sl.copy()
    if kind in ("C", "H", "O"):
        h = {"C": 1.15, "H": 1.00, "O": 1.15}[kind]
        at.append(Atom(kind, position=hollow_pos(sl, anchor_i, h)))
    elif kind == "CH3":
        sx, sy, sz = sl.positions[anchor_i]
        for sym, pos in [
            ("C", [sx, sy, sz + 2.00]),
            ("H", [sx + 1.03, sy, sz + 2.36]),
            ("H", [sx - 0.51, sy + 0.89, sz + 2.36]),
            ("H", [sx - 0.51, sy - 0.89, sz + 2.36]),
        ]:
            at.append(Atom(sym, position=pos))
    else:
        raise ValueError(f"Unknown adsorbate {kind}")
    at.set_constraint(FixAtoms(indices=list(range(len(sl)))))
    return at


def render_pw_in(
    at,
    pseudo_dir: Path,
    upfs: dict[str, str],
    nspin: int,
    kpts: tuple[int, int, int],
    ecutwfc: float = 50.0,
    ecutrho: float = 400.0,
    degauss: float = 0.030,
    conv_thr: float = 1.0e-5,
    mixing_mode: str = "plain",
    mixing_beta: float = 0.05,
    disk_io: str = "low",
    startingwfc: str | None = None,
) -> str:
    syms = at.get_chemical_symbols()
    species = list(dict.fromkeys(syms))
    lines = [
        "&CONTROL",
        "  calculation = 'scf',",
        "  prefix = 'hydrogen_cat',",
        f"  pseudo_dir = '{pseudo_dir}',",
        "  outdir = './tmp',",
        f"  disk_io = '{disk_io}',",
        "/",
        "&SYSTEM",
        "  ibrav = 0,",
        f"  nat = {len(at)},",
        f"  ntyp = {len(species)},",
        f"  ecutwfc = {ecutwfc:.2f},",
        f"  ecutrho = {ecutrho:.2f},",
        "  occupations = 'smearing',",
        "  smearing = 'mv',",
        f"  degauss = {degauss:.4f},",
        f"  nspin = {nspin},",
    ]
    if nspin == 2:
        for i, el in enumerate(species, 1):
            lines.append(f"  starting_magnetization({i}) = {MAG_ELEMENTS.get(el, 0.0):.2f},")
    lines += [
        "/",
        "&ELECTRONS",
        "  electron_maxstep = 200,",
        f"  conv_thr = {conv_thr:.1e},",
        f"  mixing_mode = '{mixing_mode}',",
        f"  mixing_beta = {mixing_beta:.2f},",
        "  mixing_ndim = 12,",
    ]
    if startingwfc:
        lines.append(f"  startingwfc = '{startingwfc}',")
    lines += ["/", "ATOMIC_SPECIES"]
    for el in species:
        if el not in upfs:
            raise FileNotFoundError(f"Missing UPF for {el} in {pseudo_dir}")
        mass = atomic_masses[atomic_numbers[el]]
        lines.append(f"  {el:<3} {mass:8.4f} {upfs[el]}")
    lines.append("CELL_PARAMETERS angstrom")
    for v in at.cell:
        lines.append(f"  {v[0]:12.6f} {v[1]:12.6f} {v[2]:12.6f}")
    lines.append("ATOMIC_POSITIONS angstrom")
    for a in at:
        lines.append(f"  {a.symbol:<3} {a.position[0]:12.6f} {a.position[1]:12.6f} {a.position[2]:12.6f}")
    lines += ["K_POINTS automatic", f"  {kpts[0]} {kpts[1]} {kpts[2]} 0 0 0", ""]
    return "\n".join(lines)


def write_job_dir(jdir: Path, at, pseudo_dir: Path, upfs: dict[str, str], is_mag: bool, kpts, ecutwfc: float):
    jdir.mkdir(parents=True, exist_ok=True)
    ecutrho = ecutwfc * 8.0
    if is_mag:
        (jdir / "pw_warm.in").write_text(
            render_pw_in(at, pseudo_dir, upfs, nspin=1, kpts=kpts, ecutwfc=ecutwfc, ecutrho=ecutrho,
                         conv_thr=1.0e-4, mixing_beta=0.10, disk_io="low")
        )
        (jdir / "pw_spin.in").write_text(
            render_pw_in(at, pseudo_dir, upfs, nspin=2, kpts=kpts, ecutwfc=ecutwfc, ecutrho=ecutrho,
                         conv_thr=1.0e-5, mixing_beta=0.05, disk_io="low", startingwfc="file")
        )
        (jdir / "pw_spin_fresh.in").write_text(
            render_pw_in(at, pseudo_dir, upfs, nspin=2, kpts=kpts, ecutwfc=ecutwfc, ecutrho=ecutrho,
                         conv_thr=1.0e-5, mixing_beta=0.05, disk_io="none")
        )
        (jdir / "pw.in").write_text((jdir / "pw_spin.in").read_text())
        return "mag"
    else:
        (jdir / "pw.in").write_text(
            render_pw_in(at, pseudo_dir, upfs, nspin=1, kpts=kpts, ecutwfc=ecutwfc, ecutrho=ecutrho,
                         conv_thr=1.0e-5, mixing_beta=0.10, disk_io="none")
        )
        return "nm"


def clone_nspin1_dir(src_root: Path, prefix: str, dst_root: Path) -> list[tuple[str, str]]:
    jobs = []
    for d in sorted(src_root.glob(f"{prefix}*")):
        if not d.is_dir():
            continue
        if d.name != prefix and not d.name.startswith(prefix + "__"):
            continue
        src_in = d / "pw_osc.in" if (d / "pw_osc.in").exists() else d / "pw.in"
        if not src_in.exists():
            continue
        txt = src_in.read_text()
        txt = re.sub(r"disk_io\s*=\s*'[^']*'", "disk_io = 'none'", txt)
        txt = re.sub(r"degauss\s*=\s*[0-9.eE+-]+", "degauss = 0.0300", txt)
        txt = re.sub(r"nspin\s*=\s*2", "nspin = 1", txt)
        txt = re.sub(r"^\s*starting_magnetization\(\d+\)\s*=.*\n", "", txt, flags=re.M)
        txt = re.sub(r"conv_thr\s*=\s*[0-9.eE+-]+", "conv_thr = 1.0e-5", txt)
        txt = re.sub(r"mixing_mode\s*=\s*'[^']*'", "mixing_mode = 'plain'", txt)
        txt = re.sub(r"mixing_beta\s*=\s*[0-9.eE+-]+", "mixing_beta = 0.10", txt)
        jname = f"{d.name}_ns1"
        jdir = dst_root / jname
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "pw.in").write_text(txt)
        jobs.append((jname, "nm"))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pseudo-dir", type=Path, default=Path.home() / "hydrogen-work/deps/qe_pseudos")
    ap.add_argument("--pw", default=str(Path.home() / "hydrogen-work/deps/envs/qe-env/bin/pw.x"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="esen-sm-conserving-all-oc25")
    ap.add_argument("--omp-threads", type=int, default=4)
    ap.add_argument("--max-parallel", type=int, default=12)
    ap.add_argument("--ecutwfc", type=float, default=50.0)
    ap.add_argument("--k4", nargs="*", default=[], help="Systems to also export at 4x4x1 k-points")
    ap.add_argument("--clone-ns1-from", type=Path, default=None, help="Existing DFT dir to clone nspin=1 pairs from")
    ap.add_argument("--clone-ns1-prefixes", nargs="*", default=[])
    ap.add_argument("systems", nargs="*", help="e.g. Ni_fcc111 Fe_bcc110 Co_fcc111 Ru_hcp0001 Fe-Co-Ni-Cu_fcc111")
    args = ap.parse_args()

    try:
        import torch
        torch.set_num_threads(2)
    except Exception:
        pass

    args.out_dir.mkdir(parents=True, exist_ok=True)
    upfs = discover_upfs(args.pseudo_dir)
    jobs: list[tuple[str, str]] = []
    meta_path = args.out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    if args.systems:
        predictor = pretrained_mlip.get_predict_unit(args.model, device=args.device)
        calc = FAIRChemCalculator(predictor, task_name="oc25")
        ref_gr = graphene(a=2.46, size=(4, 4, 1), vacuum=7.5); ref_gr.pbc = [True, True, False]
        _, egr = relax(ref_gr, calc, steps=0); ec_ref = egr / len(ref_gr)
        ref_h2 = molecule("H2", vacuum=7.5); ref_h2.pbc = True; _, eh2 = relax(ref_h2, calc, steps=0)
        ref_ch4 = molecule("CH4", vacuum=7.5); ref_ch4.pbc = True; _, ech4 = relax(ref_ch4, calc, steps=0)
        ref_h2o = molecule("H2O", vacuum=7.5); ref_h2o.pbc = True; _, eh2o = relax(ref_h2o, calc, steps=0)
        eo_ref = eh2o - eh2

        for name in args.systems:
            sl0 = build_slab(name)
            sl, es = relax(sl0, calc, steps=25, fmax=0.05)
            zmax = sl.positions[:, 2].max()
            top = [i for i, p in enumerate(sl.positions) if p[2] > zmax - 0.6]
            syms = sl.get_chemical_symbols()
            active = [i for i in top if syms[i] not in {"Cu", "Ag", "Au"}]
            anc = active[0] if active else top[0]
            structs = {"": sl}
            energies = {"": es}
            for kind in ("C", "H", "CH3", "O"):
                st, en = relax(add_ads(sl, kind, anc), calc, steps=25, fmax=0.05)
                structs[f"__{kind}"] = st
                energies[f"__{kind}"] = en

            dc = energies["__C"] - es - ec_ref
            dh = energies["__H"] - es - 0.5 * eh2
            do = energies["__O"] - es - eo_ref
            drxn = (energies["__CH3"] - es) + (energies["__H"] - es) - ech4
            ea = max(0.87 + 0.75 * drxn, max(drxn, 0.05))
            is_mag = any(e in MAG_ELEMENTS for e in syms)

            for suf, st in structs.items():
                jname = f"{name}{suf}"
                mode = write_job_dir(args.out_dir / jname, st, args.pseudo_dir, upfs, is_mag, (2, 2, 1), args.ecutwfc)
                jobs.append((jname, mode))
            meta[name] = {
                "nat": len(sl), "nspin": 2 if is_mag else 1, "kpts": [2, 2, 1], "ecutwfc": args.ecutwfc,
                "anchor_sym": syms[anc], "de_c_cons": round(dc, 4), "de_h_cons": round(dh, 4),
                "de_o_cons": round(do, 4), "drxn_cons": round(drxn, 4), "ea_cons": round(ea, 4),
            }
            print(f"{name:22s}: dEC={dc:+.3f} dEH={dh:+.3f} dEO={do:+.3f} Ea_cons={ea:.3f} (nspin={2 if is_mag else 1})", flush=True)

            if name in args.k4:
                kname = f"{name}_k4"
                for suf, st in structs.items():
                    jname = f"{kname}{suf}"
                    mode = write_job_dir(args.out_dir / jname, st, args.pseudo_dir, upfs, is_mag, (4, 4, 1), args.ecutwfc)
                    jobs.append((jname, mode))
                meta[kname] = {**meta[name], "kpts": [4, 4, 1]}
                print(f"  + exported {kname} (4x4x1)", flush=True)

    if args.clone_ns1_from and args.clone_ns1_prefixes:
        for pref in args.clone_ns1_prefixes:
            cloned = clone_nspin1_dir(args.clone_ns1_from, pref, args.out_dir)
            jobs.extend(cloned)
            print(f"Cloned {len(cloned)} nspin=1 jobs for {pref}", flush=True)

    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    (args.out_dir / "jobs.tsv").write_text("\n".join(f"{j}\t{m}" for j, m in jobs) + "\n")

    runner = f"""#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS={args.omp_threads}
PW="{args.pw}"
ROOT="{args.out_dir}"
cd "$ROOT"
rm -f DONE
run_one() {{
  local j="$1"
  local mode="$2"
  cd "$ROOT/$j"
  if [ -f pw.out ] && grep -q "convergence has been achieved" pw.out; then
    echo "[$(date -u +%H:%M:%S)] $j: already converged, skipping"
    return 0
  fi
  if [ "$mode" = "mag" ]; then
    if [ ! -f pw_warm.out ] || ! grep -q "convergence has been achieved" pw_warm.out; then
      echo "[$(date -u +%H:%M:%S)] $j: nspin=1 warmup"
      nice -n 10 "$PW" -in pw_warm.in > pw_warm.out 2>&1 || true
    fi
    if grep -q "convergence has been achieved" pw_warm.out; then
      echo "[$(date -u +%H:%M:%S)] $j: warmup ok -> nspin=2 from file"
      cp pw_spin.in pw.in
      nice -n 10 "$PW" -in pw.in > pw.out 2>&1 || true
      if ! grep -q "iteration #" pw.out; then
        echo "[$(date -u +%H:%M:%S)] $j: file restart failed -> fresh plain beta=0.05"
        rm -rf tmp
        cp pw_spin_fresh.in pw.in
        nice -n 10 "$PW" -in pw.in > pw.out 2>&1 || true
      fi
    else
      echo "[$(date -u +%H:%M:%S)] $j: warmup failed -> fresh plain beta=0.05"
      rm -rf tmp
      cp pw_spin_fresh.in pw.in
      nice -n 10 "$PW" -in pw.in > pw.out 2>&1 || true
    fi
    rm -rf tmp
  else
    echo "[$(date -u +%H:%M:%S)] $j: nspin=1 SCF"
    nice -n 10 "$PW" -in pw.in > pw.out 2>&1 || true
    rm -rf tmp
  fi
  local st
  st=$(grep -E "convergence has been achieved|convergence NOT achieved" pw.out | tail -n 1 || echo "unknown")
  echo "[$(date -u +%H:%M:%S)] $j: DONE ($st)"
}}
export -f run_one
export PW ROOT
xargs -P {args.max_parallel} -n 2 bash -c 'run_one "$1" "$2"' _ < jobs.tsv
date -u > "$ROOT/DONE"
echo "[$(date -u +%H:%M:%S)] SUITE COMPLETE"
"""
    rpath = args.out_dir / "run_all.sh"
    rpath.write_text(runner)
    os.chmod(rpath, 0o755)
    print(f"\nPrepared {len(jobs)} jobs in {args.out_dir}. Launch: nohup bash {rpath} > {args.out_dir}/runner.log 2>&1 &")


if __name__ == "__main__":
    main()
