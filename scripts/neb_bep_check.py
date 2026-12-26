#!/usr/bin/env python3
"""Explicit 7-image CI-NEB (CH4* -> CH3* + H*) to validate the linear BEP relation.

Runs climbing-image NEB with eSEN-sm-conserving-all-oc25 on 2x2x3 slabs, compares
E_a,NEB = E_TS - E_IS against E_a,BEP = 0.87 + 0.75 * dE_rxn (both isolated and
co-adsorbed), and exports IS/TS/FS QE pw.in files for single-point 50 Ry DFT
verification of the actual transition-state barrier.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from ase import Atom
from ase.build import molecule
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.mep import NEB
from ase.optimize import BFGS, FIRE
from fairchem.core import FAIRChemCalculator, pretrained_mlip

from dft_benchmark_suite import (
    MAG_ELEMENTS,
    add_ads,
    build_slab,
    discover_upfs,
    hollow_pos,
    relax,
    write_job_dir,
)


def make_is_ch4(sl, anchor_i: int):
    at = sl.copy()
    sx, sy, sz = sl.positions[anchor_i]
    # Physisorbed CH4 oriented with one C-H pointing down toward hollow/top
    ch4 = molecule("CH4")
    ch4.translate([sx - ch4.positions[0, 0], sy - ch4.positions[0, 1], sz + 3.25 - ch4.positions[0, 2]])
    # Put the lowest H last so index -1 matches the dissociated H* in FS
    h_idx = sorted([i for i in range(1, 5)], key=lambda i: -ch4.positions[i, 2])
    at.append(Atom("C", position=ch4.positions[0]))
    for i in h_idx:
        at.append(Atom("H", position=ch4.positions[i]))
    at.set_constraint(FixAtoms(indices=list(range(len(sl)))))
    return at


def make_fs_ch3_h(sl, anchor_i: int, hollow_rank: int = 0):
    at = sl.copy()
    sx, sy, sz = sl.positions[anchor_i]
    at.append(Atom("C", position=[sx, sy, sz + 2.00]))
    at.append(Atom("H", position=[sx + 1.03, sy, sz + 2.36]))
    at.append(Atom("H", position=[sx - 0.51, sy + 0.89, sz + 2.36]))
    at.append(Atom("H", position=[sx - 0.51, sy - 0.89, sz + 2.36]))
    # Pick candidate hollow sites around top-layer atoms sorted by distance from anchor_i
    zmax = float(sl.positions[:, 2].max())
    top = [i for i, p in enumerate(sl.positions) if p[2] > zmax - 0.8]
    cands = []
    for ti in top:
        hp = np.array(hollow_pos(sl, ti, 1.00))
        v = np.array([hp[0] - sl.positions[anchor_i, 0], hp[1] - sl.positions[anchor_i, 1], 0.0])
        _, d = find_mic(v, cell=sl.cell, pbc=[True, True, False])
        cands.append((float(d), hp))
    # Prefer next-nearest hollows (2.3-4.2 A) so H* does not immediately recombine with CH3*
    cands.sort(key=lambda x: abs(x[0] - 2.9))
    h_pos = cands[min(hollow_rank, len(cands) - 1)][1]
    at.append(Atom("H", position=h_pos))
    at.set_constraint(FixAtoms(indices=list(range(len(sl)))))
    return at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pseudo-dir", type=Path, default=Path.home() / "hydrogen-work/deps/qe_pseudos")
    ap.add_argument("--pw", default=str(Path.home() / "hydrogen-work/deps/envs/qe-env/bin/pw.x"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="esen-sm-conserving-all-oc25")
    ap.add_argument("--n-images", type=int, default=7)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--optimizer", choices=("bfgs", "fire"), default="bfgs")
    ap.add_argument("--spring-k", type=float, default=0.10)
    ap.add_argument("--omp-threads", type=int, default=4)
    ap.add_argument("--max-parallel", type=int, default=12)
    ap.add_argument("--export-qe", action="store_true")
    ap.add_argument("systems", nargs="+")
    args = ap.parse_args()

    try:
        import torch
        torch.set_num_threads(2)
    except Exception:
        pass

    args.out_dir.mkdir(parents=True, exist_ok=True)
    upfs = discover_upfs(args.pseudo_dir) if args.export_qe else {}
    predictor = pretrained_mlip.get_predict_unit(args.model, device=args.device)

    def make_calc():
        return FAIRChemCalculator(predictor, task_name="oc25")

    ref_ch4 = molecule("CH4", vacuum=7.5); ref_ch4.pbc = True; _, ech4 = relax(ref_ch4, make_calc(), steps=0)

    results = {}
    qe_jobs = []
    hdr = f"{'System':20s} | {'dE_rxn_iso':>10s} | {'dE_rxn_co':>9s} | {'Ea_BEP':>6s} | {'Ea_NEB':>6s} | {'NEB-BEP':>7s} | {'d_CH_TS':>7s} | {'Conv'}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for name in args.systems:
        try:
            calc = make_calc()
            sl, es = relax(build_slab(name), calc, steps=25, fmax=0.05)
            zmax = sl.positions[:, 2].max()
            top = [i for i, p in enumerate(sl.positions) if p[2] > zmax - 0.6]
            syms = sl.get_chemical_symbols()
            active = [i for i in top if syms[i] not in {"Cu", "Ag", "Au"}]
            anc = active[0] if active else top[0]

            _, eh_iso = relax(add_ads(sl, "H", anc), calc, steps=25, fmax=0.05)
            _, ech3_iso = relax(add_ads(sl, "CH3", anc), calc, steps=25, fmax=0.05)
            drxn_iso = (ech3_iso - es) + (eh_iso - es) - ech4
            ea_bep = max(0.87 + 0.75 * drxn_iso, max(drxn_iso, 0.05))

            is_at, e_is = relax(make_is_ch4(sl, anc), calc, steps=30, fmax=0.05)
            # Try up to 4 candidate hollow sites so FS stays dissociated (d_CH > 2.2 A)
            fs_at, e_fs, d_ch_fs = None, 0.0, 0.0
            for rank in range(4):
                cand, ecand = relax(make_fs_ch3_h(sl, anc, hollow_rank=rank), calc, steps=40, fmax=0.05)
                _, dchk = find_mic(cand.positions[-1] - cand.positions[-5], cell=cand.cell, pbc=[True, True, False])
                if float(dchk) > 2.2:
                    fs_at, e_fs, d_ch_fs = cand, ecand, float(dchk)
                    break
            if fs_at is None:
                results[name] = {"system": name, "error": "FS recombined to CH4* on all 4 hollow sites"}
                print(f"{name:20s} | SKIP: FS recombined to CH4* on all hollows", flush=True)
                continue
            drxn_co = e_fs - e_is

            # Wrap FS adsorbate atoms to nearest periodic image of IS and match H indices
            from itertools import permutations
            n_sl = len(sl)
            c_diff, _ = find_mic(fs_at.positions[n_sl] - is_at.positions[n_sl], cell=fs_at.cell, pbc=[True, True, False])
            fs_at.positions[n_sl] = is_at.positions[n_sl] + c_diff
            h_is = [is_at.positions[n_sl + 1 + k] for k in range(4)]
            h_fs_raw = [fs_at.positions[n_sl + 1 + k] for k in range(4)]
            best_perm, best_cost, best_pos = None, 1e9, None
            for perm in permutations(range(4)):
                cost = 0.0
                pos_list = []
                for k in range(4):
                    dv, dl = find_mic(h_fs_raw[perm[k]] - h_is[k], cell=fs_at.cell, pbc=[True, True, False])
                    cost += float(dl) ** 2
                    pos_list.append(h_is[k] + dv)
                if cost < best_cost:
                    best_cost, best_perm, best_pos = cost, perm, pos_list
            for k in range(4):
                fs_at.positions[n_sl + 1 + k] = best_pos[k]
            diss_h_idx = n_sl + 1 + list(best_perm).index(3)

            images = [is_at.copy()]
            for _ in range(args.n_images - 2):
                img = is_at.copy()
                img.set_constraint(FixAtoms(indices=list(range(n_sl))))
                img.calc = make_calc()
                images.append(img)
            images.append(fs_at.copy())
            images[0].calc = make_calc()
            images[-1].calc = make_calc()

            neb = NEB(images, climb=False, method="improvedtangent", k=args.spring_k)
            neb.interpolate("idpp", mic=True)
            FIRE(neb, dt=0.05, maxstep=0.06, logfile=None).run(fmax=0.15, steps=60)
            neb.climb = True
            if args.optimizer == "fire":
                conv = FIRE(neb, dt=0.05, maxstep=0.05, logfile=None).run(fmax=args.fmax, steps=args.steps)
            else:
                conv = BFGS(neb, maxstep=0.08, logfile=None).run(fmax=args.fmax, steps=args.steps)

            e_imgs = [float(img.get_potential_energy()) for img in images]
            ts_idx = int(np.argmax(e_imgs[1:-1])) + 1
            e_ts = e_imgs[ts_idx]
            ea_neb = e_ts - e_is
            _, d_ch = find_mic(
                images[ts_idx].positions[diss_h_idx] - images[ts_idx].positions[n_sl],
                cell=images[ts_idx].cell,
                pbc=[True, True, False],
            )
            d_ch = float(d_ch)

            rec = {
                "system": name,
                "drxn_iso_ev": round(drxn_iso, 4),
                "drxn_coads_ev": round(drxn_co, 4),
                "ea_bep_iso_ev": round(ea_bep, 4),
                "ea_neb_ev": round(ea_neb, 4),
                "ea_neb_vs_gas_ev": round(e_ts - (es + ech4), 4),
                "neb_minus_bep_ev": round(ea_neb - ea_bep, 4),
                "ts_image_idx": ts_idx,
                "d_ch_ts_ang": round(d_ch, 3),
                "converged": bool(conv),
                "profile_ev": [round(e - e_is, 4) for e in e_imgs],
            }
            results[name] = rec
            print(
                f"{name:20s} | {drxn_iso:+10.3f} | {drxn_co:+9.3f} | {ea_bep:6.3f} | "
                f"{ea_neb:6.3f} | {ea_neb - ea_bep:+7.3f} | {d_ch:7.3f} | {conv}",
                flush=True,
            )

            if args.export_qe:
                is_mag = any(e in MAG_ELEMENTS for e in syms)
                for tag, st in (("IS", images[0]), ("TS", images[ts_idx]), ("FS", images[-1])):
                    jname = f"{name}__{tag}"
                    mode = write_job_dir(args.out_dir / jname, st, args.pseudo_dir, upfs, is_mag, (2, 2, 1), 50.0)
                    qe_jobs.append((jname, mode))
        except Exception as exc:
            results[name] = {"system": name, "error": f"{type(exc).__name__}: {exc}"}
            print(f"{name:20s} | ERROR: {type(exc).__name__}: {exc}", flush=True)

        (args.out_dir / "neb_results.json").write_text(json.dumps(results, indent=2) + "\n")

    if args.export_qe and qe_jobs:
        (args.out_dir / "jobs.tsv").write_text("\n".join(f"{j}\t{m}" for j, m in qe_jobs) + "\n")
        print(f"\nExported {len(qe_jobs)} QE single-point IS/TS/FS jobs to {args.out_dir}")


if __name__ == "__main__":
    main()
