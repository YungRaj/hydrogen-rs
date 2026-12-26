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


def make_fs_ch3_h(sl, anchor_i: int):
    at = sl.copy()
    sx, sy, sz = sl.positions[anchor_i]
    at.append(Atom("C", position=[sx, sy, sz + 2.00]))
    at.append(Atom("H", position=[sx + 1.03, sy, sz + 2.36]))
    at.append(Atom("H", position=[sx - 0.51, sy + 0.89, sz + 2.36]))
    at.append(Atom("H", position=[sx - 0.51, sy - 0.89, sz + 2.36]))
    # Adjacent hollow site for dissociated H*
    h_pos = hollow_pos(sl, anchor_i, 1.00)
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
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--fmax", type=float, default=0.06)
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
            fs_at, e_fs = relax(make_fs_ch3_h(sl, anc), calc, steps=35, fmax=0.05)
            drxn_co = e_fs - e_is

            # Wrap FS dissociated H to nearest periodic image of C in IS for smooth interpolation
            c_is = is_at.positions[-5]
            for idx in range(len(sl), len(fs_at)):
                diff, _ = find_mic(fs_at.positions[idx] - is_at.positions[idx], cell=fs_at.cell, pbc=[True, True, False])
                fs_at.positions[idx] = is_at.positions[idx] + diff

            images = [is_at.copy()]
            for _ in range(args.n_images - 2):
                img = is_at.copy()
                img.set_constraint(FixAtoms(indices=list(range(len(sl)))))
                img.calc = make_calc()
                images.append(img)
            images.append(fs_at.copy())
            images[0].calc = make_calc()
            images[-1].calc = make_calc()

            neb = NEB(images, climb=False, method="improvedtangent", k=0.15)
            neb.interpolate("idpp", mic=True)
            FIRE(neb, logfile=None).run(fmax=0.15, steps=min(25, args.steps // 3))
            neb.climb = True
            conv = FIRE(neb, logfile=None).run(fmax=args.fmax, steps=args.steps)

            e_imgs = [float(img.get_potential_energy()) for img in images]
            ts_idx = int(np.argmax(e_imgs[1:-1])) + 1
            e_ts = e_imgs[ts_idx]
            ea_neb = e_ts - e_is
            _, d_ch = find_mic(
                images[ts_idx].positions[-1] - images[ts_idx].positions[-5],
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
