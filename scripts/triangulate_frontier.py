#!/usr/bin/env python3
"""Cross-model active-learning triangulation (consensus + high-disagreement discovery frontier).

Evaluates exported slabs (dft/<cid>/pw.in or screening/slabs/<cid>.extxyz) with
eSEN-sm-conserving-all-oc25 and UMA-s-1p2 (plus explicit CH3*+H*) and compares against
eSEN-MD-Direct ONNX results from cross_class_leaderboard.json.
Never discards disagreements: flags high-spread candidates as prime first-principles DFT targets.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from ase import Atom
from ase.build import graphene, molecule
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.io import read as ase_read
from ase.optimize import BFGS
from fairchem.core import FAIRChemCalculator, pretrained_mlip


NON_METALS = {"C", "N", "O", "H", "P", "S", "B", "F", "Cl", "Si", "Ge"}
INERT_METALS = {"Au", "Ag", "Cu", "Zn", "Cd", "Hg", "Al", "Ga", "In", "Sn", "Pb", "Bi"}


def pick_active_site_index(slab, mat_class=""):
    """Pick the catalytic active-site atom index in the top layer (dopant for SAC/DAC/carbon,
    exposed active metal for alloys/MAX/spinels) rather than an inert support/host atom."""
    zmax = slab.positions[:, 2].max()
    syms = slab.get_chemical_symbols()
    if mat_class in ("SAC", "DAC"):
        top = [i for i, p in enumerate(slab.positions) if p[2] > zmax - 1.5]
        metals = [i for i in top if syms[i] not in NON_METALS]
        if metals:
            return metals[0]
    if mat_class == "MetalFreeCarbon":
        top = [i for i, p in enumerate(slab.positions) if p[2] > zmax - 1.5]
        dopants = [i for i in top if syms[i] != "C"]
        if dopants:
            return dopants[0]
    top = [i for i, p in enumerate(slab.positions) if p[2] > zmax - 1.0]
    if not top:
        top = [int(np.argmax(slab.positions[:, 2]))]
    active = [i for i in top if syms[i] not in NON_METALS and syms[i] not in INERT_METALS]
    if active:
        return active[0]
    metals = [i for i in top if syms[i] not in NON_METALS]
    return metals[0] if metals else top[0]


def add_adsorbate(slab, sym, h, mat_class=""):
    st = slab.copy()
    anchor_i = pick_active_site_index(slab, mat_class)
    p0 = st.positions[anchor_i]
    zmax = st.positions[:, 2].max()
    if mat_class in ("SAC", "DAC", "MetalFreeCarbon"):
        # Atop the active dopant atom (not the inert graphene C6 ring center).
        c = np.array([p0[0], p0[1], max(p0[2], zmax)])
    else:
        top_idx = [i for i, p in enumerate(st.positions) if p[2] > zmax - 0.8 and i != anchor_i]
        if len(top_idx) >= 2:
            diffs, dists = find_mic(st.positions[top_idx] - p0, cell=st.cell, pbc=[True, True, False])
            order = np.argsort(dists)[:2]
            c = p0 + (diffs[order[0]] + diffs[order[1]]) / 3.0
        else:
            c = p0
    st.append(Atom(sym, position=[c[0], c[1], zmax + h]))
    st.set_constraint(FixAtoms(indices=list(range(len(slab)))))
    return st


def add_ch3_top(slab, mat_class=""):
    st = slab.copy()
    anchor_i = pick_active_site_index(slab, mat_class)
    sx, sy, sz = st.positions[anchor_i]
    for sym, pos in [
        ("C", [sx, sy, sz + 2.00]),
        ("H", [sx + 1.03, sy, sz + 2.36]),
        ("H", [sx - 0.51, sy + 0.89, sz + 2.36]),
        ("H", [sx - 0.51, sy - 0.89, sz + 2.36]),
    ]:
        st.append(Atom(sym, position=pos))
    st.set_constraint(FixAtoms(indices=list(range(len(slab)))))
    return st


def relax_e(at, calc, steps=20, fmax=0.05):
    st = at.copy()
    st.calc = calc
    if st.constraints and len(st) > len(st.constraints[0].index):
        BFGS(st, logfile=None).run(fmax=fmax, steps=steps)
    return float(st.get_potential_energy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "results_dir",
        type=Path,
        help="Campaign results directory (contains dft/ or screening/slabs/ and evidence/)",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models", nargs="+", default=["esen-sm-conserving-all-oc25", "uma-s-1p2"])
    ap.add_argument("--task", default="oc25")
    ap.add_argument("--max-candidates", type=int, default=0, help="Optional cap on slabs to score (0 = all)")
    args = ap.parse_args()

    dft_dir = args.results_dir / "dft"
    slabs_dir = args.results_dir / "screening" / "slabs"
    lb_path = args.results_dir / "evidence" / "cross_class_leaderboard.json"
    lb = (
        {f"{r['material_class']}_{r['global_index']}": r for r in json.loads(lb_path.read_text())}
        if lb_path.is_file()
        else {}
    )

    slab_sources: dict[str, tuple[Path, str]] = {}
    if dft_dir.is_dir():
        for d in sorted(dft_dir.iterdir()):
            if d.is_dir() and not d.name.startswith("ref_") and "__" not in d.name and (d / "pw.in").is_file():
                slab_sources[d.name] = (d / "pw.in", "espresso-in")
    if not slab_sources and slabs_dir.is_dir():
        for f in sorted(slabs_dir.glob("*.extxyz")):
            if not f.stem.startswith("ref_"):
                slab_sources[f.stem] = (f, "extxyz")
    if not slab_sources:
        print(f"No clean slab files found under {dft_dir} or {slabs_dir}", file=sys.stderr)
        return 1

    cids = sorted(slab_sources.keys(), key=lambda c: (lb.get(c, {}).get("rank", 10**9), c))
    if args.max_candidates > 0:
        cids = cids[: args.max_candidates]

    if (dft_dir / "ref_graphene" / "pw.in").is_file():
        ref_gr = ase_read(dft_dir / "ref_graphene" / "pw.in", format="espresso-in")
    elif (slabs_dir / "ref_graphene.extxyz").is_file():
        ref_gr = ase_read(slabs_dir / "ref_graphene.extxyz", format="extxyz")
    else:
        ref_gr = graphene(a=2.46, size=(4, 4, 1), vacuum=7.5)
    ref_gr.pbc = [True, True, False]
    ref_h2 = molecule("H2", vacuum=7.5)
    ref_h2.pbc = True
    ref_ch4 = molecule("CH4", vacuum=7.5)
    ref_ch4.pbc = True

    table = {
        cid: {
            "rank": lb.get(cid, {}).get("rank"),
            "material_class": lb.get(cid, {}).get("material_class", cid.split("_")[0]),
            "composition": lb.get(cid, {}).get("composition", cid),
            "models": {},
        }
        for cid in cids
    }
    if lb:
        for cid in cids:
            if cid in lb and lb[cid].get("e_act_ev") is not None:
                table[cid]["models"]["esen-md-direct-onnx"] = {
                    "de_c_ev": lb[cid].get("de_c_ev"),
                    "de_h_ev": lb[cid].get("de_h_ev"),
                    "e_act_ev": lb[cid].get("e_act_ev"),
                    "e_act_eff_ev": lb[cid].get("e_act_eff_ev"),
                }

    for mname in args.models:
        predictor = pretrained_mlip.get_predict_unit(mname, device=args.device)
        calc = FAIRChemCalculator(predictor, task_name=args.task)
        ec_ref = relax_e(ref_gr, calc, steps=0) / len(ref_gr)
        eh2 = relax_e(ref_h2, calc, steps=0)
        ech4 = relax_e(ref_ch4, calc, steps=0)
        for cid in cids:
            src_path, src_fmt = slab_sources[cid]
            sl = ase_read(src_path, format=src_fmt)
            sl.pbc = [True, True, False]
            mcls = table[cid]["material_class"]
            es = relax_e(sl, calc, steps=0)
            ec = relax_e(add_adsorbate(sl, "C", 1.55 if mcls in ("SAC", "DAC", "MetalFreeCarbon") else 1.15, mcls), calc) - es - ec_ref
            eh = relax_e(add_adsorbate(sl, "H", 1.50 if mcls in ("SAC", "DAC", "MetalFreeCarbon") else 1.00, mcls), calc) - es - 0.5 * eh2
            ech3_abs = relax_e(add_ch3_top(sl, mcls), calc)
            de_rxn = (ech3_abs - es) + (eh + 0.5 * eh2) - ech4
            ea = max(0.87 + 0.75 * de_rxn, max(de_rxn, 0.05))
            table[cid]["models"][mname] = {
                "de_c_ev": round(ec, 4),
                "de_h_ev": round(eh, 4),
                "de_rxn_ch3_h_ev": round(de_rxn, 4),
                "e_act_ev": round(ea, 4),
            }

    print(f"\n{'Rk':>3s} | {'Class':14s} | {'Comp':16s} | {'Dir':>5s} | {'Cons':>5s} | {'UMA':>5s} | {'dEH_c':>6s} | {'Spread':>6s} | Tag")
    for cid, rec in table.items():
        ms = rec["models"]
        eas = [v["e_act_ev"] for v in ms.values() if v.get("e_act_ev") is not None]
        lo, hi = min(eas), max(eas)
        spread = hi - lo
        tag = (
            "HIGH-DISAGREEMENT (DFT!)"
            if spread > 0.35
            else ("CONSENSUS ACTIVE" if hi <= 1.05 else "CONSENSUS MODERATE/SLOW")
        )
        rec["e_act_spread_ev"] = round(spread, 4)
        rec["tag"] = tag
        rk = f"{rec['rank']:3d}" if rec["rank"] is not None else "  -"
        fmt_ea = lambda k: f"{ms[k]['e_act_ev']:5.2f}" if k in ms and ms[k].get("e_act_ev") is not None else "    -"
        deh_c = ms.get("esen-sm-conserving-all-oc25", {}).get("de_h_ev")
        deh_s = f"{deh_c:+6.2f}" if deh_c is not None else "     -"
        print(
            f"{rk} | {rec['material_class']:14s} | {rec['composition']:16s} | "
            f"{fmt_ea('esen-md-direct-onnx')} | {fmt_ea('esen-sm-conserving-all-oc25')} | "
            f"{fmt_ea('uma-s-1p2')} | {deh_s} | {spread:6.3f} | {tag}"
        )

    out_path = args.results_dir / "evidence" / "triangulation_frontier.json"
    out_path.write_text(json.dumps(table, indent=2) + "\n")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
