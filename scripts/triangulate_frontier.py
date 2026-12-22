#!/usr/bin/env python3
"""Cross-model active-learning triangulation (consensus + high-disagreement discovery frontier).

Evaluates DFT-exported slabs with eSEN-sm-conserving-all-oc25 and UMA-s-1p2 (plus explicit CH3*+H*)
and compares against eSEN-MD-Direct ONNX results from cross_class_leaderboard.json.
Never discards disagreements: flags high-spread candidates as prime first-principles DFT targets.
"""
import argparse, json, os, sys
from pathlib import Path
from ase import Atom
from ase.build import molecule
from ase.constraints import FixAtoms
from ase.io import read as ase_read
from ase.optimize import BFGS
from fairchem.core import FAIRChemCalculator, pretrained_mlip


def add_hollow(slab, sym, h):
    st = slab.copy()
    zmax = st.positions[:, 2].max()
    top = st.positions[st.positions[:, 2] > zmax - 0.5]
    c = top[:3].mean(axis=0)
    st.append(Atom(sym, position=[c[0], c[1], zmax + h]))
    st.set_constraint(FixAtoms(indices=list(range(len(slab)))))
    return st


def add_ch3_top(slab):
    st = slab.copy()
    zmax = st.positions[:, 2].max()
    top_idx = [i for i, a in enumerate(st) if a.position[2] > zmax - 0.5]
    sx, sy, sz = st.positions[top_idx[0]]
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
    ap.add_argument("results_dir", type=Path, help="Campaign results directory (contains dft/ and evidence/)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models", nargs="+", default=["esen-sm-conserving-all-oc25", "uma-s-1p2"])
    ap.add_argument("--task", default="oc25")
    args = ap.parse_args()

    dft_dir = args.results_dir / "dft"
    lb_path = args.results_dir / "evidence" / "cross_class_leaderboard.json"
    lb = {f"{r['material_class']}_{r['global_index']}": r for r in json.loads(lb_path.read_text())} if lb_path.is_file() else {}
    cids = sorted(
        d.name for d in dft_dir.iterdir()
        if d.is_dir() and not d.name.startswith("ref_") and "__" not in d.name and (d / "pw.in").is_file()
    )
    if not cids:
        print(f"No clean slab pw.in files found under {dft_dir}", file=sys.stderr)
        return 1

    ref_gr = ase_read(dft_dir / "ref_graphene" / "pw.in", format="espresso-in")
    ref_gr.pbc = [True, True, False]
    ref_h2 = molecule("H2", vacuum=7.5); ref_h2.pbc = True
    ref_ch4 = molecule("CH4", vacuum=7.5); ref_ch4.pbc = True

    table = {cid: {"composition": lb.get(cid, {}).get("composition", cid), "models": {}} for cid in cids}
    if lb:
        for cid in cids:
            if cid in lb and lb[cid].get("e_act_ev") is not None:
                table[cid]["models"]["esen-md-direct-onnx"] = {
                    "de_c_ev": lb[cid].get("de_c_ev"),
                    "de_h_ev": lb[cid].get("de_h_ev"),
                    "e_act_ev": lb[cid]["e_act_ev"],
                }

    for mname in args.models:
        predictor = pretrained_mlip.get_predict_unit(mname, device=args.device)
        calc = FAIRChemCalculator(predictor, task_name=args.task)
        ec_ref = relax_e(ref_gr, calc, steps=0) / len(ref_gr)
        eh2 = relax_e(ref_h2, calc, steps=0)
        ech4 = relax_e(ref_ch4, calc, steps=0)
        for cid in cids:
            sl = ase_read(dft_dir / cid / "pw.in", format="espresso-in")
            sl.pbc = [True, True, False]
            es = relax_e(sl, calc, steps=0)
            ec = relax_e(add_hollow(sl, "C", 1.15), calc) - es - ec_ref
            eh = relax_e(add_hollow(sl, "H", 1.00), calc) - es - 0.5 * eh2
            ech3_abs = relax_e(add_ch3_top(sl), calc)
            de_rxn = (ech3_abs - es) + (eh + 0.5 * eh2) - ech4
            ea = max(0.87 + 0.75 * de_rxn, max(de_rxn, 0.05))
            table[cid]["models"][mname] = {
                "de_c_ev": round(ec, 4),
                "de_h_ev": round(eh, 4),
                "de_rxn_ch3_h_ev": round(de_rxn, 4),
                "e_act_ev": round(ea, 4),
            }

    print(f"\n{'CID':24s} | {'Comp':16s} | {'Min Ea':>7s} | {'Max Ea':>7s} | {'Spread':>7s} | Tag")
    for cid, rec in table.items():
        eas = [v["e_act_ev"] for v in rec["models"].values() if v.get("e_act_ev") is not None]
        lo, hi = min(eas), max(eas)
        spread = hi - lo
        tag = "HIGH-DISAGREEMENT (send to DFT!)" if spread > 0.35 else ("CONSENSUS ACTIVE" if hi <= 1.05 else "CONSENSUS MODERATE/SLOW")
        rec["e_act_spread_ev"] = round(spread, 4)
        rec["tag"] = tag
        print(f"{cid:24s} | {rec['composition']:16s} | {lo:7.3f} | {hi:7.3f} | {spread:7.3f} | {tag}")

    out_path = args.results_dir / "evidence" / "triangulation_frontier.json"
    out_path.write_text(json.dumps(table, indent=2) + "\n")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
