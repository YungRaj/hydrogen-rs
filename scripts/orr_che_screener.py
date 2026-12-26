#!/usr/bin/env python3
"""Dual-MLIP 4-electron CHE PEMFC ORR cathode screener + Pourbaix stability + QE DFT export.

Evaluates explicit O*, OH*, and OOH* adsorption free energies (Norskov et al. 2004 CHE at
298-353 K) using BOTH `esen-sm-conserving-all-oc25` and `uma-s-1p2` (`task=oc25`) across:
  - Pure Pt(111) benchmark control (exp. U_L ~ 0.78-0.80 V, eta ~ 0.43-0.45 V)
  - Ultra-low-Pt / Pt-skin alloys (Pt3Ni, Pt3Co, Pt3Fe, Pt3Cu, Pt-Co-Ni, Pt-Fe-Co-Ni, Pd3Co, Ir-Co)
  - PGM-free M-N4-C single-atom catalysts (Fe, Co, Mn, Ni, Cr, Cu on divacancy N4-graphene)
  - PGM-free M1-M2-N6-C dual-atom catalysts (Fe-Co, Fe-Ni, Fe-Mn, Co-Ni)

Optionally exports the top ORR winners (clean, *OH, *O, *OOH) to 50 Ry QE pw.in jobs.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ase import Atom
from ase.build import fcc111, graphene, molecule
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from fairchem.core import FAIRChemCalculator, pretrained_mlip

from dft_benchmark_suite import MAG_ELEMENTS, discover_upfs, relax, write_job_dir

# Standard Norskov et al. (2004) ZPE - T*S corrections at 298-353 K (eV)
CORR_OH = 0.35
CORR_O = 0.05
CORR_OOH = 0.40

DISS_POT_V = {
    "Au": 1.50, "Pt": 1.18, "Ir": 1.16, "Pd": 0.95, "Rh": 0.76, "Ru": 0.46,
    "Cu": 0.34, "Ni": -0.26, "Co": -0.28, "Fe": -0.44, "Cr": -0.74, "Mn": -1.18,
}

# (name, kind, elements, counts_or_pair, pourbaix_tier)
ORR_CANDIDATES = [
    ("Pt_fcc111", "alloy", ["Pt"], {"Pt": 12}, "noble_acid_stable"),
    ("Pt3Ni_skin", "pt_skin", ["Pt", "Ni"], {"sub": "Ni"}, "pt_skin_protected_alloy"),
    ("Pt3Co_skin", "pt_skin", ["Pt", "Co"], {"sub": "Co"}, "pt_skin_protected_alloy"),
    ("Pt3Fe_skin", "pt_skin", ["Pt", "Fe"], {"sub": "Fe"}, "pt_skin_protected_alloy"),
    ("Pt3Cu_skin", "pt_skin", ["Pt", "Cu"], {"sub": "Cu"}, "pt_skin_protected_alloy"),
    ("Pt-Co-Ni_skin", "pt_skin_multi", ["Pt", "Co", "Ni"], {"subs": ["Co", "Ni"]}, "pt_skin_protected_alloy"),
    ("Pt-Fe-Co-Ni_skin", "pt_skin_multi", ["Pt", "Fe", "Co", "Ni"], {"subs": ["Fe", "Co", "Ni"]}, "pt_skin_protected_alloy"),
    ("Pd3Co_skin", "pd_skin", ["Pd", "Co"], {"sub": "Co"}, "pt_skin_protected_alloy"),
    ("Ir3Co_skin", "ir_skin", ["Ir", "Co"], {"sub": "Co"}, "pt_skin_protected_alloy"),
    ("SAC_Fe-N4-C", "sac", ["Fe"], {"m": "Fe"}, "m_nx_carbon_stabilized"),
    ("SAC_Co-N4-C", "sac", ["Co"], {"m": "Co"}, "m_nx_carbon_stabilized"),
    ("SAC_Mn-N4-C", "sac", ["Mn"], {"m": "Mn"}, "m_nx_carbon_stabilized"),
    ("SAC_Ni-N4-C", "sac", ["Ni"], {"m": "Ni"}, "m_nx_carbon_stabilized"),
    ("SAC_Cr-N4-C", "sac", ["Cr"], {"m": "Cr"}, "m_nx_carbon_stabilized"),
    ("SAC_Cu-N4-C", "sac", ["Cu"], {"m": "Cu"}, "m_nx_carbon_stabilized"),
    ("DAC_Fe-Co-N6-C", "dac", ["Fe", "Co"], {"m1": "Fe", "m2": "Co"}, "m_nx_carbon_stabilized"),
    ("DAC_Fe-Ni-N6-C", "dac", ["Fe", "Ni"], {"m1": "Fe", "m2": "Ni"}, "m_nx_carbon_stabilized"),
    ("DAC_Fe-Mn-N6-C", "dac", ["Fe", "Mn"], {"m1": "Fe", "m2": "Mn"}, "m_nx_carbon_stabilized"),
]


def build_sac_n4_graphene(metal: str):
    gr = graphene(a=2.46, size=(4, 4, 1), vacuum=7.5)
    gr.pbc = [True, True, False]
    pos = gr.positions
    center = 0.5 * (gr.cell[0] + gr.cell[1])
    dists = np.linalg.norm(pos[:, :2] - center[:2], axis=1)
    # Remove 2 central C atoms to make a divacancy, convert 4 nearest C to N, place M at center
    rem = list(np.argsort(dists)[:2])
    mid = 0.5 * (pos[rem[0]] + pos[rem[1]])
    keep = [i for i in range(len(gr)) if i not in rem]
    sl = gr[keep]
    d_mid = np.linalg.norm(sl.positions[:, :2] - mid[:2], axis=1)
    n_idx = list(np.argsort(d_mid)[:4])
    syms = list(sl.get_chemical_symbols())
    for ni in n_idx:
        syms[ni] = "N"
    sl.set_chemical_symbols(syms)
    sl.append(Atom(metal, position=[mid[0], mid[1], mid[2]]))
    sl.pbc = [True, True, False]
    sl.info.clear()
    # Freeze outer C ring; allow M + 4 N to relax
    freeze = [i for i in range(len(sl) - 1) if i not in n_idx]
    sl.set_constraint(FixAtoms(indices=freeze))
    return sl, len(sl) - 1


def build_dac_n6_graphene(m1: str, m2: str):
    sl, m1_i = build_sac_n4_graphene(m1)
    # Substitute one coordinated N with m2 shifted slightly to form M1-M2 dimer site
    m1_p = sl.positions[m1_i]
    n_idx = [i for i, s in enumerate(sl.get_chemical_symbols()) if s == "N"]
    # Pick closest N along x
    pick_n = n_idx[0]
    syms = list(sl.get_chemical_symbols())
    syms[pick_n] = m2
    sl.set_chemical_symbols(syms)
    # Place m2 at ~2.35 A from m1
    v = sl.positions[pick_n] - m1_p
    v[2] = 0.0
    v = v / (np.linalg.norm(v) + 1e-8)
    sl.positions[pick_n] = [m1_p[0] + 2.35 * v[0], m1_p[1] + 2.35 * v[1], m1_p[2] + 0.15]
    return sl, m1_i


def build_orr_slab(kind: str, cfg: dict):
    if kind == "sac":
        return build_sac_n4_graphene(cfg["m"])
    if kind == "dac":
        return build_dac_n6_graphene(cfg["m1"], cfg["m2"])
    host = "Pd" if kind == "pd_skin" else ("Ir" if kind == "ir_skin" else "Pt")
    alat = {"Pt": 3.924, "Pd": 3.891, "Ir": 3.839}[host]
    # Slight compressive strain (~2%) typical of Pt3M/Pd3M subsurface alloy core
    if kind != "alloy":
        alat *= 0.985
    sl = fcc111(host, size=(2, 2, 3), a=alat, vacuum=6.0)
    sl.pbc = [True, True, False]
    sl.info.clear()
    zs = np.sort(np.unique(np.round(sl.positions[:, 2], 1)))
    z_mid = zs[1]
    mid_idx = [i for i, p in enumerate(sl.positions) if abs(p[2] - z_mid) < 0.3]
    syms = list(sl.get_chemical_symbols())
    if kind in ("pt_skin", "pd_skin", "ir_skin"):
        # Replace 2 of 4 subsurface (layer 2) atoms with 3d promoter -> Pt-skin over Pt3M subsurface
        for i in mid_idx[:2]:
            syms[i] = cfg["sub"]
    elif kind == "pt_skin_multi":
        subs = cfg["subs"]
        for k, i in enumerate(mid_idx):
            if k < len(subs):
                syms[i] = subs[k]
    sl.set_chemical_symbols(syms)
    sl.set_constraint(FixAtoms(indices=[i for i, p in enumerate(sl.positions) if p[2] <= zs[0] + 0.2]))
    top_idx = [i for i, p in enumerate(sl.positions) if p[2] >= zs[-1] - 0.2]
    return sl, top_idx[0]


def add_orr_ads(sl, kind: str, anchor_i: int, ads: str):
    at = sl.copy()
    sx, sy, sz = at.positions[anchor_i]
    h0 = 1.85 if kind in ("sac", "dac") else 1.98
    if ads == "OH":
        at.append(Atom("O", position=[sx, sy, sz + h0]))
        at.append(Atom("H", position=[sx + 0.62, sy, sz + h0 + 0.76]))
    elif ads == "O":
        if kind in ("sac", "dac"):
            at.append(Atom("O", position=[sx, sy, sz + 1.65]))
        else:
            # FCC hollow site for O* on close-packed metal
            zmax = at.positions[:, 2].max()
            top = [i for i, p in enumerate(at.positions) if p[2] > zmax - 0.6 and i != anchor_i]
            diffs, dists = find_mic(at.positions[top] - at.positions[anchor_i], cell=at.cell, pbc=[True, True, False])
            order = np.argsort(dists)[:2]
            c = at.positions[anchor_i] + (diffs[order[0]] + diffs[order[1]]) / 3.0
            at.append(Atom("O", position=[c[0], c[1], zmax + 1.25]))
    elif ads == "OOH":
        at.append(Atom("O", position=[sx, sy, sz + h0]))
        at.append(Atom("O", position=[sx + 1.15, sy, sz + h0 + 0.86]))
        at.append(Atom("H", position=[sx + 1.82, sy, sz + h0 + 0.16]))
    at.set_constraint(FixAtoms(indices=list(range(len(sl)))))
    return at


def che_metrics(es: float, e_oh: float, e_o: float, e_ooh: float, eh2: float, eh2o: float) -> dict:
    dg_oh = (e_oh - es - (eh2o - 0.5 * eh2)) + CORR_OH
    dg_o = (e_o - es - (eh2o - eh2)) + CORR_O
    dg_ooh = (e_ooh - es - (2.0 * eh2o - 1.5 * eh2)) + CORR_OOH
    steps = [4.92 - dg_ooh, dg_ooh - dg_o, dg_o - dg_oh, dg_oh]
    u_l = float(min(steps))
    pds = ["O2->OOH*", "OOH*->O*", "O*->OH*", "OH*->H2O"][int(np.argmin(steps))]
    eta = max(0.0, 1.23 - u_l)
    return {
        "dg_oh_ev": round(dg_oh, 4),
        "dg_o_ev": round(dg_o, 4),
        "dg_ooh_ev": round(dg_ooh, 4),
        "u_l_v": round(u_l, 4),
        "eta_orr_v": round(eta, 4),
        "pds": pds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("orr_che_results.json"))
    ap.add_argument("--export-qe-dir", type=Path, default=None)
    ap.add_argument("--pseudo-dir", type=Path, default=Path.home() / "hydrogen-work/deps/qe_pseudos")
    ap.add_argument("--export-top", type=int, default=4)
    args = ap.parse_args()

    slabs = {}
    for name, kind, elems, cfg, tier in ORR_CANDIDATES:
        sl, anc = build_orr_slab(kind, cfg)
        slabs[name] = {"kind": kind, "elements": elems, "tier": tier, "slab": sl, "anchor": anc}

    per_model = {}
    relaxed_for_dft = {}
    for mname in ("esen-sm-conserving-all-oc25", "uma-s-1p2"):
        print(f"Running {mname} ORR 4e- CHE screening on {len(slabs)} cathodes...", flush=True)
        predictor = pretrained_mlip.get_predict_unit(mname, device=args.device)
        calc = FAIRChemCalculator(predictor, task_name="oc25")
        ref_h2 = molecule("H2", vacuum=7.5); ref_h2.pbc = True; _, eh2 = relax(ref_h2, calc, steps=0)
        ref_h2o = molecule("H2O", vacuum=7.5); ref_h2o.pbc = True; _, eh2o = relax(ref_h2o, calc, steps=0)

        m_res = {}
        for name, info in slabs.items():
            sl, es = relax(info["slab"], calc, steps=25, fmax=0.05)
            st_oh, e_oh = relax(add_orr_ads(sl, info["kind"], info["anchor"], "OH"), calc, steps=30, fmax=0.05)
            st_o, e_o = relax(add_orr_ads(sl, info["kind"], info["anchor"], "O"), calc, steps=30, fmax=0.05)
            st_ooh, e_ooh = relax(add_orr_ads(sl, info["kind"], info["anchor"], "OOH"), calc, steps=35, fmax=0.05)
            m_res[name] = che_metrics(es, e_oh, e_o, e_ooh, eh2, eh2o)
            if mname == "esen-sm-conserving-all-oc25":
                relaxed_for_dft[name] = {"clean": sl, "OH": st_oh, "O": st_o, "OOH": st_ooh}
        per_model[mname] = m_res

    rows = []
    for name, kind, elems, _, tier in ORR_CANDIDATES:
        e1 = per_model["esen-sm-conserving-all-oc25"][name]
        e2 = per_model["uma-s-1p2"][name]
        eta_mean = 0.5 * (e1["eta_orr_v"] + e2["eta_orr_v"])
        rows.append({
            "name": name, "kind": kind, "elements": elems, "pourbaix_tier": tier,
            "pgm_free": not any(e in {"Pt", "Pd", "Ir", "Rh", "Ru", "Au"} for e in elems),
            "eta_mean_v": round(eta_mean, 4),
            "eta_spread_v": round(abs(e1["eta_orr_v"] - e2["eta_orr_v"]), 4),
            "esen_conserving": e1,
            "uma_s_1p2": e2,
        })
    rows.sort(key=lambda r: r["eta_mean_v"])

    print(
        f"\n{'Cathode':18s} | {'PGM-free':8s} | {'U_L(E/U) V':12s} | {'eta(E/U) V':12s} | "
        f"{'dGOH(E/U)':11s} | {'PDS(eSEN)':9s} | {'Pourbaix Tier'}"
    )
    print("-" * 112)
    for r in rows:
        e1, e2 = r["esen_conserving"], r["uma_s_1p2"]
        print(
            f"{r['name']:18s} | {str(r['pgm_free']):8s} | {e1['u_l_v']:5.2f} / {e2['u_l_v']:4.2f} | "
            f"{e1['eta_orr_v']:5.2f} / {e2['eta_orr_v']:4.2f} | "
            f"{e1['dg_oh_ev']:+5.2f}/{e2['dg_oh_ev']:+5.2f} | {e1['pds']:9s} | {r['pourbaix_tier']}"
        )

    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nWrote {args.out}")

    if args.export_qe_dir:
        args.export_qe_dir.mkdir(parents=True, exist_ok=True)
        upfs = discover_upfs(args.pseudo_dir)
        # Always include Pt(111) control + top PGM-free + top Pt-skin winners
        picks = []
        for pred in (
            lambda r: r["name"] == "Pt_fcc111",
            lambda r: r["pgm_free"],
            lambda r: not r["pgm_free"] and r["name"] != "Pt_fcc111",
        ):
            for r in rows:
                if pred(r) and r["name"] not in picks:
                    picks.append(r["name"])
                    if len(picks) >= args.export_top:
                        break
        for r in rows:
            if len(picks) >= args.export_top:
                break
            if r["name"] not in picks:
                picks.append(r["name"])

        jobs = []
        meta = {}
        for name in picks:
            row = next(r for r in rows if r["name"] == name)
            sts = relaxed_for_dft[name]
            syms = sts["clean"].get_chemical_symbols()
            is_mag = any(e in MAG_ELEMENTS for e in syms)
            kpts = (2, 2, 1)
            meta[name] = row
            for tag, st in (("", sts["clean"]), ("__OH", sts["OH"]), ("__O", sts["O"]), ("__OOH", sts["OOH"])):
                jname = f"{name}{tag}"
                mode = write_job_dir(args.export_qe_dir / jname, st, args.pseudo_dir, upfs, is_mag, kpts, 50.0)
                jobs.append((jname, mode))
        (args.export_qe_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        (args.export_qe_dir / "jobs.tsv").write_text("\n".join(f"{j}\t{m}" for j, m in jobs) + "\n")
        print(f"Exported {len(jobs)} 50 Ry QE ORR CHE jobs for {picks} -> {args.export_qe_dir}")


if __name__ == "__main__":
    main()
