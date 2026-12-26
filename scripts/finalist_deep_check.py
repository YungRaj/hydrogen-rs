#!/usr/bin/env python3
"""Deep dual-MLIP + pre-carburized surface verification on top pyrolysis finalists (GPU 0).

For each finalist + pure-metal control on 3x3x4 (36-atom) slabs:
  1. Evaluates explicit CH3* + H*, C*, H*, and multi-site O* with BOTH
     `esen-sm-conserving-all-oc25` AND `uma-s-1p2` (`task=oc25`) on identical slabs.
  2. Pre-carburizes the slab (adds 1 relaxed surface-hollow C* at an adjacent site) and
     re-evaluates CH3* + H* activation barrier and O* binding on the carburized surface
     to test steady-state carbon-coverage resilience.
  3. Computes 1073 K NIST-JANAF Gibbs oxidation limits `(p_H2O / p_H2)*` for both models.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ase import Atom
from ase.build import bcc110, fcc111, hcp0001, graphene, molecule
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.optimize import BFGS
from fairchem.core import FAIRChemCalculator, pretrained_mlip

from ab_initio_thermo import classify_oxidation_1073k, critical_h2o_h2_ratio_1073k, dg_c_vs_graphene_1073k, dg_h_1073k
from reality_stress_test import DNN_FALLBACK, add_ads_hollow, add_ch3_top, build_alloy_slab, relax

FINALISTS = [
    ("Ni", ["Ni"], "fcc111"),
    ("Fe", ["Fe"], "bcc110"),
    ("Co", ["Co"], "fcc111"),
    ("Ru", ["Ru"], "hcp0001"),
    ("Co-Cr-Fe", ["Co", "Cr", "Fe"], "fcc111"),
    ("Fe-Cu-W", ["Fe", "Cu", "W"], "fcc111"),
    ("Fe-Co-Ni-Cu", ["Fe", "Co", "Ni", "Cu"], "fcc111"),
    ("Fe-Co-Ni", ["Fe", "Co", "Ni"], "fcc111"),
    ("Fe-Co-Ni-Mo", ["Fe", "Co", "Ni", "Mo"], "fcc111"),
    ("Ni-Cu-Fe", ["Ni", "Cu", "Fe"], "fcc111"),
    ("Fe-Co-Cu-Re", ["Fe", "Co", "Cu", "Re"], "fcc111"),
    ("W-Co-Re", ["W", "Co", "Re"], "fcc111"),
    ("Re-Co-Fe", ["Re", "Co", "Fe"], "fcc111"),
    ("Re-Co-Ni", ["Re", "Co", "Ni"], "fcc111"),
    ("Ni-Fe-Re", ["Ni", "Fe", "Re"], "fcc111"),
    ("Fe-Co-Mo-Re", ["Fe", "Co", "Mo", "Re"], "fcc111"),
]


def build_finalist_slab(elems, phase, rng):
    if len(elems) == 1 and phase == "hcp0001" and elems[0] == "Ru":
        sl = hcp0001("Ru", size=(3, 3, 4), a=2.706, c=4.282, vacuum=6.0)
        sl.pbc = [True, True, False]
        sl.info.clear()
        zs = np.sort(np.unique(np.round(sl.positions[:, 2], 1)))
        z_cut = zs[len(zs) // 2 - 1] + 0.15
        sl.set_constraint(FixAtoms(indices=[i for i, a in enumerate(sl) if a.position[2] <= z_cut]))
        return sl
    return build_alloy_slab(elems, phase, rng, size=(3, 3, 4), vacuum=6.0)


def distinct_o_sites(sl, anchor_i, max_sites=4):
    zmax = sl.positions[:, 2].max()
    top = [i for i, p in enumerate(sl.positions) if p[2] > zmax - 0.6]
    sites = [anchor_i]
    seen = {sl.symbols[anchor_i]}
    for i in top:
        if len(sites) >= max_sites:
            break
        if sl.symbols[i] not in seen and i not in sites:
            sites.append(i)
            seen.add(sl.symbols[i])
    for i in top:
        if len(sites) >= max_sites:
            break
        if i not in sites:
            sites.append(i)
    return sites


def pick_distant_site(sl, anchor_i):
    zmax = sl.positions[:, 2].max()
    top = [i for i, p in enumerate(sl.positions) if p[2] > zmax - 0.6 and i != anchor_i]
    p0 = sl.positions[anchor_i]
    diffs, dists = find_mic(sl.positions[top] - p0, cell=sl.cell, pbc=[True, True, False])
    return int(top[int(np.argmax(dists))])


def eval_model_on_slabs(model_name, device, slab_bundle):
    predictor = pretrained_mlip.get_predict_unit(model_name, device=device)
    calc = FAIRChemCalculator(predictor, task_name="oc25")

    ref_gr = graphene(a=2.46, size=(4, 4, 1), vacuum=7.5); ref_gr.pbc = [True, True, False]
    _, egr = relax(ref_gr, calc, steps=0); ec_ref = egr / len(ref_gr)
    ref_h2 = molecule("H2", vacuum=7.5); ref_h2.pbc = True; _, eh2 = relax(ref_h2, calc, steps=0)
    ref_ch4 = molecule("CH4", vacuum=7.5); ref_ch4.pbc = True; _, ech4 = relax(ref_ch4, calc, steps=0)
    ref_h2o = molecule("H2O", vacuum=7.5); ref_h2o.pbc = True; _, eh2o = relax(ref_h2o, calc, steps=0)
    eo_ref = eh2o - eh2

    out = {}
    for name, info in slab_bundle.items():
        sl0 = info["slab"]
        anc = info["anchor"]
        far_i = info["far_anchor"]
        o_sites = info["o_sites"]

        sl, es = relax(sl0, calc, steps=20, fmax=0.06)
        _, ec_tot = relax(add_ads_hollow(sl, "C", 1.15, anc), calc, steps=20, fmax=0.06)
        _, eh_tot = relax(add_ads_hollow(sl, "H", 1.00, anc), calc, steps=20, fmax=0.06)
        _, ech3_tot = relax(add_ch3_top(sl, anc), calc, steps=20, fmax=0.06)
        dc = ec_tot - es - ec_ref
        dh = eh_tot - es - 0.5 * eh2
        drxn = (ech3_tot - es) + (eh_tot - es) - ech4
        ea = max(0.87 + 0.75 * drxn, max(drxn, 0.05))

        deos = []
        for oi in o_sites:
            _, eo_tot = relax(add_ads_hollow(sl, "O", 1.15, oi), calc, steps=18, fmax=0.06)
            deos.append(eo_tot - es - eo_ref)
        deo_min = float(np.min(deos))
        deo_avg = float(np.mean(deos))

        # Pre-carburized surface: add 1 C* at far hollow site, freeze substrate+C*, probe CH3*+H* at anchor
        sl_c, es_c = relax(add_ads_hollow(sl, "C", 1.15, far_i), calc, steps=20, fmax=0.06)
        _, eh_c_tot = relax(add_ads_hollow(sl_c, "H", 1.00, anc), calc, steps=20, fmax=0.06)
        _, ech3_c_tot = relax(add_ch3_top(sl_c, anc), calc, steps=20, fmax=0.06)
        drxn_c = (ech3_c_tot - es_c) + (eh_c_tot - es_c) - ech4
        ea_carb = max(0.87 + 0.75 * drxn_c, max(drxn_c, 0.05))

        tier, r_crit = classify_oxidation_1073k(deo_min)
        out[name] = {
            "ea_ev": round(float(ea), 4),
            "ea_carburized_ev": round(float(ea_carb), 4),
            "delta_ea_carburized_ev": round(float(ea_carb - ea), 4),
            "de_c_ev": round(float(dc), 4),
            "de_h_ev": round(float(dh), 4),
            "de_o_min_ev": round(deo_min, 4),
            "de_o_mean_ev": round(deo_avg, 4),
            "dg_c_gr_1073k_ev": round(dg_c_vs_graphene_1073k(dc), 4),
            "dg_h_0p5bar_1073k_ev": round(dg_h_1073k(dh, 0.5), 4),
            "crit_h2o_h2_ratio_1073k": r_crit,
            "ox_tier_1073k": tier,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("finalist_deep_check.json"))
    args = ap.parse_args()

    # Build identical 3x3x4 slabs for both models
    slab_bundle = {}
    for name, elems, phase in FINALISTS:
        rng = np.random.default_rng(17 + sum((i + 1) * ord(c) for i, c in enumerate(name)))
        sl = build_finalist_slab(elems, phase, rng)
        zmax = sl.positions[:, 2].max()
        top = [i for i, p in enumerate(sl.positions) if p[2] > zmax - 0.6]
        syms = sl.get_chemical_symbols()
        act = [i for i in top if syms[i] not in {"Cu", "Ag", "Au"}]
        anc = act[0] if act else top[0]
        slab_bundle[name] = {
            "elements": elems,
            "phase": phase,
            "slab": sl,
            "anchor": anc,
            "far_anchor": pick_distant_site(sl, anc),
            "o_sites": distinct_o_sites(sl, anc, 4),
        }

    models = ["esen-sm-conserving-all-oc25", "uma-s-1p2"]
    per_model = {}
    for m in models:
        print(f"Running {m} on {len(slab_bundle)} finalists...", flush=True)
        per_model[m] = eval_model_on_slabs(m, args.device, slab_bundle)

    summary = {}
    print(
        f"\n{'Finalist':14s} | {'Ph':3s} | {'Ea_eSEN':7s} | {'Ea_UMA':6s} | {'Ea_Carb(E/U)':13s} | "
        f"{'dEO_min(E/U)':13s} | {'dEC(E/U)':11s} | {'Tier(eSEN)'}"
    )
    print("-" * 112)
    for name, elems, phase in FINALISTS:
        e1 = per_model["esen-sm-conserving-all-oc25"][name]
        e2 = per_model["uma-s-1p2"][name]
        ph = "BCC" if phase == "bcc110" else ("HCP" if phase == "hcp0001" else "FCC")
        print(
            f"{name:14s} | {ph:3s} | {e1['ea_ev']:7.3f} | {e2['ea_ev']:6.3f} | "
            f"{e1['ea_carburized_ev']:5.2f} / {e2['ea_carburized_ev']:5.2f} | "
            f"{e1['de_o_min_ev']:+5.2f} / {e2['de_o_min_ev']:+5.2f} | "
            f"{e1['de_c_ev']:+5.2f}/{e2['de_c_ev']:+5.2f} | {e1['ox_tier_1073k']}"
        )
        summary[name] = {
            "elements": elems,
            "phase": phase,
            "esen_conserving": e1,
            "uma_s_1p2": e2,
            "ea_spread_ev": round(abs(e1["ea_ev"] - e2["ea_ev"]), 4),
            "deo_spread_ev": round(abs(e1["de_o_min_ev"] - e2["de_o_min_ev"]), 4),
        }

    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
