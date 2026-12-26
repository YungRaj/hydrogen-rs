#!/usr/bin/env python3
"""Non-equiatomic stoichiometry optimization around zero-PGM champions Fe-Co-Ni-Mo & Co-Cr-Fe/Ni.

Evaluates 3x3x4 (36-atom) disordered FCC(111) slabs across 3 random orderings per stoichiometry
using BOTH `esen-sm-conserving-all-oc25` and `uma-s-1p2` (explicit CH3*+H*, C*, H*, and 4-site O*),
reporting 1073 K NIST-JANAF Gibbs oxidation limits `(p_H2O/p_H2)*` and Miedema solid-solution metrics.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from ase.build import fcc111, graphene, molecule
from ase.constraints import FixAtoms
from fairchem.core import FAIRChemCalculator, pretrained_mlip

from ab_initio_thermo import classify_oxidation_1073k, dg_c_vs_graphene_1073k, dg_h_1073k
from finalist_deep_check import distinct_o_sites
from reality_stress_test import DNN_FALLBACK, add_ads_hollow, add_ch3_top, relax

R_GAS = 8.314462618
RAD = {"Fe": 1.241, "Co": 1.251, "Ni": 1.246, "Mo": 1.363, "Cr": 1.249, "Cu": 1.278}
VEC = {"Fe": 8, "Co": 9, "Ni": 10, "Mo": 6, "Cr": 6, "Cu": 11}
TM = {"Fe": 1811, "Co": 1768, "Ni": 1728, "Mo": 2896, "Cr": 2180, "Cu": 1358}
DH_PAIR = {
    ("Co", "Fe"): -1, ("Fe", "Ni"): -2, ("Co", "Ni"): 0,
    ("Cr", "Fe"): -1, ("Co", "Cr"): -4, ("Cr", "Ni"): -7,
    ("Fe", "Mo"): -2, ("Co", "Mo"): -5, ("Mo", "Ni"): -7, ("Cr", "Mo"): 0,
}

# Exact 36-atom integer counts (sum = 36) -> clean reproducible stoichiometry sweep
STOICHIOMETRIES = [
    # Fe-Co-Ni-Mo family: tuning Mo content & lowering Co cost
    ("Fe30Co30Ni30Mo10", {"Fe": 11, "Co": 11, "Ni": 10, "Mo": 4}),
    ("Fe28Co28Ni28Mo17", {"Fe": 10, "Co": 10, "Ni": 10, "Mo": 6}),
    ("Fe25Co25Ni25Mo25", {"Fe": 9, "Co": 9, "Ni": 9, "Mo": 9}),
    ("Fe22Co22Ni22Mo33", {"Fe": 8, "Co": 8, "Ni": 8, "Mo": 12}),
    ("Fe42Co22Ni20Mo17", {"Fe": 15, "Co": 8, "Ni": 7, "Mo": 6}),
    ("Fe36Co14Ni33Mo17", {"Fe": 13, "Co": 5, "Ni": 12, "Mo": 6}),
    # Co-Cr-Fe & Co-Cr-Ni family: tuning Cr to optimize wet-feed dE_O vs activity
    ("Co44Fe44Cr11", {"Co": 16, "Fe": 16, "Cr": 4}),
    ("Co42Fe42Cr17", {"Co": 15, "Fe": 15, "Cr": 6}),
    ("Co33Fe33Cr33", {"Co": 12, "Fe": 12, "Cr": 12}),
    ("Co44Ni44Cr11", {"Co": 16, "Ni": 16, "Cr": 4}),
    ("Co42Ni42Cr17", {"Co": 15, "Ni": 15, "Cr": 6}),
    ("Co33Ni33Cr33", {"Co": 12, "Ni": 12, "Cr": 12}),
    ("Co30Fe30Ni28Cr11", {"Co": 11, "Fe": 11, "Ni": 10, "Cr": 4}),
]


def miedema_metrics(counts: dict[str, int]) -> dict[str, float]:
    n_tot = sum(counts.values())
    fracs = [(el, c / n_tot) for el, c in counts.items() if c > 0]
    rbar = sum(f * RAD[el] for el, f in fracs)
    delta = 100.0 * math.sqrt(sum(f * (1.0 - RAD[el] / rbar) ** 2 for el, f in fracs))
    dhm = 0.0
    for i in range(len(fracs)):
        for j in range(i + 1, len(fracs)):
            pair = tuple(sorted((fracs[i][0], fracs[j][0])))
            dhm += 4.0 * fracs[i][1] * fracs[j][1] * DH_PAIR.get(pair, 0.0)
    dsm = -R_GAS * sum(f * math.log(f) for _, f in fracs)
    tm = sum(f * TM[el] for el, f in fracs)
    vec = sum(f * VEC[el] for el, f in fracs)
    omega = tm * dsm / (1000.0 * abs(dhm)) if abs(dhm) > 1e-6 else 999.0
    return {
        "delta_pct": round(delta, 2),
        "dh_mix_kj_mol": round(dhm, 2),
        "vec": round(vec, 2),
        "tm_k": round(tm, 0),
        "omega": round(min(omega, 999.0), 2),
    }


def build_stoich_slab(counts: dict[str, int], rng: np.random.Generator):
    syms = []
    for el, c in counts.items():
        syms.extend([el] * c)
    dnn = float(np.mean([DNN_FALLBACK[e] for e in syms]))
    sl = fcc111("Ni", size=(3, 3, 4), a=dnn * np.sqrt(2.0), vacuum=6.0)
    rng.shuffle(syms)
    sl.set_chemical_symbols(syms)
    sl.pbc = [True, True, False]
    sl.info.clear()
    zs = np.sort(np.unique(np.round(sl.positions[:, 2], 1)))
    z_cut = zs[len(zs) // 2 - 1] + 0.15
    sl.set_constraint(FixAtoms(indices=[i for i, a in enumerate(sl) if a.position[2] <= z_cut]))
    return sl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-orderings", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("stoichiometry_opt.json"))
    args = ap.parse_args()

    # Pre-build identical slabs across orderings for both models
    bundle = {}
    for name, counts in STOICHIOMETRIES:
        rng = np.random.default_rng(101 + sum((i + 1) * ord(c) for i, c in enumerate(name)))
        slabs = []
        for _ in range(args.n_orderings):
            sl = build_stoich_slab(counts, rng)
            zmax = sl.positions[:, 2].max()
            top = [i for i, p in enumerate(sl.positions) if p[2] > zmax - 0.6]
            anc = int(rng.choice(top))
            o_sites = distinct_o_sites(sl, anc, 4)
            slabs.append((sl, anc, o_sites))
        bundle[name] = {"counts": counts, "miedema": miedema_metrics(counts), "slabs": slabs}

    per_model = {}
    for mname in ("esen-sm-conserving-all-oc25", "uma-s-1p2"):
        print(f"Evaluating {mname} across {len(STOICHIOMETRIES)} stoichiometries x {args.n_orderings} orderings...", flush=True)
        predictor = pretrained_mlip.get_predict_unit(mname, device=args.device)
        calc = FAIRChemCalculator(predictor, task_name="oc25")
        ref_gr = graphene(a=2.46, size=(4, 4, 1), vacuum=7.5); ref_gr.pbc = [True, True, False]
        _, egr = relax(ref_gr, calc, steps=0); ec_ref = egr / len(ref_gr)
        ref_h2 = molecule("H2", vacuum=7.5); ref_h2.pbc = True; _, eh2 = relax(ref_h2, calc, steps=0)
        ref_ch4 = molecule("CH4", vacuum=7.5); ref_ch4.pbc = True; _, ech4 = relax(ref_ch4, calc, steps=0)
        ref_h2o = molecule("H2O", vacuum=7.5); ref_h2o.pbc = True; _, eh2o = relax(ref_h2o, calc, steps=0)
        eo_ref = eh2o - eh2

        m_out = {}
        for name, info in bundle.items():
            eas, decs, dehs, deo_mins = [], [], [], []
            for idx_o, (sl0, anc, o_sites) in enumerate(info["slabs"]):
                sl, es = relax(sl0, calc, steps=18, fmax=0.06)
                _, ec_t = relax(add_ads_hollow(sl, "C", 1.15, anc), calc, steps=18, fmax=0.06)
                _, eh_t = relax(add_ads_hollow(sl, "H", 1.00, anc), calc, steps=18, fmax=0.06)
                _, ech3_t = relax(add_ch3_top(sl, anc), calc, steps=18, fmax=0.06)
                decs.append(ec_t - es - ec_ref)
                dehs.append(eh_t - es - 0.5 * eh2)
                drxn = (ech3_t - es) + (eh_t - es) - ech4
                eas.append(max(0.87 + 0.75 * drxn, max(drxn, 0.05)))
                if idx_o == 0:
                    deos = [relax(add_ads_hollow(sl, "O", 1.15, oi), calc, steps=16, fmax=0.06)[1] - es - eo_ref for oi in o_sites]
                    deo_mins.append(float(np.min(deos)))
            deo_worst = float(np.min(deo_mins))
            tier, r_crit = classify_oxidation_1073k(deo_worst)
            m_out[name] = {
                "ea_mean_ev": round(float(np.mean(eas)), 3),
                "ea_std_ev": round(float(np.std(eas)), 3),
                "de_c_mean_ev": round(float(np.mean(decs)), 3),
                "de_h_mean_ev": round(float(np.mean(dehs)), 3),
                "de_o_min_ev": round(deo_worst, 3),
                "dg_c_gr_1073k_ev": round(dg_c_vs_graphene_1073k(float(np.mean(decs))), 3),
                "dg_h_0p5bar_1073k_ev": round(dg_h_1073k(float(np.mean(dehs)), 0.5), 3),
                "crit_h2o_h2_ratio_1073k": r_crit,
                "ox_tier_1073k": tier,
            }
        per_model[mname] = m_out

    results = {}
    print(f"\n{'Stoichiometry':18s} | {'Ea_eSEN±sd':11s} | {'Ea_UMA±sd':11s} | {'dEO(E/U)':13s} | {'dEC(E/U)':11s} | {'dH_mix':6s} | {'Tier(eSEN)'}")
    print("-" * 105)
    for name, _ in STOICHIOMETRIES:
        e1 = per_model["esen-sm-conserving-all-oc25"][name]
        e2 = per_model["uma-s-1p2"][name]
        md = bundle[name]["miedema"]
        print(
            f"{name:18s} | {e1['ea_mean_ev']:4.2f} ± {e1['ea_std_ev']:4.2f} | "
            f"{e2['ea_mean_ev']:4.2f} ± {e2['ea_std_ev']:4.2f} | "
            f"{e1['de_o_min_ev']:+5.2f} / {e2['de_o_min_ev']:+5.2f} | "
            f"{e1['de_c_mean_ev']:+5.2f}/{e2['de_c_mean_ev']:+5.2f} | "
            f"{md['dh_mix_kj_mol']:+6.2f} | {e1['ox_tier_1073k']}"
        )
        results[name] = {
            "counts": bundle[name]["counts"],
            "miedema": md,
            "esen_conserving": e1,
            "uma_s_1p2": e2,
        }
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
