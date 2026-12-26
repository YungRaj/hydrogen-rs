#!/usr/bin/env python3
"""Stage-2 Reality Stress Test for top alloy catalysts on GPU.

Tests each candidate against the four real-world failure modes missed by 2x2 FCC(111) BEP:
  1. True crystal face: BCC(110) vs FCC(111) total energy (eV/atom) on 3x3x4 (36-atom) slabs.
  2. Alloy disorder ensemble: 8 random 3x3x4 orderings with explicit relaxed CH3* + H*.
  3. Surface segregation at 1073 K: delta-E swapping each element from bulk to top layer.
  4. Subsurface carburization (dE_C_sub - dE_C_surf) & trace-H2O oxidation (dE_O vs H2O - H2).

Usage:
  python3 scripts/reality_stress_test.py --out stress_test.json W-Cr-Fe Nb-Mn-V Fe-Co-Ni-Cu Ni
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from ase import Atom
from ase.build import bcc110, fcc111, graphene, molecule
from ase.constraints import FixAtoms
from ase.data import reference_states, atomic_numbers
from ase.geometry import find_mic
from ase.optimize import BFGS
from fairchem.core import FAIRChemCalculator, pretrained_mlip

# Standard nearest-neighbor distances (Angstrom) for Vegard's-law scaling
DNN_FALLBACK = {
    "Ti": 2.89, "V": 2.62, "Cr": 2.50, "Mn": 2.54, "Fe": 2.48, "Co": 2.50, "Ni": 2.49,
    "Cu": 2.56, "Nb": 2.86, "Mo": 2.73, "Ru": 2.65, "Rh": 2.69, "Pd": 2.75, "Ta": 2.86,
    "W": 2.74, "Re": 2.74, "Ir": 2.71, "Pt": 2.77, "Au": 2.88, "Al": 2.86, "Si": 2.35,
}
VEC = {
    "Ti": 4, "Zr": 4, "Hf": 4, "V": 5, "Nb": 5, "Ta": 5, "Cr": 6, "Mo": 6, "W": 6,
    "Mn": 7, "Re": 7, "Fe": 8, "Ru": 8, "Os": 8, "Co": 9, "Rh": 9, "Ir": 9,
    "Ni": 10, "Pd": 10, "Pt": 10, "Cu": 11, "Ag": 11, "Au": 11, "Al": 3, "Si": 4,
}
NON_METALS = {"C", "N", "O", "H", "P", "S", "B"}
COINAGE = {"Cu", "Ag", "Au"}


def vegard_dnn(elems):
    return float(np.mean([DNN_FALLBACK[e] for e in elems]))


def build_alloy_slab(elems, phase, rng, size=(3, 3, 4), vacuum=6.0):
    dnn = vegard_dnn(elems)
    if phase == "bcc110":
        a_bcc = 2.0 * dnn / np.sqrt(3.0)
        sl = bcc110("Fe", size=size, a=a_bcc, vacuum=vacuum, orthogonal=False)
    else:
        a_fcc = dnn * np.sqrt(2.0)
        sl = fcc111("Ni", size=size, a=a_fcc, vacuum=vacuum)
    n = len(sl)
    if len(elems) == 1:
        syms = [elems[0]] * n
    else:
        syms = [elems[i % len(elems)] for i in range(n)]
        rng.shuffle(syms)
    sl.set_chemical_symbols(syms)
    sl.pbc = [True, True, False]
    sl.info.clear()
    # Fix bottom half of layers
    zs = np.sort(np.unique(np.round(sl.positions[:, 2], 1)))
    z_cut = zs[len(zs) // 2 - 1] + 0.15
    sl.set_constraint(FixAtoms(indices=[i for i, a in enumerate(sl) if a.position[2] <= z_cut]))
    return sl


def relax(st, calc, steps=20, fmax=0.06):
    at = st.copy()
    at.info.clear()
    at.calc = calc
    if steps > 0:
        BFGS(at, logfile=None).run(fmax=fmax, steps=steps)
    return at, float(at.get_potential_energy())


def pick_top_site(sl, rng):
    zmax = sl.positions[:, 2].max()
    top = [i for i, p in enumerate(sl.positions) if p[2] > zmax - 0.6]
    syms = sl.get_chemical_symbols()
    active = [i for i in top if syms[i] not in COINAGE and syms[i] not in NON_METALS]
    pool = active if active else top
    return int(rng.choice(pool))


def _hollow_centroid(at, anchor_i, z_ref=None):
    """Return 2D-MIC hollow centroid (x, y) and local max z around anchor_i.

    Widens the z-window when a heavily buckled relaxed slab leaves fewer than
    two neighbors within 0.6 A of the highest atom (falling back to a bridge or
    atop site only if the entire slab has fewer than two other atoms).
    """
    p0 = at.positions[anchor_i]
    zmax = float(at.positions[:, 2].max()) if z_ref is None else float(z_ref)
    top = []
    for tol in (0.6, 1.2, 2.0, 4.0):
        top = [i for i, p in enumerate(at.positions) if p[2] > zmax - tol and i != anchor_i]
        if len(top) >= 2:
            break
    if len(top) < 2:
        top = [i for i in range(len(at)) if i != anchor_i]
    if not top:
        return p0.copy(), float(p0[2])
    diffs, dists = find_mic(at.positions[top] - p0, cell=at.cell, pbc=[True, True, False])
    order = np.argsort(dists)[:2]
    if len(order) == 1:
        c = p0 + 0.5 * diffs[order[0]]
    else:
        c = p0 + (diffs[order[0]] + diffs[order[1]]) / 3.0
    nbr_idx = [anchor_i] + [top[int(k)] for k in order]
    z_local = float(np.max(at.positions[nbr_idx, 2]))
    return c, z_local


def add_ads_hollow(sl, sym, h, anchor_i):
    at = sl.copy()
    c, z_local = _hollow_centroid(at, anchor_i)
    at.append(Atom(sym, position=[c[0], c[1], z_local + h]))
    at.set_constraint(FixAtoms(indices=list(range(len(sl)))))
    return at


def add_ch3_top(sl, anchor_i):
    at = sl.copy()
    sx, sy, sz = at.positions[anchor_i]
    for sym, pos in [
        ("C", [sx, sy, sz + 2.00]),
        ("H", [sx + 1.03, sy, sz + 2.36]),
        ("H", [sx - 0.51, sy + 0.89, sz + 2.36]),
        ("H", [sx - 0.51, sy - 0.89, sz + 2.36]),
    ]:
        at.append(Atom(sym, position=pos))
    at.set_constraint(FixAtoms(indices=list(range(len(sl)))))
    return at


def _cluster_z_layers(positions, gap=0.9):
    """Cluster atom z-coordinates into discrete slab layers (ascending median z).

    Prevents a buckled single atom (e.g. +0.3 A above its layer) from being
    treated as a separate atomic layer when placing subsurface C* or swapping
    surface/subsurface atoms for segregation.
    """
    zs = np.sort(positions[:, 2])
    layers = [[float(zs[0])]]
    for z in zs[1:]:
        if z - layers[-1][-1] > gap:
            layers.append([float(z)])
        else:
            layers[-1].append(float(z))
    return [float(np.median(layer)) for layer in layers]


def add_subsurface_c(sl, anchor_i):
    at = sl.copy()
    layers = _cluster_z_layers(at.positions)
    z_top = layers[-1]
    z_sub = layers[-2] if len(layers) >= 2 else z_top - 2.0
    c, _ = _hollow_centroid(at, anchor_i, z_ref=float(at.positions[:, 2].max()))
    at.append(Atom("C", position=[c[0], c[1], 0.5 * (z_top + z_sub)]))
    # Allow C and top half of layers to relax; fix bottom half
    z_cut = layers[max(0, len(layers) // 2 - 1)] + 0.35
    at.set_constraint(FixAtoms(indices=[i for i, a in enumerate(at) if a.position[2] <= z_cut]))
    return at


def surface_segregation(sl, elems, calc, rng, n_swaps=3):
    if len(elems) <= 1:
        return {}
    layers = _cluster_z_layers(sl.positions)
    if len(layers) < 2:
        return {}
    z_top, z_sub = layers[-1], layers[-2]
    z_mid = 0.5 * (z_top + z_sub)
    z_sub_lo = 0.5 * (z_sub + layers[-3]) if len(layers) >= 3 else z_sub - 1.0
    top_idx = [i for i, p in enumerate(sl.positions) if p[2] >= z_mid]
    sub_idx = [i for i, p in enumerate(sl.positions) if z_sub_lo <= p[2] < z_mid]
    syms = np.array(sl.get_chemical_symbols())
    _, e0 = relax(sl, calc, steps=0)
    out = {}
    for el in elems:
        sub_el = [i for i in sub_idx if syms[i] == el]
        top_other = [i for i in top_idx if syms[i] != el]
        if not sub_el or not top_other:
            out[el] = None
            continue
        deltas = []
        for _ in range(n_swaps):
            i_sub = int(rng.choice(sub_el))
            i_top = int(rng.choice(top_other))
            sw = sl.copy()
            s2 = list(sw.get_chemical_symbols())
            s2[i_sub], s2[i_top] = s2[i_top], s2[i_sub]
            sw.set_chemical_symbols(s2)
            _, esw = relax(sw, calc, steps=15, fmax=0.08)
            deltas.append(esw - e0)
        out[el] = round(float(np.mean(deltas)), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("compositions", nargs="+", help="e.g. W-Cr-Fe Nb-Mn-V Fe-Co-Ni-Cu Ni")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="esen-sm-conserving-all-oc25")
    ap.add_argument("--n-orderings", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("reality_stress_test.json"))
    ap.add_argument("--resume", action="store_true", help="Skip compositions already completed in --out")
    ap.add_argument("--omp-threads", type=int, default=4, help="Cap PyTorch intra-op CPU threads")
    args = ap.parse_args()

    try:
        import torch
        if args.omp_threads > 0:
            torch.set_num_threads(args.omp_threads)
    except Exception:
        pass

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.resume and args.out.exists():
        results = json.loads(args.out.read_text())

    def save_atomic():
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(results, indent=2) + "\n")
        tmp.replace(args.out)

    predictor = pretrained_mlip.get_predict_unit(args.model, device=args.device)
    calc = FAIRChemCalculator(predictor, task_name="oc25")

    ref_gr = graphene(a=2.46, size=(4, 4, 1), vacuum=7.5); ref_gr.pbc = [True, True, False]
    _, egr = relax(ref_gr, calc, steps=0); ec_ref = egr / len(ref_gr)
    ref_h2 = molecule("H2", vacuum=7.5); ref_h2.pbc = True; _, eh2 = relax(ref_h2, calc, steps=0)
    ref_ch4 = molecule("CH4", vacuum=7.5); ref_ch4.pbc = True; _, ech4 = relax(ref_ch4, calc, steps=0)
    ref_h2o = molecule("H2O", vacuum=7.5); ref_h2o.pbc = True; _, eh2o = relax(ref_h2o, calc, steps=0)
    eo_ref = eh2o - eh2  # H2O(g) + * -> O* + H2(g)

    hdr = f"{'Alloy':18s} | {'Phase':6s} | {'dE_B-F':>6s} | {'Ea_mean±sd':>11s} | {'Ea_min':>6s} | {'dEC':>6s} | {'dEH':>6s} | {'C_sub':>6s} | {'dEO_min/avg':>11s} | {'Seg (eV)':24s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for comp in args.compositions:
        if args.resume and comp in results and "error" not in results[comp]:
            print(f"{comp:18s} | SKIPPED (cached)", flush=True)
            continue
        try:
            elems = [e.strip() for e in comp.split("-") if e.strip()]
            rng = np.random.default_rng(args.seed + sum((i + 1) * ord(c) for i, c in enumerate(comp)))

            # 1. BCC(110) vs FCC(111) energy comparison (2 random orderings each)
            e_bcc, e_fcc = [], []
            best_bcc, best_fcc = None, None
            for _ in range(2):
                sb, eb = relax(build_alloy_slab(elems, "bcc110", rng), calc, steps=20, fmax=0.08)
                sf, ef = relax(build_alloy_slab(elems, "fcc111", rng), calc, steps=20, fmax=0.08)
                e_bcc.append(eb / len(sb)); e_fcc.append(ef / len(sf))
                if best_bcc is None or eb < best_bcc[1]: best_bcc = (sb, eb)
                if best_fcc is None or ef < best_fcc[1]: best_fcc = (sf, ef)
            de_bf = float(np.mean(e_bcc) - np.mean(e_fcc))
            phase = "bcc110" if de_bf <= 0.0 else "fcc111"

            # 2. Random 3x3x4 disorder ensemble on preferred phase with explicit CH3* + H*
            eas, decs, dehs = [], [], []
            best_sl, best_anchor = None, 0
            for k in range(args.n_orderings):
                sl0 = build_alloy_slab(elems, phase, rng)
                sl, es = relax(sl0, calc, steps=20, fmax=0.08)
                anc = pick_top_site(sl, rng)
                _, ec_tot = relax(add_ads_hollow(sl, "C", 1.15, anc), calc, steps=20)
                _, eh_tot = relax(add_ads_hollow(sl, "H", 1.00, anc), calc, steps=20)
                _, ech3_tot = relax(add_ch3_top(sl, anc), calc, steps=20)
                dc = ec_tot - es - ec_ref
                dh = eh_tot - es - 0.5 * eh2
                drxn = (ech3_tot - es) + (eh_tot - es) - ech4
                ea = max(0.87 + 0.75 * drxn, max(drxn, 0.05))
                if best_sl is None or ea < min(eas, default=99.0):
                    best_sl, best_anchor = sl, anc
                    best_es, best_dc = es, dc
                eas.append(ea); decs.append(dc); dehs.append(dh)

            # 3. Surface segregation on preferred phase
            seg = surface_segregation(best_sl, elems, calc, rng, n_swaps=3)

            # 4. Subsurface C vs surface C & multi-site trace-H2O O* poisoning (up to 4 distinct sites)
            _, ec_sub_tot = relax(add_subsurface_c(best_sl, best_anchor), calc, steps=25, fmax=0.08)
            dc_sub_diff = (ec_sub_tot - best_es - ec_ref) - best_dc
            zmax_b = best_sl.positions[:, 2].max()
            top_b = []
            for tol in (0.6, 1.2, 2.0):
                top_b = [i for i, p in enumerate(best_sl.positions) if p[2] > zmax_b - tol]
                if len(top_b) >= 4:
                    break
            # Prefer one site per distinct surface element first so we capture the most oxophilic site.
            o_sites = [best_anchor]
            seen_o_els = {best_sl.symbols[best_anchor]}
            for i in top_b:
                if len(o_sites) >= 4:
                    break
                if best_sl.symbols[i] not in seen_o_els and i not in o_sites:
                    o_sites.append(i)
                    seen_o_els.add(best_sl.symbols[i])
            for i in top_b:
                if len(o_sites) >= 4:
                    break
                if i not in o_sites:
                    o_sites.append(i)
            deos = []
            for oi in o_sites:
                _, eo_tot = relax(add_ads_hollow(best_sl, "O", 1.15, oi), calc, steps=18)
                deos.append(eo_tot - best_es - eo_ref)
            deo_min = float(np.min(deos))
            deo_avg = float(np.mean(deos))

            rec = {
                "composition": comp,
                "preferred_phase": phase,
                "de_bcc_minus_fcc_ev_atom": round(de_bf, 4),
                "ea_mean_ev": round(float(np.mean(eas)), 3),
                "ea_std_ev": round(float(np.std(eas)), 3),
                "ea_min_ev": round(float(np.min(eas)), 3),
                "de_c_mean_ev": round(float(np.mean(decs)), 3),
                "de_h_mean_ev": round(float(np.mean(dehs)), 3),
                "de_c_sub_minus_surf_ev": round(float(dc_sub_diff), 3),
                "de_o_vs_h2o_ev": round(deo_min, 3),
                "de_o_mean_ev": round(deo_avg, 3),
                "de_o_sites_ev": [round(float(x), 3) for x in deos],
                "segregation_ev": seg,
            }
            results[comp] = rec
            seg_s = " ".join(f"{k}:{v:+.2f}" for k, v in seg.items() if v is not None)
            print(
                f"{comp:18s} | {phase:6s} | {de_bf:+6.3f} | {rec['ea_mean_ev']:5.2f}±{rec['ea_std_ev']:4.2f}  | "
                f"{rec['ea_min_ev']:6.2f} | {rec['de_c_mean_ev']:+6.2f} | {rec['de_h_mean_ev']:+6.2f} | "
                f"{rec['de_c_sub_minus_surf_ev']:+6.2f} | {deo_min:+5.2f}/{deo_avg:+5.2f} | {seg_s}",
                flush=True,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            results[comp] = {"composition": comp, "error": err_msg}
            print(f"{comp:18s} | ERROR: {err_msg}", flush=True)
        save_atomic()

    save_atomic()
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
