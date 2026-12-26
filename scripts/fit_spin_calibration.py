#!/usr/bin/env python3
"""Parse all 50 Ry QE pw.x DFT directories and fit MLIP error decomposition.

Computes DFT adsorption energies (dE_C, dE_H, dE_O, dE_rxn(CH3+H), E_act,BEP)
for both nspin=2 (pw.out) and nspin=1 (pw_warm.out or *_ns1/pw.out) against the
four converged 50 Ry references (H2, graphene, CH4, H2O), compares against
eSEN-sm-conserving-all-oc25 values in meta.json, and decomposes the residual:
  (E_DFT_ns2 - E_MLIP) = (E_DFT_ns2 - E_DFT_ns1) [spin] + (E_DFT_ns1 - E_MLIP) [baseline]

Also fits ordinary least squares: residual = beta0 + beta1 * |mag_slab|.
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np

RY2EV = 13.605693122994


def parse_pw(p: Path) -> dict | None:
    if not p.exists():
        return None
    txt = p.read_text(errors="ignore")
    conv = "convergence has been achieved" in txt
    es = re.findall(r"!\s+total energy\s*=\s*([0-9.eE+-]+)\s*Ry", txt)
    if not es:
        es = re.findall(r"total energy\s*=\s*([0-9.eE+-]+)\s*Ry", txt)
    mags = re.findall(r"total magnetization\s*=\s*([0-9.eE+-]+)\s*Bohr", txt)
    absm = re.findall(r"absolute magnetization\s*=\s*([0-9.eE+-]+)\s*Bohr", txt)
    acc = re.findall(r"estimated scf accuracy\s*<\s*([0-9.eE+-]+)\s*Ry", txt)
    if not es:
        return None
    return {
        "conv": conv,
        "e_ev": float(es[-1]) * RY2EV,
        "mag": float(mags[-1]) if mags else None,
        "absmag": float(absm[-1]) if absm else None,
        "acc": float(acc[-1]) if acc else None,
    }


def load_refs(home: Path) -> dict[str, float]:
    h2 = parse_pw(home / "dft_50ry_221/ref_H2/pw.out")["e_ev"]
    gr = parse_pw(home / "dft_50ry_221/ref_graphene/pw.out")["e_ev"] / 32.0
    ch4 = parse_pw(home / "dft_bcc_reality_50ry/ref_CH4/pw.out")["e_ev"]
    h2o = parse_pw(home / "dft_calib_v3_50ry/ref_H2O/pw.out")["e_ev"]
    return {"H2": h2, "C": gr, "CH4": ch4, "H2O": h2o, "O": h2o - h2}


def compute_ads(base_dir: Path, prefix: str, refs: dict[str, float], fname: str = "pw.out", suffix_tag: str = "") -> dict | None:
    def load(ad: str):
        name = f"{prefix}{ad}{suffix_tag}"
        return parse_pw(base_dir / name / fname)

    sl = load("")
    if not sl:
        return None
    out = {
        "clean_conv": sl["conv"],
        "mag": sl["mag"],
        "absmag": sl["absmag"],
        "clean_acc": sl["acc"],
    }
    flags = ["C" if sl["conv"] else "R"]
    for ad in ("__C", "__H", "__CH3", "__O"):
        r = load(ad)
        if not r:
            flags.append("-")
            continue
        flags.append("C" if r["conv"] else "R")
        if ad == "__C":
            out["de_c"] = r["e_ev"] - sl["e_ev"] - refs["C"]
            out["dmag_c"] = (r["mag"] - sl["mag"]) if (r["mag"] is not None and sl["mag"] is not None) else None
        elif ad == "__H":
            out["de_h"] = r["e_ev"] - sl["e_ev"] - 0.5 * refs["H2"]
            out["e_h_ads"] = r["e_ev"] - sl["e_ev"]
        elif ad == "__CH3":
            out["e_ch3_ads"] = r["e_ev"] - sl["e_ev"]
        elif ad == "__O":
            out["de_o"] = r["e_ev"] - sl["e_ev"] - refs["O"]
    if "e_ch3_ads" in out and "e_h_ads" in out:
        drxn = out["e_ch3_ads"] + out["e_h_ads"] - refs["CH4"]
        out["drxn"] = drxn
        out["ea_bep"] = max(0.87 + 0.75 * drxn, max(drxn, 0.05))
    out["flags"] = "".join(flags)
    out["all_conv"] = all(f in ("C", "-") for f in flags)
    return out


def ols(xs, ys):
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    if len(x) < 3:
        return None
    A = np.vstack([np.ones_like(x), x]).T
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(ss_res / len(x)))
    return {"intercept": float(coef[0]), "slope": float(coef[1]), "r2": r2, "rmse": rmse, "n": len(x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "hydrogen-work")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    refs = load_refs(args.work_dir)
    print("Refs (eV):", {k: round(v, 4) for k, v in refs.items()})

    suites = [
        "dft_bcc_reality_50ry",
        "dft_calib_v3_50ry",
        "dft_calib_v4_50ry",
        "dft_frontier_50ry",
        "dft_cofenire_50ry",
        "dft_puremetals_50ry",
        "dft_survivors_50ry",
    ]
    ns1_clone_dir = args.work_dir / "dft_baselines_50ry"

    rows = []
    print(
        f"\n{'Suite':20s} | {'System':20s} | {'Flg':5s} | {'|mag|':5s} | {'absm':5s} | "
        f"{'Ea_c':5s} | {'Ea_1':5s} | {'Ea_2':5s} | {'dSpin':6s} | {'dBase':6s} | {'dTot':6s} | {'dEO_2':6s}"
    )
    print("-" * 124)

    for sname in suites:
        sdir = args.work_dir / sname
        if not sdir.exists() or not (sdir / "meta.json").exists():
            continue
        meta = json.loads((sdir / "meta.json").read_text())
        for sys_name, m in sorted(meta.items()):
            if not isinstance(m, dict):
                continue
            r2 = compute_ads(sdir, sys_name, refs, "pw.out")
            r1 = compute_ads(sdir, sys_name, refs, "pw_warm.out")
            if r1 is None and ns1_clone_dir.exists():
                r1 = compute_ads(ns1_clone_dir, sys_name, refs, "pw.out", "_ns1")
            if not r2 and not r1:
                continue
            ea_c = m.get("ea_cons") or m.get("e_act_cons_ev") or m.get("ea_esen_cons")
            is_mag = (r2 is not None and r2["mag"] is not None)
            if is_mag:
                ea_2 = r2.get("ea_bep")
                ea_1 = r1.get("ea_bep") if r1 else None
                mag = abs(r2["mag"])
                absm = r2["absmag"]
                deo_2 = r2.get("de_o")
                flg = r2["flags"]
                conv_ok = r2["all_conv"]
            else:
                ea_1 = r2.get("ea_bep") if r2 else (r1.get("ea_bep") if r1 else None)
                ea_2 = None
                mag = 0.0
                absm = 0.0
                deo_2 = r2.get("de_o") if r2 else None
                flg = r2["flags"] if r2 else r1["flags"]
                conv_ok = r2["all_conv"] if r2 else r1["all_conv"]

            dspin = (ea_2 - ea_1) if (ea_2 is not None and ea_1 is not None) else None
            dbase = (ea_1 - ea_c) if (ea_1 is not None and ea_c is not None) else None
            dtot = ((ea_2 if ea_2 is not None else ea_1) - ea_c) if ((ea_2 is not None or ea_1 is not None) and ea_c is not None) else None

            def f(v, w=5, s=False):
                if v is None:
                    return "-".rjust(w)
                return f"{v:+{w}.2f}" if s else f"{v:{w}.2f}"

            print(
                f"{sname:20s} | {sys_name[:20]:20s} | {flg:5s} | {f(mag,5)} | {f(absm,5)} | "
                f"{f(ea_c,5)} | {f(ea_1,5)} | {f(ea_2,5)} | {f(dspin,6,True)} | {f(dbase,6,True)} | {f(dtot,6,True)} | {f(deo_2,6,True)}"
            )
            rows.append({
                "suite": sname, "system": sys_name, "flags": flg, "all_conv": conv_ok,
                "r1_conv": bool(r1["all_conv"]) if r1 else False,
                "is_mag": is_mag, "abs_mag": mag, "absmag": absm,
                "ea_cons": ea_c, "ea_ns1": ea_1, "ea_ns2": ea_2,
                "dspin": dspin, "dbase": dbase, "dtot": dtot,
                "de_c_ns2": r2.get("de_c") if r2 else None,
                "de_h_ns2": r2.get("de_h") if r2 else None,
                "de_o_ns2": deo_2,
                "de_c_ns1": r1.get("de_c") if r1 else None,
                "de_h_ns1": r1.get("de_h") if r1 else None,
                "de_o_ns1": r1.get("de_o") if r1 else None,
            })

    # Fit on converged metallic systems (exclude MAXPhase/SAC/Rocksalt outliers for pure-metal trend)
    valid = [
        r for r in rows
        if r["dtot"] is not None and r["all_conv"] and abs(r["dtot"]) < 2.0
        and not any(k in r["system"] for k in ("MAXPhase", "SAC"))
    ]
    fit_tot = ols([r["abs_mag"] for r in valid], [r["dtot"] for r in valid])
    if fit_tot:
        print(
            f"\nOLS (converged metallic/alloy/rocksalt, n={fit_tot['n']}): "
            f"dE_act = {fit_tot['intercept']:+.3f} + {fit_tot['slope']:+.4f} * |mag|  "
            f"(R^2={fit_tot['r2']:.3f}, RMSE={fit_tot['rmse']:.3f} eV)"
        )

    spin_pairs = [r for r in rows if r["dspin"] is not None and r["all_conv"] and r.get("r1_conv", False) and abs(r["dspin"]) < 2.0]
    if spin_pairs:
        print(f"Direct nspin=2 - nspin=1 pairs (n={len(spin_pairs)}):")
        for r in spin_pairs:
            print(f"  {r['system']:20s}: |mag|={r['abs_mag']:5.2f}  dSpin={r['dspin']:+.3f} eV  dBase={r['dbase']:+.3f} eV")

    if args.out:
        args.out.write_text(json.dumps({"refs": refs, "rows": rows, "ols_dtot": fit_tot}, indent=2) + "\n")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
