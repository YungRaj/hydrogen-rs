#!/usr/bin/env python3
"""Parse 50 Ry QE pw.x single-point IS/TS/FS calculations for CI-NEB transition states.

Compares spin-polarized (nspin=2, pw.out) and non-spin-polarized (nspin=1, pw_warm.out)
DFT transition-state barriers E_a = E(TS) - E(IS) against MLIP CI-NEB and BEP predictions
stored in <neb-dir>/neb_results.json.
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
    done = "JOB DONE." in txt
    es = re.findall(r"!\s+total energy\s*=\s*([0-9.eE+-]+)\s*Ry", txt)
    if not es:
        es = re.findall(r"total energy\s*=\s*([0-9.eE+-]+)\s*Ry", txt)
    mags = re.findall(r"total magnetization\s*=\s*([0-9.eE+-]+)\s*Bohr", txt)
    absm = re.findall(r"absolute magnetization\s*=\s*([0-9.eE+-]+)\s*Bohr", txt)
    if not es:
        return None
    return {
        "conv": conv,
        "done": done,
        "e_ev": float(es[-1]) * RY2EV,
        "mag": float(mags[-1]) if mags else None,
        "absmag": float(absm[-1]) if absm else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("neb_dir", type=Path, help="Directory containing neb_results.json and *__IS/TS/FS")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    neb_meta = json.loads((args.neb_dir / "neb_results.json").read_text())
    rows = []
    print(
        f"{'System':22s} | {'Flg2':4s} | {'Flg1':4s} | {'|mag|':5s} | "
        f"{'Ea_BEP':6s} | {'Ea_MLIP':7s} | {'Ea_DFT1':7s} | {'Ea_DFT2':7s} | {'dRxn_D2':7s} | {'D2-MLIP':7s}"
    )
    print("-" * 108)

    for sys_name, m in neb_meta.items():
        if "error" in m:
            continue
        r2 = {t: parse_pw(args.neb_dir / f"{sys_name}__{t}" / "pw.out") for t in ("IS", "TS", "FS")}
        r1 = {t: parse_pw(args.neb_dir / f"{sys_name}__{t}" / "pw_warm.out") for t in ("IS", "TS", "FS")}
        if not any(r2.values()) and not any(r1.values()):
            continue

        flg2 = "".join("C" if (r2[t] and r2[t]["conv"]) else ("R" if r2[t] else "-") for t in ("IS", "TS", "FS"))
        flg1 = "".join("C" if (r1[t] and r1[t]["conv"]) else ("R" if r1[t] else "-") for t in ("IS", "TS", "FS"))
        is_mag = any(r2[t] and r2[t]["mag"] is not None for t in ("IS", "TS", "FS"))

        if is_mag:
            ea_dft2 = (r2["TS"]["e_ev"] - r2["IS"]["e_ev"]) if (r2["TS"] and r2["IS"]) else None
            drxn_dft2 = (r2["FS"]["e_ev"] - r2["IS"]["e_ev"]) if (r2["FS"] and r2["IS"]) else None
            ea_dft1 = (r1["TS"]["e_ev"] - r1["IS"]["e_ev"]) if (r1["TS"] and r1["IS"]) else None
            mag = abs(r2["IS"]["mag"]) if (r2["IS"] and r2["IS"]["mag"] is not None) else 0.0
        else:
            # Non-magnetic system (e.g. Ru): pw.out is nspin=1
            ea_dft1 = (r2["TS"]["e_ev"] - r2["IS"]["e_ev"]) if (r2["TS"] and r2["IS"]) else None
            ea_dft2 = ea_dft1
            drxn_dft2 = (r2["FS"]["e_ev"] - r2["IS"]["e_ev"]) if (r2["FS"] and r2["IS"]) else None
            mag = 0.0

        ea_mlip = m.get("ea_neb_ev")
        ea_bep = m.get("ea_bep_iso_ev")
        diff = (ea_dft2 - ea_mlip) if (ea_dft2 is not None and ea_mlip is not None) else None
        all_conv = all(r2[t] is not None and r2[t]["conv"] for t in ("IS", "TS", "FS"))

        f = lambda v, w=7, s=False: "-".rjust(w) if v is None else (f"{v:+{w}.3f}" if s else f"{v:{w}.3f}")
        print(
            f"{sys_name:22s} | {flg2:4s} | {flg1:4s} | {mag:5.2f} | "
            f"{f(ea_bep,6)} | {f(ea_mlip,7)} | {f(ea_dft1,7)} | {f(ea_dft2,7)} | {f(drxn_dft2,7,True)} | {f(diff,7,True)}"
        )
        rows.append({
            "system": sys_name,
            "flags_ns2": flg2,
            "flags_ns1": flg1,
            "all_conv": all_conv,
            "is_mag": is_mag,
            "abs_mag_is": round(mag, 3),
            "mlip_neb_conv": bool(m.get("converged")),
            "ea_bep_mlip_ev": ea_bep,
            "ea_neb_mlip_ev": ea_mlip,
            "ea_ts_dft_ns1_ev": round(ea_dft1, 4) if ea_dft1 is not None else None,
            "ea_ts_dft_ns2_ev": round(ea_dft2, 4) if ea_dft2 is not None else None,
            "drxn_coads_dft_ns2_ev": round(drxn_dft2, 4) if drxn_dft2 is not None else None,
            "dft_minus_mlip_ev": round(diff, 4) if diff is not None else None,
            "d_ch_ts_ang": m.get("d_ch_ts_ang"),
        })

    conv_rows = [r for r in rows if r["all_conv"] and r["ea_ts_dft_ns2_ev"] is not None]
    stats = {}
    if conv_rows:
        diffs = np.array([r["dft_minus_mlip_ev"] for r in conv_rows], dtype=float)
        stats = {
            "n_converged": len(conv_rows),
            "mean_dft_minus_mlip_ev": round(float(np.mean(diffs)), 4),
            "mae_ev": round(float(np.mean(np.abs(diffs))), 4),
            "rmse_ev": round(float(np.sqrt(np.mean(diffs ** 2))), 4),
        }
        print(
            f"\nConverged 50 Ry DFT TS barriers (n={stats['n_converged']}): "
            f"mean(DFT-MLIP)={stats['mean_dft_minus_mlip_ev']:+.3f} eV, "
            f"MAE={stats['mae_ev']:.3f} eV, RMSE={stats['rmse_ev']:.3f} eV"
        )

    if args.out:
        args.out.write_text(json.dumps({"rows": rows, "stats": stats}, indent=2) + "\n")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
