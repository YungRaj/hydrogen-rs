#!/usr/bin/env python3
"""Parse 50 Ry QE pw.x ORR CHE outputs (clean, __OH, __O, __OOH) into U_L and eta_ORR.

Uses converged 50 Ry PAW gas references (H2 = -31.7431 eV, H2O = -599.1663 eV) and standard
Nørskov et al. (2004) ΔZPE - TΔS corrections (OH*: +0.35, O*: +0.05, OOH*: +0.40 eV).

Usage:
  python3 scripts/parse_orr_dft.py ~/hydrogen-work/dft_orr_che_50ry \
    --mlip-json docs/evidence/benchmarks/orr_che_results.json \
    --out docs/evidence/benchmarks/dft_orr_che_50ry_summary.json
"""
import argparse
import json
import re
from pathlib import Path

RY_TO_EV = 13.605693122994
REF_H2_EV = -31.7431
REF_H2O_EV = -599.1663
CORR_OH = 0.35
CORR_O = 0.05
CORR_OOH = 0.40


def parse_pw_out(path: Path) -> dict:
    if not path.is_file():
        return {"exists": False}
    txt = path.read_text(errors="replace")
    converged = "convergence has been achieved" in txt
    job_done = "JOB DONE." in txt
    energies = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", txt)
    if not energies:
        energies = re.findall(r"total energy\s+=\s+([-\d.]+)\s+Ry", txt)
    e_ev = float(energies[-1]) * RY_TO_EV if energies else None
    mags = re.findall(r"total magnetization\s+=\s+([-\d.]+)\s+Bohr", txt)
    acc = re.findall(r"estimated scf accuracy\s+<\s+([\d.E+-]+)\s+Ry", txt)
    return {
        "exists": True,
        "converged": converged,
        "job_done": job_done,
        "energy_ev": round(e_ev, 5) if e_ev is not None else None,
        "total_mag_bohr": round(float(mags[-1]), 3) if mags else 0.0,
        "scf_acc_ry": float(acc[-1]) if acc else None,
    }


def resolve_pw_out(dft_dir: Path, job: str) -> Path:
    sub = dft_dir / job / "pw.out"
    if sub.is_file():
        return sub
    return dft_dir / f"{job}.out"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dft_dir", type=Path)
    ap.add_argument("--mlip-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    mlip_map = {}
    if args.mlip_json and args.mlip_json.is_file():
        for row in json.loads(args.mlip_json.read_text()):
            mlip_map[row["name"]] = row

    # Discover base catalyst names from <job>/pw.out or <job>.out
    job_names = set()
    for p in sorted(args.dft_dir.glob("*/pw.out")):
        job_names.add(p.parent.name)
    for p in sorted(args.dft_dir.glob("*.out")):
        job_names.add(p.stem)
    bases = set()
    for stem in job_names:
        for suf in ("__OH", "__OOH", "__O"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break
        if stem.startswith("ref_"):
            continue
        bases.add(stem)

    e_oh_ref = REF_H2O_EV - 0.5 * REF_H2_EV
    e_o_ref = REF_H2O_EV - REF_H2_EV
    e_ooh_ref = 2.0 * REF_H2O_EV - 1.5 * REF_H2_EV

    results = []
    for base in sorted(bases):
        clean = parse_pw_out(resolve_pw_out(args.dft_dir, base))
        oh = parse_pw_out(resolve_pw_out(args.dft_dir, f"{base}__OH"))
        o = parse_pw_out(resolve_pw_out(args.dft_dir, f"{base}__O"))
        ooh = parse_pw_out(resolve_pw_out(args.dft_dir, f"{base}__OOH"))
        status = "".join("C" if x.get("converged") else ("R" if x.get("exists") else ".") for x in (clean, oh, o, ooh))
        row = {
            "name": base,
            "scf_status": status,
            "all_converged": status == "CCCC",
            "clean": clean,
            "oh": oh,
            "o": o,
            "ooh": ooh,
        }
        if all(x.get("energy_ev") is not None for x in (clean, oh, o, ooh)):
            e0 = clean["energy_ev"]
            dg_oh = (oh["energy_ev"] - e0 - e_oh_ref) + CORR_OH
            dg_o = (o["energy_ev"] - e0 - e_o_ref) + CORR_O
            dg_ooh = (ooh["energy_ev"] - e0 - e_ooh_ref) + CORR_OOH
            steps = {
                "O2->OOH*": 4.92 - dg_ooh,
                "OOH*->O*": dg_ooh - dg_o,
                "O*->OH*": dg_o - dg_oh,
                "OH*->H2O": dg_oh,
            }
            pds = min(steps, key=steps.get)
            u_l = steps[pds]
            eta = 1.23 - u_l
            # Standard aqueous H-bonding solvation (Rossmeisl/Kulkarni: -0.30 eV on OH* & OOH*)
            dg_oh_s = dg_oh - 0.30
            dg_o_s = dg_o
            dg_ooh_s = dg_ooh - 0.30
            steps_s = {
                "O2->OOH*": 4.92 - dg_ooh_s,
                "OOH*->O*": dg_ooh_s - dg_o_s,
                "O*->OH*": dg_o_s - dg_oh_s,
                "OH*->H2O": dg_oh_s,
            }
            pds_s = min(steps_s, key=steps_s.get)
            u_l_s = steps_s[pds_s]
            row["dft_50ry"] = {
                "dg_oh_ev": round(dg_oh, 4),
                "dg_o_ev": round(dg_o, 4),
                "dg_ooh_ev": round(dg_ooh, 4),
                "u_l_v": round(u_l, 4),
                "eta_orr_v": round(eta, 4),
                "pds": pds,
                "u_l_solv_v": round(u_l_s, 4),
                "eta_orr_solv_v": round(1.23 - u_l_s, 4),
                "pds_solv": pds_s,
            }
        if base in mlip_map:
            row["mlip"] = {
                "esen_u_l_v": mlip_map[base]["esen_conserving"]["u_l_v"],
                "esen_eta_v": mlip_map[base]["esen_conserving"]["eta_orr_v"],
                "uma_u_l_v": mlip_map[base]["uma_s_1p2"]["u_l_v"],
                "uma_eta_v": mlip_map[base]["uma_s_1p2"]["eta_orr_v"],
            }
        results.append(row)

    results.sort(key=lambda r: r.get("dft_50ry", {}).get("eta_orr_v", 99.0))
    print(f"{'Catalyst':<18} {'SCF':<5} {'dG_OH':>7} {'dG_O':>7} {'dG_OOH':>7} {'U_L(vac)':>8} {'U_L(solv)':>9} {'eta(solv)':>9} {'PDS(solv)':<10}")
    print("-" * 88)
    for r in results:
        d = r.get("dft_50ry")
        if d:
            print(
                f"{r['name']:<18} {r['scf_status']:<5} {d['dg_oh_ev']:>7.3f} {d['dg_o_ev']:>7.3f} "
                f"{d['dg_ooh_ev']:>7.3f} {d['u_l_v']:>8.3f} {d['u_l_solv_v']:>9.3f} {d['eta_orr_solv_v']:>9.3f} {d['pds_solv']:<10}"
            )
        else:
            print(f"{r['name']:<18} {r['scf_status']:<5} (incomplete)")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
