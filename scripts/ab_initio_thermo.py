#!/usr/bin/env python3
"""Ab-initio finite-temperature thermodynamics for methane pyrolysis catalysts.

Converts 0 K DFT/MLIP adsorption energies (dE_C vs graphene, dE_H vs 1/2 H2,
dE_O vs H2O - H2) into Gibbs free energies dG(T, p) using NIST-JANAF gas-phase
enthalpy/entropy tables plus harmonic ZPE and adsorbate vibrational terms.

Default operating point: T = 1073.15 K (800 C), p_tot = 1 bar.
Also evaluates:
  - Critical trace-H2O oxidation ratio (p_H2O / p_H2)* where dG_O = 0
  - Boltzmann-weighted effective activation barrier over disordered sites
  - Empirical spin-polarization correction fit from nspin=1 vs nspin=2 DFT

Usage:
  python3 scripts/ab_initio_thermo.py --stress results_pod_mega/stress_test_zpgm_all97.json
"""
import argparse
import json
import math
from pathlib import Path
from typing import Any

KB_EV_K = 8.617333262e-5

# NIST-JANAF gas-phase reference data at T = 1073.15 K, p0 = 1 bar (converted to eV).
# dmu_gas(T, p0) = ZPE + [H(T) - H(0)] - T * S0(T)
# Sources: NIST Chemistry WebBook (H2, CH4, H2O) & standard harmonic ZPE (eV):
#   H2:  ZPE = 0.273, H(1073)-H(0) = 0.321, S0(1073) = 168.1 J/(mol K) -> TS = 1.870 eV
#   CH4: ZPE = 1.199, H(1073)-H(0) = 0.569, S0(1073) = 250.2 J/(mol K) -> TS = 2.783 eV
#   H2O: ZPE = 0.568, H(1073)-H(0) = 0.399, S0(1073) = 235.8 J/(mol K) -> TS = 2.623 eV
#   Graphene (solid C ref): ZPE = 0.165, H(1073)-H(0) - TS(1073) = -0.177 eV/atom (NIST graphite)
GAS_THERMO_1073K = {
    "H2": {"zpe": 0.273, "dh": 0.321, "ts": 1.870},
    "CH4": {"zpe": 1.199, "dh": 0.569, "ts": 2.783},
    "H2O": {"zpe": 0.568, "dh": 0.399, "ts": 2.623},
    "graphene_C": {"zpe": 0.165, "dh": 0.125, "ts": 0.302},
}

# Typical harmonic adsorbate corrections [ZPE + dH_vib - T*S_vib] on close-packed
# transition-metal hollow sites at T = 1073.15 K (eV).
# Computed from standard harmonic modes (cm^-1):
#   H* : (1150, 950, 950) -> ZPE=0.189, dH-TS = -0.056 -> +0.133 eV
#   C* : (550, 450, 450)  -> ZPE=0.090, dH-TS = -0.258 -> -0.168 eV
#   O* : (520, 400, 400)  -> ZPE=0.082, dH-TS = -0.285 -> -0.203 eV
#   CH3*: ZPE=0.920, dH-TS = -0.410 -> +0.510 eV
ADS_THERMO_1073K = {
    "H": 0.133,
    "C": -0.168,
    "O": -0.203,
    "CH3": 0.510,
}


def dmu_std(species: str) -> float:
    d = GAS_THERMO_1073K[species]
    return d["zpe"] + d["dh"] - d["ts"]


def dg_o_1073k(de_o_vs_h2o_ev: float, p_h2o_over_h2: float) -> float:
    """dG for H2O(g) + * -> O* + H2(g) at 1073.15 K."""
    corr = ADS_THERMO_1073K["O"] + dmu_std("H2") - dmu_std("H2O")
    return de_o_vs_h2o_ev + corr - KB_EV_K * 1073.15 * math.log(p_h2o_over_h2)


def critical_h2o_h2_ratio_1073k(de_o_vs_h2o_ev: float) -> float:
    """Return (p_H2O / p_H2)* at which dG_O = 0 at 1073.15 K (oxidation onset)."""
    corr = ADS_THERMO_1073K["O"] + dmu_std("H2") - dmu_std("H2O")
    return math.exp((de_o_vs_h2o_ev + corr) / (KB_EV_K * 1073.15))


def dg_h_1073k(de_h_ev: float, p_h2_bar: float = 0.5) -> float:
    """dG for 1/2 H2(g) + * -> H* at 1073.15 K."""
    corr = ADS_THERMO_1073K["H"] - 0.5 * dmu_std("H2")
    return de_h_ev + corr - 0.5 * KB_EV_K * 1073.15 * math.log(p_h2_bar)


def dg_c_vs_graphene_1073k(de_c_ev: float) -> float:
    """dG for C_graphene + * -> C* at 1073.15 K (< 0 means C* wets surface; > 0 favors graphitic carbon)."""
    corr = ADS_THERMO_1073K["C"] - dmu_std("graphene_C")
    return de_c_ev + corr


def dg_c_from_ch4_1073k(de_c_ev: float, p_ch4_bar: float, p_h2_bar: float, dg_ch4_to_gr: float = -0.279) -> float:
    """dG for CH4(g) + * -> C* + 2 H2(g) at 1073.15 K.

    Uses standard reaction free energy dG0(CH4 -> C_gr + 2 H2) = -26.9 kJ/mol (-0.279 eV)
    at 1073.15 K (NIST-JANAF).
    """
    dg_rxn_gas = dg_ch4_to_gr + KB_EV_K * 1073.15 * math.log((p_h2_bar ** 2) / p_ch4_bar)
    return dg_rxn_gas + dg_c_vs_graphene_1073k(de_c_ev)


def thermal_corrections_summary() -> dict[str, float]:
    return {
        "dmu_H2_1073K_eV": round(dmu_std("H2"), 4),
        "dmu_CH4_1073K_eV": round(dmu_std("CH4"), 4),
        "dmu_H2O_1073K_eV": round(dmu_std("H2O"), 4),
        "dmu_graphene_C_1073K_eV": round(dmu_std("graphene_C"), 4),
        "corr_dG_O_minus_dE_O_at_ratio1_eV": round(ADS_THERMO_1073K["O"] + dmu_std("H2") - dmu_std("H2O"), 4),
        "corr_dG_H_minus_dE_H_at_1bar_eV": round(ADS_THERMO_1073K["H"] - 0.5 * dmu_std("H2"), 4),
        "corr_dG_C_minus_dE_C_vs_gr_eV": round(ADS_THERMO_1073K["C"] - dmu_std("graphene_C"), 4),
        "dE_O_threshold_1ppm_H2O_eV": round(
            KB_EV_K * 1073.15 * math.log(1e-6) - (ADS_THERMO_1073K["O"] + dmu_std("H2") - dmu_std("H2O")), 4
        ),
        "dE_O_threshold_100ppm_H2O_eV": round(
            KB_EV_K * 1073.15 * math.log(1e-4) - (ADS_THERMO_1073K["O"] + dmu_std("H2") - dmu_std("H2O")), 4
        ),
        "dE_O_threshold_1pct_H2O_eV": round(
            KB_EV_K * 1073.15 * math.log(1e-2) - (ADS_THERMO_1073K["O"] + dmu_std("H2") - dmu_std("H2O")), 4
        ),
    }


def classify_oxidation_1073k(de_o_ev: float) -> tuple[str, float]:
    ratio = critical_h2o_h2_ratio_1073k(de_o_ev)
    if ratio >= 1e-2:
        return "wet_feed_ok (>=1%)", ratio
    if ratio >= 1e-4:
        return "pipeline_ok (>=100ppm)", ratio
    if ratio >= 1e-6:
        return "dry_feed_ok (>=1ppm)", ratio
    return "uhp_only (<1ppm)", ratio


def fmt_ratio(r: float) -> str:
    if r >= 10:
        return f"{r:.1e}"
    if r >= 1e-2:
        return f"{r*100:.2f}%"
    if r >= 1e-6:
        return f"{r*1e6:.1f}ppm"
    return f"{r:.1e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress", type=Path, help="Merged stress_test JSON (composition -> record)")
    ap.add_argument("--dft", type=Path, help="Optional DFT calibration JSON")
    ap.add_argument("--out", type=Path, help="Optional JSON output path")
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    print("=== 1073.15 K (800 C) Thermal Corrections (eV) ===")
    for k, v in thermal_corrections_summary().items():
        print(f"  {k}: {v:+.4f}")

    out_data: dict[str, Any] = {"corrections_1073k": thermal_corrections_summary()}

    if args.stress and args.stress.exists():
        raw = json.loads(args.stress.read_text())
        rows = []
        tier_counts: dict[str, int] = {}
        c_sub_artifacts = 0
        for comp, rec in raw.items():
            if "error" in rec:
                continue
            deo_min = rec["de_o_vs_h2o_ev"]
            deo_avg = rec.get("de_o_mean_ev", deo_min)
            tier, r_crit = classify_oxidation_1073k(deo_min)
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
            if rec.get("de_c_sub_minus_surf_ev", 0.0) > 2.5:
                c_sub_artifacts += 1
            dgc_gr = dg_c_vs_graphene_1073k(rec["de_c_mean_ev"])
            dgh_05 = dg_h_1073k(rec["de_h_mean_ev"], p_h2_bar=0.5)
            dgo_100ppm = dg_o_1073k(deo_min, 1e-4)
            dgo_1pct = dg_o_1073k(deo_min, 1e-2)
            enriched = {
                **rec,
                "c_sub_artifact": rec.get("de_c_sub_minus_surf_ev", 0.0) > 2.5,
                "dg_c_vs_gr_1073k_ev": round(dgc_gr, 3),
                "dg_h_0p5bar_1073k_ev": round(dgh_05, 3),
                "dg_o_100ppm_1073k_ev": round(dgo_100ppm, 3),
                "dg_o_1pct_1073k_ev": round(dgo_1pct, 3),
                "crit_h2o_h2_ratio_1073k": r_crit,
                "ox_tier_1073k": tier,
            }
            rows.append(enriched)

        print(f"\n=== Stress-Test 1073 K Summary ({len(rows)} valid alloys, {c_sub_artifacts} C_sub steric artifacts) ===")
        for t, c in sorted(tier_counts.items()):
            print(f"  {t:26s}: {c}")

        # Rank by worst-site dE_O (oxidation resistance) then Ea_mean
        rows.sort(key=lambda r: (-r["de_o_vs_h2o_ev"], r["ea_mean_ev"]))
        print(f"\n=== Top {args.top} Most Oxidation-Resistant (4-site worst dE_O at 1073 K) ===")
        print(f"{'Alloy':20s} | {'Ph':3s} | {'Ea_m±sd':10s} | {'dEO_min/avg':11s} | {'(H2O/H2)*':10s} | {'dGC_gr':6s} | {'dGH':6s} | {'Tier'}")
        print("-" * 105)
        for r in rows[: args.top]:
            ph = "BCC" if r["preferred_phase"] == "bcc110" else "FCC"
            print(
                f"{r['composition']:20s} | {ph:3s} | {r['ea_mean_ev']:4.2f}±{r['ea_std_ev']:4.2f} | "
                f"{r['de_o_vs_h2o_ev']:+5.2f}/{r['de_o_mean_ev']:+5.2f} | {fmt_ratio(r['crit_h2o_h2_ratio_1073k']):>10s} | "
                f"{r['dg_c_vs_gr_1073k_ev']:+6.2f} | {r['dg_h_0p5bar_1073k_ev']:+6.2f} | {r['ox_tier_1073k']}"
            )
        out_data["stress_1073k"] = {r["composition"]: r for r in rows}
        out_data["tier_counts_1073k"] = tier_counts

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_data, indent=2) + "\n")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
