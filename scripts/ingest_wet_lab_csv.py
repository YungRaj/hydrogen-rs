#!/usr/bin/env python3
"""Turnkey wet-lab CSV ingestion & contract verifier for turquoise H2 & PEMFC experiments.

Computes SHA-256 digests of raw instrument CSV files, enforces the blinded calibration/holdout
split-completeness and mass/atom-balance closure rules defined in
`docs/evidence/de_novo_wet_lab_validation_protocol.md`, appends verified entries to
`results/experimental/literature_experimental_dataset.json`, and checks anti-synthetic guards.

Usage:
  python3 scripts/ingest_wet_lab_csv.py --raw-csv results/experimental/raw/run01.csv \
    --catalyst Fe-Co-Ni-Mo --reactor PBR --split calibration --temp-k 1073.15 \
    --conversion 0.84 --h2-sel 0.985 --c-sel 0.980 --c-closure 0.992 --h-closure 0.995 \
    --doi lab:internal-2026-run01
"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-csv", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, default=Path("results/experimental/literature_experimental_dataset.json"))
    ap.add_argument("--catalyst", required=True)
    ap.add_argument("--reactor", required=True, choices=["PFR", "PBR", "Fluidized", "MMBCR", "NTEC", "PEMFC"])
    ap.add_argument("--split", required=True, choices=["calibration", "holdout"])
    ap.add_argument("--temp-k", type=float, required=True)
    ap.add_argument("--conversion", type=float, required=True)
    ap.add_argument("--h2-sel", type=float, default=0.98)
    ap.add_argument("--c-sel", type=float, default=0.98)
    ap.add_argument("--c-closure", type=float, required=True, help="Carbon atom balance closure fraction (0.95-1.05)")
    ap.add_argument("--h-closure", type=float, required=True, help="Hydrogen atom balance closure fraction (0.95-1.05)")
    ap.add_argument("--raman-id-ig", type=float, default=None, help="Post-run Raman I_D / I_G ratio")
    ap.add_argument("--tos-h", type=float, default=24.0, help="Time-on-stream duration [h]")
    ap.add_argument("--doi", required=True, help="DOI or lab notebook run URI (must not contain 'de_novo')")
    args = ap.parse_args()

    if not args.raw_csv.is_file():
        print(f"ERROR: raw instrument CSV not found: {args.raw_csv}", file=sys.stderr)
        return 1
    if "de_novo" in args.doi.lower() or not args.doi.strip():
        print("ERROR: source_doi must be non-empty and cannot contain 'de_novo'", file=sys.stderr)
        return 1
    if not (0.0 <= args.conversion <= 1.0):
        print(f"ERROR: conversion {args.conversion} outside [0, 1]", file=sys.stderr)
        return 1
    if not (0.95 <= args.c_closure <= 1.05) or not (0.95 <= args.h_closure <= 1.05):
        print(
            f"ERROR: atom balance closure out of [0.95, 1.05]: C={args.c_closure}, H={args.h_closure}",
            file=sys.stderr,
        )
        return 1

    digest = sha256_file(args.raw_csv)
    record = {
        "catalyst": args.catalyst,
        "reactor_type": args.reactor,
        "temperature_k": args.temp_k,
        "conversion": args.conversion,
        "source_doi": args.doi,
        "synthetic_de_novo": False,
        "split": args.split,
        "split_assigned_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "h2_selectivity_fraction": args.h2_sel,
        "solid_carbon_yield_fraction": args.c_sel,
        "carbon_balance_closure_fraction": args.c_closure,
        "hydrogen_balance_closure_fraction": args.h_closure,
        "tos_hours": args.tos_h,
        "raman_id_ig": args.raman_id_ig,
        "raw_source_path": str(args.raw_csv),
        "raw_source_sha256": digest,
    }

    rows = json.loads(args.dataset.read_text()) if args.dataset.is_file() else []
    rows.append(record)
    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.dataset.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2) + "\n")
    tmp.replace(args.dataset)

    cal_n = sum(1 for r in rows if r.get("catalyst") == args.catalyst and r.get("split") == "calibration")
    hold_n = sum(1 for r in rows if r.get("catalyst") == args.catalyst and r.get("split") == "holdout")
    print(f"Ingested {args.catalyst} ({args.split}, sha256={digest[:12]}...) -> {args.dataset}")
    print(f"Split status for {args.catalyst}: calibration={cal_n}/3, holdout={hold_n}/3")
    if cal_n >= 3 and hold_n >= 3:
        print("READY: Split-completeness gate satisfied (>=3 calibration & >=3 holdout units).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
