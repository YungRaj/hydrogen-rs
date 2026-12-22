#!/usr/bin/env python3
"""Fault-tolerant, resume-safe multi-seed mega-sweep orchestrator with real-time QA.

Runs sequential `hydrogen` campaign chunks (alternating 100% blind exploration and
50/50 explore/exploit), checks physics/pipeline invariants after every chunk, runs
optional 3-MLIP triangulation, and maintains deduplicated master leaderboards under
`<out-dir>/master_leaderboard.json` and `<out-dir>/master_triangulation.json`.
"""
import argparse, collections, datetime, json, math, os, subprocess, sys, time
from pathlib import Path


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str, log_path: Path):
    line = f"[{now_iso()}] {msg}"
    print(line, flush=True)
    with log_path.open("a") as f:
        f.write(line + "\n")


def canon_key(row: dict) -> tuple[str, str]:
    cls = row.get("material_class", "")
    comp = row.get("composition", "")
    parts = sorted(p for p in comp.split("-") if p)
    return (cls, "-".join(parts) if parts else comp)


def is_finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def audit_chunk(seed_dir: Path) -> tuple[list[str], dict]:
    """Run automated QA/bug checks on a completed chunk. Returns (warnings, stats)."""
    warnings = []
    lb = json.loads((seed_dir / "evidence" / "cross_class_leaderboard.json").read_text())
    ps = json.loads((seed_dir / "pipeline_state.json").read_text())
    res = json.loads((seed_dir / "evidence" / "experimental_residuals.json").read_text())
    p0 = res.get("phase0_controls") or {}
    if not p0.get("passed"):
        warnings.append(f"PHASE0_FAIL: {p0}")
    p1 = ps.get("phase1", {})
    p2 = ps.get("phase2", {})
    conv = p2.get("best_conversion")
    if not is_finite(conv) or conv < 0.50:
        warnings.append(f"LOW_CANTERA_CONV: best_conversion={conv}")

    n_nan = 0
    n_missing_o = 0
    sig_map: dict[tuple, list[tuple[str, str]]] = collections.defaultdict(list)
    fid_counts = collections.Counter()
    ox_counts = collections.Counter()
    cls_counts = collections.Counter()
    for r in lb:
        cls_counts[r.get("material_class", "?")] += 1
        fid_counts[r.get("structure_fidelity", "?")] += 1
        ox_counts[r.get("oxidation_tier") or "none"] += 1
        if r.get("de_o_ev") is None:
            n_missing_o += 1
        for k in ("e_act_ev", "e_act_eff_ev", "de_c_ev", "de_h_ev"):
            if r.get(k) is not None and not is_finite(r[k]):
                n_nan += 1
        if all(is_finite(r.get(k)) for k in ("de_c_ev", "de_h_ev", "e_act_ev")):
            sig = (
                r.get("material_class"),
                round(r["de_c_ev"], 6),
                round(r["de_h_ev"], 6),
                round(r["e_act_ev"], 6),
            )
            sig_map[sig].append((r.get("composition", ""), str(r.get("global_index", ""))))

    if n_nan:
        warnings.append(f"NON_FINITE_VALUES: {n_nan}")
    if n_missing_o:
        warnings.append(f"MISSING_DE_O: {n_missing_o}/{len(lb)}")

    dup_collisions = []
    for sig, items in sig_map.items():
        uniq_comps = sorted({c for c, _ in items})
        if len(uniq_comps) > 1:
            dup_collisions.append({"class": sig[0], "comps": uniq_comps, "ea": sig[3]})
    if dup_collisions:
        sample = dup_collisions[:5]
        warnings.append(f"IDENTICAL_SCORE_COLLISIONS: {len(dup_collisions)} groups, e.g. {sample}")

    stats = {
        "rows": len(lb),
        "phase1_s": round(float(p1.get("elapsed_s", 0.0)), 2),
        "evaluated": int(p1.get("total_evaluated", 0)),
        "best_e_act": p1.get("best_E_act"),
        "phase2_conv": conv,
        "phase0_rho": p0.get("spearman_rho"),
        "fidelity": dict(fid_counts),
        "oxidation_tiers": dict(ox_counts),
        "classes": dict(cls_counts),
        "collision_count": len(dup_collisions),
        "collisions_sample": dup_collisions[:10],
    }
    return warnings, stats


def merge_master(out_dir: Path, seed: int, seed_dir: Path, stats: dict, warnings: list[str]):
    master_path = out_dir / "master_leaderboard.json"
    master_tri_path = out_dir / "master_triangulation.json"
    summary_path = out_dir / "master_summary.json"

    master: dict[str, dict] = {}
    if master_path.is_file():
        for r in json.loads(master_path.read_text()):
            k = f"{canon_key(r)[0]}::{canon_key(r)[1]}"
            master[k] = r

    new_unique = 0
    improved = 0
    for r in json.loads((seed_dir / "evidence" / "cross_class_leaderboard.json").read_text()):
        r = dict(r)
        r["source_seed"] = seed
        k = f"{canon_key(r)[0]}::{canon_key(r)[1]}"
        eff = r.get("e_act_eff_ev", r.get("e_act_ev", 99.0))
        if k not in master:
            master[k] = r
            new_unique += 1
        else:
            prev_eff = master[k].get("e_act_eff_ev", master[k].get("e_act_ev", 99.0))
            if is_finite(eff) and (not is_finite(prev_eff) or eff < prev_eff):
                if is_finite(prev_eff) and (prev_eff - eff) >= 0.02:
                    improved += 1
                master[k] = r

    ranked = sorted(
        master.values(),
        key=lambda r: (
            r.get("e_act_eff_ev") if is_finite(r.get("e_act_eff_ev")) else 99.0,
            r.get("e_act_ev") if is_finite(r.get("e_act_ev")) else 99.0,
        ),
    )
    for i, r in enumerate(ranked, 1):
        r["master_rank"] = i
    tmp = master_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ranked, indent=2) + "\n")
    tmp.replace(master_path)

    # Merge 3-MLIP triangulation if present
    tri_src = seed_dir / "evidence" / "triangulation_frontier.json"
    tri_master: dict[str, dict] = json.loads(master_tri_path.read_text()) if master_tri_path.is_file() else {}
    tri_new = 0
    if tri_src.is_file():
        for cid, rec in json.loads(tri_src.read_text()).items():
            parts = sorted(p for p in rec.get("composition", cid).split("-") if p)
            tk = f"{rec.get('material_class', '')}::{'-'.join(parts)}"
            rec = dict(rec)
            rec["cid"] = cid
            rec["source_seed"] = seed
            if tk not in tri_master:
                tri_master[tk] = rec
                tri_new += 1
        ttmp = master_tri_path.with_suffix(".tmp")
        ttmp.write_text(json.dumps(tri_master, indent=2) + "\n")
        ttmp.replace(master_tri_path)

    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {"chunks": []}
    summary["chunks"] = [c for c in summary["chunks"] if c.get("seed") != seed]
    summary["chunks"].append(
        {
            "seed": seed,
            "finished_utc": now_iso(),
            "new_unique": new_unique,
            "improved": improved,
            "tri_new": tri_new,
            "warnings": warnings,
            **stats,
        }
    )
    summary["total_chunks_done"] = len(summary["chunks"])
    summary["total_evaluated"] = sum(c["evaluated"] for c in summary["chunks"])
    summary["total_mlip_rows"] = sum(c["rows"] for c in summary["chunks"])
    summary["total_unique_candidates"] = len(ranked)
    summary["total_triangulated_unique"] = len(tri_master)
    summary["top10_tolerant_all_metal"] = [
        {
            "rank": r["master_rank"],
            "class": r["material_class"],
            "comp": r["composition"],
            "ea": r["e_act_ev"],
            "eeff": r.get("e_act_eff_ev"),
            "dec": r.get("de_c_ev"),
            "deh": r.get("de_h_ev"),
            "deo": r.get("de_o_ev"),
            "seed": r["source_seed"],
        }
        for r in ranked
        if r.get("structure_fidelity") == "all_metal" and r.get("oxidation_tier") == "tolerant"
    ][:10]
    summary["top10_tolerant_rocksalt"] = [
        {
            "rank": r["master_rank"],
            "class": r["material_class"],
            "comp": r["composition"],
            "ea": r["e_act_ev"],
            "eeff": r.get("e_act_eff_ev"),
            "deo": r.get("de_o_ev"),
            "seed": r["source_seed"],
        }
        for r in ranked
        if r.get("structure_fidelity") == "interstitial_rocksalt" and r.get("oxidation_tier") == "tolerant"
    ][:10]
    summary["top10_class_native"] = [
        {
            "rank": r["master_rank"],
            "class": r["material_class"],
            "comp": r["composition"],
            "ea": r["e_act_ev"],
            "eeff": r.get("e_act_eff_ev"),
            "deo": r.get("de_o_ev"),
            "seed": r["source_seed"],
        }
        for r in ranked
        if r.get("structure_fidelity") == "class_native"
    ][:10]
    stmp = summary_path.with_suffix(".tmp")
    stmp.write_text(json.dumps(summary, indent=2) + "\n")
    stmp.replace(summary_path)
    return new_unique, improved, len(ranked), len(tri_master)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./target/release/hydrogen")
    ap.add_argument("--triangulate-python", default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--start-seed", type=int, default=1001)
    ap.add_argument("--num-chunks", type=int, default=16)
    ap.add_argument("--samples-per-class", type=int, default=25_000_000)
    ap.add_argument("--top-k", type=int, default=1000)
    ap.add_argument("--export-slabs", type=int, default=48)
    ap.add_argument("--triangulate-top", type=int, default=48)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "progress.log"
    log(
        f"MEGA_SWEEP START: chunks={args.num_chunks} seeds={args.start_seed}..{args.start_seed+args.num_chunks-1} "
        f"samples/class={args.samples_per_class:,} top_k={args.top_k} export_slabs={args.export_slabs}",
        log_path,
    )

    for i in range(args.num_chunks):
        seed = args.start_seed + i
        explore_frac = "1.0" if (seed % 2 == 1) else "0.5"
        seed_dir = args.out_dir / f"seed_{seed}"
        ok_marker = seed_dir / "CHUNK_OK"
        if ok_marker.is_file():
            log(f"Seed {seed}: already has CHUNK_OK, skipping.", log_path)
            continue

        if seed_dir.exists():
            subprocess.run(["rm", "-rf", str(seed_dir)], check=True)
        seed_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["HYDROGEN_SEED"] = str(seed)
        env["HYDROGEN_EXPLORE_FRACTION"] = explore_frac
        env["HYDROGEN_DFT_MAX_STRUCTURES"] = "0"
        env["HYDROGEN_EXPORT_SLABS"] = str(args.export_slabs)
        # Export already-scored canonical keys so branch_search skips exhausted classes & duplicates.
        master_path = args.out_dir / "master_leaderboard.json"
        seen_keys_path = args.out_dir / "seen_keys.txt"
        if master_path.is_file():
            rows_m = json.loads(master_path.read_text())
            keys = sorted({f"{canon_key(r)[0]}::{canon_key(r)[1]}" for r in rows_m})
            seen_keys_path.write_text("\n".join(keys) + "\n")
            env["HYDROGEN_SEEN_KEYS_FILE"] = str(seen_keys_path)

        t0 = time.time()
        log(f"Seed {seed} ({i+1}/{args.num_chunks}): launching explore={explore_frac} ...", log_path)
        stdout_path = seed_dir / "stdout.json"
        stderr_path = seed_dir / "stderr.log"
        with stdout_path.open("w") as fout, stderr_path.open("w") as ferr:
            rc = subprocess.run(
                [
                    "nice", "-n", "10", args.binary,
                    "--campaign", "full_14class",
                    "--results-dir", str(seed_dir),
                    "--samples-per-class", str(args.samples_per_class),
                    "--top-k", str(args.top_k),
                ],
                env=env,
                stdout=fout,
                stderr=ferr,
            ).returncode
        dt = time.time() - t0
        if rc != 0:
            err_tail = stderr_path.read_text(errors="replace")[-1000:]
            log(f"Seed {seed}: FAILED rc={rc} after {dt:.1f}s\n{err_tail}", log_path)
            (seed_dir / "CHUNK_FAIL").write_text(f"rc={rc}\n{err_tail}\n")
            continue

        warnings, stats = audit_chunk(seed_dir)
        log(
            f"Seed {seed}: hydrogen OK in {dt:.1f}s | rows={stats['rows']} p0_rho={stats['phase0_rho']} "
            f"conv={stats['phase2_conv']} collisions={stats['collision_count']} fid={stats['fidelity']} "
            f"ox={stats['oxidation_tiers']}",
            log_path,
        )
        for w in warnings:
            log(f"Seed {seed} WARNING: {w}", log_path)

        if args.triangulate_python and args.triangulate_top > 0 and (seed_dir / "screening" / "slabs").is_dir():
            tt0 = time.time()
            tri_log = seed_dir / "triangulate.log"
            with tri_log.open("w") as tf:
                trc = subprocess.run(
                    [
                        "nice", "-n", "10", args.triangulate_python,
                        "scripts/triangulate_frontier.py",
                        str(seed_dir),
                        "--device", "cuda",
                        "--max-candidates", str(args.triangulate_top),
                    ],
                    env=env,
                    stdout=tf,
                    stderr=subprocess.STDOUT,
                ).returncode
            log(f"Seed {seed}: triangulation rc={trc} in {time.time()-tt0:.1f}s", log_path)

        new_u, imp, tot_u, tot_tri = merge_master(args.out_dir, seed, seed_dir, stats, warnings)
        ok_marker.write_text(now_iso() + "\n")
        log(
            f"Seed {seed}: merged (+{new_u} new unique, {imp} improved) | "
            f"master_unique={tot_u:,} master_tri={tot_tri:,}",
            log_path,
        )

    (args.out_dir / "MEGA_DONE").write_text(now_iso() + "\n")
    log("MEGA_SWEEP COMPLETE.", log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
