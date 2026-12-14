#!/usr/bin/env python3
"""
Fresh full 64-instance 06-portfolio a050 Spectral-Shift OA-MILP campaign runner
using the hardened HEAD solvers (portfolio_a050_common.py, certify_a050_8.py, sweep_a050_all48.py).

Produces conservatively floored (`bound_is_floored = True`) JSON archives with
strict VALID_MIP_DUAL_STATUSES verification and exact raw-QUBO structural checks:
  - a050_easy16_certs.json   (16 l=0 / l=1e-6 instances via certify_one)
  - a050_8_strict_certs.json (8 l=1e-5 instances via certify_one)
  - a050_open40_with_k.json  (40 l>=5e-5 instances: l=5e-5 via certify_one, l>=1e-4 via sweep solve_one)
  - a050_all48_exact_oa.json (all 48 open-baseline instances: 8 l=1e-5 + 40 l>=5e-5)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time

import highspy

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_qoblib_witnesses as bqw
import certify_a050_8 as cert8
import sweep_a050_all48 as sw48


def _highs_version() -> str:
    return f"{highspy.HIGHS_VERSION_MAJOR}.{highspy.HIGHS_VERSION_MINOR}.{highspy.HIGHS_VERSION_PATCH}"


def _run_cert_task(args):
    rel, bqp_obj, gur_lb, tlim, qoblib_dir, threads = args
    r = cert8.certify_one(rel, bqp_obj, gur_lb, tlim=tlim, qoblib_root=qoblib_dir, threads=threads)
    r["beats_gur_lb"] = bool(r.get("cert_lb") is not None and gur_lb is not None and r["cert_lb"] > gur_lb + 1e-3)
    r["closed"] = bool(r.get("strictly_proved"))
    r["bqp_obj"] = bqp_obj
    r["threads"] = threads
    r["time_limit_s"] = tlim
    return r


def _run_open_task(args):
    rel, bqp_obj, bqp_st, gur_lb, tlim, threads, qoblib_dir = args
    r = sw48.solve_one((rel, bqp_obj, bqp_st, gur_lb, None, tlim, threads, qoblib_dir))
    r["strictly_proved"] = bool(r.get("closed"))
    r["threads"] = threads
    r["time_limit_s"] = tlim
    return r


def _atomic_dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description="Run fresh HEAD-verified a050 (64 instances) OA-MILP campaign.")
    ap.add_argument("--qoblib-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tl-easy16", type=float, default=90.0)
    ap.add_argument("--tl-l1e5", type=float, default=180.0)
    ap.add_argument("--tl-l5e5", type=float, default=180.0)
    ap.add_argument("--tl-open32", type=float, default=90.0)
    args = ap.parse_args()

    qoblib_dir = str(Path(args.qoblib_dir).resolve())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bqp, gur = bqw.load_qoblib_portfolio_baselines(qoblib_dir)
    qs_dir = os.path.join(qoblib_dir, "06-portfolio/models/unconstrained_quadratic_optimization/qs_files")
    all_a050 = sorted(glob.glob(os.path.join(qs_dir, "a050_*/*.qs.xz")))
    if len(all_a050) != 64:
        raise ValueError(f"Expected 64 a050 .qs.xz files, found {len(all_a050)}")

    easy16_tasks = []
    l1e5_tasks = []
    l5e5_tasks = []
    open32_tasks = []

    for fpath in all_a050:
        rel = os.path.relpath(fpath, qs_dir)
        inst = bqw.normalize_portfolio_name(os.path.basename(fpath))
        b = bqp[inst]
        g = gur[inst]
        lam = float(rel.split("_l")[1].replace(".qs.xz", ""))
        if b["bqp_status"] == "OPTIMAL":
            easy16_tasks.append((rel, b["bqp_obj"], g["gur_lb"], args.tl_easy16, qoblib_dir, args.threads))
        elif abs(lam - 1e-5) < 1e-12:
            l1e5_tasks.append((rel, b["bqp_obj"], g["gur_lb"], args.tl_l1e5, qoblib_dir, args.threads))
        elif abs(lam - 5e-5) < 1e-12:
            l5e5_tasks.append((rel, b["bqp_obj"], g["gur_lb"], args.tl_l5e5, qoblib_dir, args.threads))
        else:
            open32_tasks.append((rel, b["bqp_obj"], b["bqp_status"], g["gur_lb"], args.tl_open32, args.threads, qoblib_dir))

    print(
        f"Launching fresh a050 64-instance campaign on {socket.gethostname()} "
        f"(Python {platform.python_version()}, HiGHS {_highs_version()}, "
        f"{args.workers} workers x {args.threads} threads): "
        f"easy16={len(easy16_tasks)}, l1e5={len(l1e5_tasks)}, l5e5={len(l5e5_tasks)}, open32={len(open32_tasks)}",
        flush=True,
    )
    t_start = time.perf_counter()

    # 1. easy16 + l1e5 + l5e5 (all via strict certify_one with mip_abs_gap=0.15)
    easy16_res = []
    l1e5_res = []
    l5e5_res = []
    open32_res = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        print("=== Phase 1: easy16 (16 instances, strict certify_one) ===", flush=True)
        for fut in as_completed([ex.submit(_run_cert_task, t) for t in easy16_tasks]):
            r = fut.result()
            easy16_res.append(r)
            print(cert8.format_cert_summary_line(r), flush=True)
        easy16_res.sort(key=lambda x: x["name"])
        _atomic_dump(out_dir / "a050_easy16_certs.json", easy16_res)

        print("=== Phase 2: l=1e-5 (8 instances, strict certify_one) ===", flush=True)
        for fut in as_completed([ex.submit(_run_cert_task, t) for t in l1e5_tasks]):
            r = fut.result()
            l1e5_res.append(r)
            print(cert8.format_cert_summary_line(r), flush=True)
        l1e5_res.sort(key=lambda x: x["name"])
        _atomic_dump(out_dir / "a050_8_strict_certs.json", l1e5_res)

        print("=== Phase 3: l=5e-5 (8 instances, strict certify_one) ===", flush=True)
        for fut in as_completed([ex.submit(_run_cert_task, t) for t in l5e5_tasks]):
            r = fut.result()
            l5e5_res.append(r)
            print(cert8.format_cert_summary_line(r), flush=True)
        l5e5_res.sort(key=lambda x: x["name"])
        _atomic_dump(out_dir / "a050_l5e5_certs.json", l5e5_res)

        print("=== Phase 4: l>=1e-4 (32 instances, hardened sweep_a050_all48.solve_one) ===", flush=True)
        for fut in as_completed([ex.submit(_run_open_task, t) for t in open32_tasks]):
            r = fut.result()
            open32_res.append(r)
            print(
                f"  OPEN {r['name']:40s} | LB={r['cert_lb']} vs Gur1h={r['gur_lb']} | "
                f"UB={r['raw_ub']} (QOB={r['bqp_obj']}) | beat={r['beats_gur_lb']} | closed={r['closed']} | {r['sec']:.1f}s",
                flush=True,
            )
            _atomic_dump(out_dir / "a050_open32_partial.json", sorted(open32_res, key=lambda x: x["name"]))

    open40_res = sorted(l5e5_res + open32_res, key=lambda x: x["name"])
    all48_res = sorted(l1e5_res + open40_res, key=lambda x: x["name"])
    _atomic_dump(out_dir / "a050_open40_with_k.json", open40_res)
    _atomic_dump(out_dir / "a050_all48_exact_oa.json", all48_res)

    meta = {
        "host": socket.gethostname(),
        "python_version": platform.python_version(),
        "highs_version": _highs_version(),
        "workers": args.workers,
        "threads": args.threads,
        "time_limits": {
            "easy16": args.tl_easy16,
            "l1e5": args.tl_l1e5,
            "l5e5": args.tl_l5e5,
            "open32": args.tl_open32,
        },
        "wall_s": round(time.perf_counter() - t_start, 2),
        "easy16_proved": sum(1 for r in easy16_res if r["strictly_proved"]),
        "l1e5_proved": sum(1 for r in l1e5_res if r["strictly_proved"]),
        "l5e5_proved": sum(1 for r in l5e5_res if r["strictly_proved"]),
        "open32_proved": sum(1 for r in open32_res if r["strictly_proved"]),
        "all48_beat_gur_lb": sum(1 for r in all48_res if r["beats_gur_lb"]),
    }
    _atomic_dump(out_dir / "a050_campaign_meta.json", meta)
    print("\n=== CAMPAIGN META ===", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
