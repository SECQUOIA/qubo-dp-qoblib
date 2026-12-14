#!/usr/bin/env python3
"""
Parallel benchmark runner for ALL 224 previously-unshipped QOBLIB 06-portfolio instances:
  - 96 a003/a004/a005 instances via Exact Twin-Count Layered DP
  - 64 a200 (b050) + 64 a400 (b100) instances via 6x-Sparser Net-Position Spectral-Shift OA-MILP
Verifies every generated canonical .sol file in exact Python integer arithmetic (and optionally
with QOBLIB's official Rust check_portfolio when available).
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import highspy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portfolio_csv_solver import PortfolioInstance, solve_exact_dp_small, solve_oa_milp

LAMBDAS = [
    ("0", "0"),
    ("0.000001", "1e-6"),
    ("0.00001", "1e-5"),
    ("0.00005", "5e-5"),
    ("0.0001", "1e-4"),
    ("0.0005", "5e-4"),
    ("0.001", "1e-3"),
    ("0.01", "1e-2"),
]


def _highs_version() -> str:
    return f"{highspy.HIGHS_VERSION_MAJOR}.{highspy.HIGHS_VERSION_MINOR}.{highspy.HIGHS_VERSION_PATCH}"


def solve_one_base_dp(args):
    qoblib_root, out_sol_root, base, budget, run_checker = args
    qr = Path(qoblib_root)
    inst_root = qr / "06-portfolio" / "instances"
    checker = qr / "06-portfolio" / "check" / "target" / "release" / "check_portfolio"
    po_name = f"po_{base}"
    inst = PortfolioInstance(inst_root / po_name)
    out = []
    for lam_s, lam_h in LAMBDAS:
        res = solve_exact_dp_small(inst, budget, lam_s)
        po_inst = f"{po_name}_b{budget:03d}_l{lam_h}"
        sol_path = Path(out_sol_root) / po_name / f"{po_inst}_solution.sol"
        inst.write_canonical_sol(sol_path, budget, lam_h, res["best_obj"], res["k_long"], res["k_short"])
        check_rc = None
        if run_checker and checker.is_file():
            cp = subprocess.run([str(checker), str(inst_root / po_name), str(sol_path)], capture_output=True, text=True)
            assert cp.returncode == 0, f"check_portfolio FAILED on {po_inst}: {cp.stdout}\n{cp.stderr}"
            check_rc = cp.returncode
        rec = {k: v for k, v in res.items() if k not in ("k_long", "k_short")}
        rec["po_inst"] = po_inst
        rec["lam_hdr"] = lam_h
        rec["method"] = "exact_twin_dp"
        rec["bound_is_floored"] = True
        rec["check_rc"] = check_rc
        out.append(rec)
    return out


def solve_one_oa(args):
    qoblib_root, out_sol_root, base, budget, lam_s, lam_h, tl, threads, mip_abs_gap, run_checker = args
    qr = Path(qoblib_root)
    inst_root = qr / "06-portfolio" / "instances"
    checker = qr / "06-portfolio" / "check" / "target" / "release" / "check_portfolio"
    po_name = f"po_{base}"
    po_inst = f"{po_name}_b{budget:03d}_l{lam_h}"
    inst = PortfolioInstance(inst_root / po_name)
    res = solve_oa_milp(
        inst,
        budget,
        lam_s,
        threads=threads,
        kelley_iters=150,
        kelley_tol=0.20,
        max_oa_rounds=30,
        total_time_limit=tl,
        mip_round_time_limit=min(30.0, max(10.0, tl * 0.35)),
        mip_abs_gap=mip_abs_gap,
        run_polish=True,
    )
    sol_path = Path(out_sol_root) / po_name / f"{po_inst}_solution.sol"
    inst.write_canonical_sol(sol_path, budget, lam_h, res["best_obj"], res["k_long"], res["k_short"])
    check_rc = None
    if run_checker and checker.is_file():
        cp = subprocess.run([str(checker), str(inst_root / po_name), str(sol_path)], capture_output=True, text=True)
        assert cp.returncode == 0, f"check_portfolio FAILED on {po_inst}: {cp.stdout}\n{cp.stderr}"
        check_rc = cp.returncode
    rec = {k: v for k, v in res.items() if k not in ("k_long", "k_short")}
    rec["po_inst"] = po_inst
    rec["lam_hdr"] = lam_h
    rec["method"] = "exact_linear_milp" if lam_s == "0" else "spectral_shift_oa_milp"
    rec["time_limit_s"] = tl
    rec["threads"] = threads
    rec["check_rc"] = check_rc
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qoblib-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-sol-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=4)
    ap.add_argument("--stage", choices=["small", "high", "all"], default="all")
    ap.add_argument("--tl-l0", type=float, default=60.0)
    ap.add_argument("--tl-l1e6-a200", type=float, default=180.0)
    ap.add_argument("--tl-l1e6-a400", type=float, default=300.0)
    ap.add_argument("--tl-l1e5-a200", type=float, default=240.0)
    ap.add_argument("--tl-l1e5-a400", type=float, default=120.0)
    ap.add_argument("--tl-high", type=float, default=35.0)
    ap.add_argument("--mip-abs-gap", type=float, default=0.15)
    ap.add_argument("--skip-checker", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    qr = Path(args.qoblib_root)
    manifest = json.load(open(qr / "06-portfolio" / "instances" / "manifest.json", encoding="utf-8"))
    budget_by_a = {int(k): int(v) for k, v in manifest["budget_by_assets"].items()}

    small_bases = [b for b in manifest["bases"] if b.startswith(("a003_", "a004_", "a005_"))]
    large_bases = [b for b in manifest["bases"] if b.startswith(("a200_", "a400_"))]

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    results_by_inst: dict[str, dict] = {}
    if args.resume and out_json.is_file():
        prev = json.load(open(out_json, encoding="utf-8"))
        for r in prev.get("records", []):
            results_by_inst[r["po_inst"]] = r
        print(f"Resumed {len(results_by_inst)} completed records from {out_json}", flush=True)

    run_checker = not args.skip_checker
    t_start = time.perf_counter()

    def save_checkpoint():
        recs = sorted(results_by_inst.values(), key=lambda r: r["po_inst"])
        payload = {
            "host": socket.gethostname(),
            "python_version": platform.python_version(),
            "highs_version": _highs_version(),
            "workers": args.workers,
            "threads_per_worker": args.threads_per_worker,
            "mip_abs_gap": args.mip_abs_gap,
            "time_limits": {
                "l0": args.tl_l0,
                "l1e6_a200": args.tl_l1e6_a200,
                "l1e6_a400": args.tl_l1e6_a400,
                "l1e5_a200": args.tl_l1e5_a200,
                "l1e5_a400": args.tl_l1e5_a400,
                "high": args.tl_high,
            },
            "total_completed": len(recs),
            "wall_s": round(time.perf_counter() - t_start, 2),
            "records": recs,
        }
        tmp = out_json.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp.replace(out_json)

    if args.stage in ("small", "all"):
        print(f"=== Stage 1: Exact Twin-Count DP on {len(small_bases) * 8} a003/a004/a005 instances ===", flush=True)
        for b in small_bases:
            A = int(b.split("_")[0][1:])
            B = budget_by_a[A]
            if all(f"po_{b}_b{B:03d}_l{lh}" in results_by_inst for _, lh in LAMBDAS):
                continue
            for rec in solve_one_base_dp((str(qr), args.out_sol_dir, b, B, run_checker)):
                results_by_inst[rec["po_inst"]] = rec
        save_checkpoint()
        n_small = sum(1 for r in results_by_inst.values() if r["method"] == "exact_twin_dp")
        print(f"  Completed {n_small}/96 exact DP proofs in {time.perf_counter() - t_start:.2f}s", flush=True)

    oa_tasks = []
    for b in large_bases:
        A = int(b.split("_")[0][1:])
        B = budget_by_a[A]
        for lam_s, lam_h in LAMBDAS:
            if args.stage == "small" and lam_h not in ("0", "1e-6", "1e-5"):
                continue
            if args.stage == "high" and lam_h in ("0", "1e-6", "1e-5"):
                continue
            po_inst = f"po_{b}_b{B:03d}_l{lam_h}"
            if po_inst in results_by_inst:
                continue
            if lam_h == "0":
                tl = args.tl_l0
            elif lam_h == "1e-6":
                tl = args.tl_l1e6_a200 if A == 200 else args.tl_l1e6_a400
            elif lam_h == "1e-5":
                tl = args.tl_l1e5_a200 if A == 200 else args.tl_l1e5_a400
            else:
                tl = args.tl_high
            oa_tasks.append((str(qr), args.out_sol_dir, b, B, lam_s, lam_h, tl, args.threads_per_worker, args.mip_abs_gap, run_checker))

    lam_order = {"0": 0, "1e-6": 1, "1e-5": 2, "5e-5": 3, "1e-4": 4, "5e-4": 5, "1e-3": 6, "1e-2": 7}
    oa_tasks.sort(key=lambda x: (lam_order[x[5]], x[3], x[2]))

    print(
        f"=== Stage 2: OA-MILP on {len(oa_tasks)} a200/a400 instances "
        f"({args.workers} workers x {args.threads_per_worker} threads, HiGHS {_highs_version()}) ===",
        flush=True,
    )

    done_oa = 0
    proved_oa = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(solve_one_oa, task) for task in oa_tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            results_by_inst[rec["po_inst"]] = rec
            done_oa += 1
            if rec["proved_optimal"]:
                proved_oa += 1
            raw_lb = rec.get("raw_dual_lb")
            if rec["proved_optimal"]:
                lb_s = f"{raw_lb:13.4f}" if raw_lb is not None else f"{'N/A':>13s}"
                gap_s = "  0.00%"
            elif raw_lb is not None:
                lb_s = f"{raw_lb:13.4f}"
                gap_pct = 100.0 * abs(rec["best_obj"] - raw_lb) / max(1.0, abs(rec["best_obj"]))
                gap_s = f"{gap_pct:6.2f}%"
            else:
                lb_s = f"{'N/A':>13s}"
                gap_s = "    N/A"
            print(
                f"  [{done_oa:3d}/{len(oa_tasks)}] {rec['po_inst']:30s} best={rec['best_obj']:11d} "
                f"lb={lb_s} gap={gap_s} proved={str(rec['proved_optimal']):5s} "
                f"t={rec['runtime_s']:5.1f}s",
                flush=True,
            )
            save_checkpoint()

    all_oa = [r for r in results_by_inst.values() if r["method"] != "exact_twin_dp"]
    print(
        f"=== DONE: {len(results_by_inst)} total instances; "
        f"OA-MILP proved={sum(r['proved_optimal'] for r in all_oa)}/{len(all_oa)}; "
        f"total wall={time.perf_counter() - t_start:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
