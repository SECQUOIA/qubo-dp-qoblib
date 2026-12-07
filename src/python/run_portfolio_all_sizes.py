#!/usr/bin/env python3
"""
Parallel benchmark runner for ALL 224 previously-unshipped QOBLIB 06-portfolio instances:
  - 96 a003/a004/a005 instances via Exact Twin-Count Layered DP
  - 64 a200 (b050) + 64 a400 (b100) instances via 6x-Sparser Net-Position Spectral-Shift OA-MILP
Verifies every single generated canonical .sol file with QOBLIB's official Rust check_portfolio.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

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


def solve_one_base_dp(args):
    qoblib_root, out_sol_root, base, budget = args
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
        cp = subprocess.run([str(checker), str(inst_root / po_name), str(sol_path)], capture_output=True, text=True)
        assert cp.returncode == 0, f"check_portfolio FAILED on {po_inst}: {cp.stdout}\n{cp.stderr}"
        rec = {k: v for k, v in res.items() if k not in ("k_long", "k_short")}
        rec["po_inst"] = po_inst
        rec["lam_hdr"] = lam_h
        rec["method"] = "exact_twin_dp"
        rec["check_rc"] = cp.returncode
        out.append(rec)
    return out


def solve_one_oa(args):
    qoblib_root, out_sol_root, base, budget, lam_s, lam_h, tl, threads = args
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
        kelley_iters=120,
        kelley_tol=0.25,
        max_oa_rounds=20,
        total_time_limit=tl,
        mip_round_time_limit=min(20.0, tl * 0.4),
        mip_abs_gap=0.20,
        run_polish=True,
    )
    sol_path = Path(out_sol_root) / po_name / f"{po_inst}_solution.sol"
    inst.write_canonical_sol(sol_path, budget, lam_h, res["best_obj"], res["k_long"], res["k_short"])
    cp = subprocess.run([str(checker), str(inst_root / po_name), str(sol_path)], capture_output=True, text=True)
    assert cp.returncode == 0, f"check_portfolio FAILED on {po_inst}: {cp.stdout}\n{cp.stderr}"
    rec = {k: v for k, v in res.items() if k not in ("k_long", "k_short")}
    rec["po_inst"] = po_inst
    rec["lam_hdr"] = lam_h
    rec["method"] = "exact_linear_milp" if lam_s == "0" else "spectral_shift_oa_milp"
    rec["check_rc"] = cp.returncode
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qoblib-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-sol-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=4)
    ap.add_argument("--stage", choices=["small", "high", "all"], default="all")
    args = ap.parse_args()

    qr = Path(args.qoblib_root)
    manifest = json.load(open(qr / "06-portfolio" / "instances" / "manifest.json"))
    budget_by_a = {int(k): int(v) for k, v in manifest["budget_by_assets"].items()}

    small_bases = [b for b in manifest["bases"] if b.startswith(("a003_", "a004_", "a005_"))]
    large_bases = [b for b in manifest["bases"] if b.startswith(("a200_", "a400_"))]

    t_start = time.perf_counter()
    results = []

    if args.stage in ("small", "all"):
        print(f"=== Stage 1: Exact Twin-Count DP on {len(small_bases) * 8} a003/a004/a005 instances ===", flush=True)
        dp_tasks = []
        for b in small_bases:
            A = int(b.split("_")[0][1:])
            dp_tasks.append((str(qr), args.out_sol_dir, b, budget_by_a[A]))
        for task in dp_tasks:
            recs = solve_one_base_dp(task)
            results.extend(recs)
        print(f"  Completed {len(results)}/96 exact DP proofs & check_portfolio OK in {time.perf_counter() - t_start:.2f}s", flush=True)

    oa_tasks = []
    for b in large_bases:
        A = int(b.split("_")[0][1:])
        B = budget_by_a[A]
        for lam_s, lam_h in LAMBDAS:
            if args.stage == "small" and lam_h not in ("0", "1e-6", "1e-5"):
                continue
            if args.stage == "high" and lam_h in ("0", "1e-6", "1e-5"):
                continue
            if lam_h == "0":
                tl = 30.0
            elif lam_h == "1e-6":
                tl = 90.0
            elif lam_h == "1e-5":
                tl = 60.0 if A == 200 else 45.0
            else:
                tl = 18.0
            oa_tasks.append((str(qr), args.out_sol_dir, b, B, lam_s, lam_h, tl, args.threads_per_worker))

    # Sort so l0 -> l1e-6 -> l1e-5 -> high-lambda run first
    lam_order = {"0": 0, "1e-6": 1, "1e-5": 2, "5e-5": 3, "1e-4": 4, "5e-4": 5, "1e-3": 6, "1e-2": 7}
    oa_tasks.sort(key=lambda x: (lam_order[x[5]], x[3], x[2]))

    print(f"=== Stage 2: OA-MILP on {len(oa_tasks)} a200/a400 instances ({args.workers} workers x {args.threads_per_worker} threads) ===", flush=True)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    done_oa = 0
    proved_oa = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(solve_one_oa, task) for task in oa_tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            done_oa += 1
            if rec["proved_optimal"]:
                proved_oa += 1
            gap_pct = (
                0.0
                if rec["proved_optimal"]
                else (100.0 * abs(rec["best_obj"] - rec["raw_dual_lb"]) / max(1.0, abs(rec["best_obj"])))
            )
            print(
                f"  [{done_oa:3d}/{len(oa_tasks)}] {rec['po_inst']:30s} best={rec['best_obj']:11d} "
                f"lb={rec['raw_dual_lb']:13.2f} gap={gap_pct:6.2f}% proved={str(rec['proved_optimal']):5s} "
                f"t={rec['runtime_s']:5.1f}s check=OK",
                flush=True,
            )
            # Periodic checkpoint save
            if done_oa % 8 == 0 or done_oa == len(oa_tasks):
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "total_completed": len(results),
                            "wall_s": round(time.perf_counter() - t_start, 2),
                            "records": sorted(results, key=lambda r: r["po_inst"]),
                        },
                        f,
                        indent=2,
                    )

    print(
        f"=== DONE: {len(results)} instances verified by check_portfolio; "
        f"OA-MILP proved={proved_oa}/{len(oa_tasks)}; total wall={time.perf_counter() - t_start:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
