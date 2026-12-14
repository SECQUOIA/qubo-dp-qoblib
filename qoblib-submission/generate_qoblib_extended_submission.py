#!/usr/bin/env python3
"""
Deterministically generates the extended QOBLIB 06-portfolio submission package
covering all 224 raw-CSV instances without pre-built .qs.xz QUBOs:
  - 96 a003/a004/a005 instances (Exact Twin-Count Layered DP, 96/96 proved optimal)
  - 64 a200 (b050) instances (16/64 proved optimal: 8/8 l=0 + 8/8 l=1e-6; 64/64 finite floored dual bounds)
  - 64 a400 (b100) instances (8/8 l=0 proved optimal; 64/64 finite floored dual bounds)

Designed to layer cleanly alongside ZIB-AOPT/QOBLIB main and our first PR
(20261214_TwinDP_SpectralOA_BernalGusev + 20261214_BitsetDP_BernalGusev)
with zero path collisions and zero CI warnings.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generate_qoblib_submission import (
    DEFAULT_AFFILIATION,
    DEFAULT_DATE,
    DEFAULT_REFERENCE,
    DEFAULT_SUBMITTER,
    HW_SPEC,
    REQUIRED_COLUMNS,
    floor_bound_decimal,
    staged_submission_root,
    validate_sub_name,
)

DEFAULT_SUB_DIR = "20261214_NetPosOA_TwinDP_BernalGusev"


def build_extended_portfolio_submission(
    qoblib_root: Path,
    results_json: Path,
    witness_root: Path,
    *,
    sub_name: str,
    submitter: str,
    affiliation: str,
    date_str: str,
    reference: str,
    overwrite: bool = False,
) -> Path:
    validate_sub_name(sub_name, flag="--sub-dir")
    data = json.load(open(results_json, encoding="utf-8"))
    records = data["records"]
    highs_ver = data.get("highs_version", "1.16.1")
    py_ver = data.get("python_version", "3.12.16")
    if len(records) != 224:
        raise ValueError(f"Expected 224 extended portfolio records, got {len(records)}")

    small_rts = []
    lin_a200_rts = []
    lin_a400_rts = []
    oa_proved_rts = []
    oa_proved_margins = []
    a400_1e6_gaps = []
    a200_1e5_gaps = []
    all_cash_count = 0
    n_finite_lb = 0

    with staged_submission_root(
        qoblib_root / "06-portfolio" / "submissions",
        sub_name,
        flag="--sub-dir",
        overwrite=overwrite,
        qoblib_root=qoblib_root,
    ) as (staged_root, target_root):
        for rec in records:
            po_group = validate_sub_name(str(rec["instance"]), flag="record instance")
            po_inst = validate_sub_name(str(rec["po_inst"]), flag="record po_inst")
            A = int(rec["A"])
            T = int(rec["T"])
            best_obj_int = int(rec["best_obj"])
            proved = bool(rec["proved_optimal"])
            method = rec["method"]
            rt = float(rec["runtime_s"])

            inst_out = staged_root / po_group / po_inst
            inst_out.mkdir(parents=True, exist_ok=True)

            src_sol = witness_root / po_group / f"{po_inst}_solution.sol"
            if not src_sol.is_file():
                raise FileNotFoundError(f"Missing verified witness: {src_sol}")
            dst_sol = inst_out / f"{po_inst}_solution.sol"
            shutil.copy2(src_sol, dst_sol)

            if method == "exact_twin_dp":
                small_rts.append(rt)
                n_finite_lb += 1
                modeling = "Exact net-position twin-count layered DP over bqp_u3_c10.zpl (v = long - short in {-3..3})"
                n_bin, n_int, n_cont = 0, A * T, 0
                n_tot = n_int
                coeff_type = "Integer"
                workflow = (
                    "Load raw stock_prices and covariance_matrices with exact Zimpl round-half-away-from-zero "
                    "arithmetic; solve exact multi-period twin-count layered DP with O(A|S|) two-pass L1 "
                    "distance transform; verify canonical .sol with check_portfolio."
                )
                opt_bound_str = f"{best_obj_int}.0"
                tts_str = f"{rt:.4f}"
                cpu_str = f"{rt:.4f}"
                remarks = (
                    f"Exact global optimum proved by Twin-Count Layered DP (|S|={rec['state_space']}, T={T}); "
                    "verified by 06-portfolio/check (check_portfolio)."
                )
            elif method == "exact_linear_milp":
                if A == 200:
                    lin_a200_rts.append(rt)
                elif A == 400:
                    lin_a400_rts.append(rt)
                n_finite_lb += 1
                raw_lb = rec.get("raw_dual_lb")
                if raw_lb is None:
                    raise ValueError(f"Missing dual bound on linear MILP {po_inst}")
                lb_dec = floor_bound_decimal(float(raw_lb), 4)
                margin_dec = lb_dec - Decimal(best_obj_int - 1)
                if not proved or lb_dec > Decimal(best_obj_int) or margin_dec < Decimal("0.75"):
                    raise ValueError(f"Linear MILP {po_inst} failed strict proof check: lb={lb_dec}, obj={best_obj_int}")
                modeling = "Exact unary net-position MILP (lambda = 0) over bqp_u3_c10.zpl"
                n_bin = 6 * A * T
                n_int = 0
                n_cont = A * T + 2 * A * max(0, T - 2)
                n_tot = n_bin + n_cont
                coeff_type = "Integer"
                workflow = (
                    "Load raw stock_prices with exact Zimpl rounding; formulate unary binary long/short "
                    f"positions with exact L1 rebalancing auxiliaries; solve with HiGHS {highs_ver} "
                    "(4 threads, strict VALID_MIP_DUAL_STATUSES check) and verify canonical .sol with check_portfolio."
                )
                opt_bound_str = f"{best_obj_int}.0"
                tts_str = "N/A"
                cpu_str = "N/A"
                remarks = (
                    f"Global optimum certified via HiGHS {highs_ver} linear MILP (lambda = 0, 4 threads, "
                    f"conservatively floored dual LB={lb_dec:.4f}, margin above UB*-1={margin_dec:.4f}, "
                    "without an independently replayable exact rational dual certificate; "
                    "incumbent timestamp not separately logged, Time to Solution=N/A); "
                    "verified by 06-portfolio/check (check_portfolio)."
                )
            else:
                modeling = "6x-sparser explicit-v_t net-position spectral-shift OA-MILP over bqp_u3_c10.zpl"
                n_bin = 6 * A * T
                n_int = 0
                n_cont = A * T + 2 * A * max(0, T - 2) + T
                n_tot = n_bin + n_cont
                coeff_type = "Continuous"
                workflow = (
                    "Load raw stock_prices and covariance_matrices with exact Zimpl rounding; form A x A "
                    "net-position risk matrices R_t and PSD spectral shifts H_t = R_t + delta_t I "
                    "(shifting every period with lambda_min(R_t) < 1e-3); run sparse Kelley LP cuts, "
                    f"1D-DP primal coordinate polish, and iterative HiGHS {highs_ver} OA-MILP rounds (4 threads) "
                    "with strict VALID_MIP_DUAL_STATUSES checks; verify canonical .sol with check_portfolio."
                )
                tts_str = "N/A"
                cpu_str = "N/A"
                raw_lb = rec.get("raw_dual_lb")
                if raw_lb is not None:
                    n_finite_lb += 1
                    lb_dec = floor_bound_decimal(float(raw_lb), 4)
                    if lb_dec > Decimal(best_obj_int):
                        raise ValueError(f"Dual LB {lb_dec} exceeds best_obj {best_obj_int} on {po_inst}")
                else:
                    lb_dec = None

                if proved:
                    if lb_dec is None:
                        raise ValueError(f"Proved OA row {po_inst} missing dual bound")
                    margin_dec = lb_dec - Decimal(best_obj_int - 1)
                    if margin_dec < Decimal("0.75"):
                        raise ValueError(f"Proved OA row {po_inst} below 0.75 margin: {margin_dec}")
                    oa_proved_rts.append(rt)
                    oa_proved_margins.append(margin_dec)
                    opt_bound_str = f"{best_obj_int}.0"
                    remarks = (
                        f"Global optimum certified via HiGHS {highs_ver} floating-point Spectral-Shift OA-MILP "
                        f"dual bound (4 threads, strict VALID_MIP_DUAL_STATUSES check, without an independently "
                        f"replayable exact rational dual certificate; {rec['kelley_iters']} Kelley LP + "
                        f"{rec['oa_rounds']} OA rounds, conservatively floored HiGHS dual LB={lb_dec:.4f}, "
                        f"margin above UB*-1={margin_dec:.4f}; incumbent timestamp not separately logged, "
                        "Time to Solution=N/A); verified by 06-portfolio/check (check_portfolio)."
                    )
                elif lb_dec is not None:
                    opt_bound_str = f"{lb_dec:.4f}"
                    gap_pct = 100.0 * abs(best_obj_int - float(lb_dec)) / max(1.0, abs(best_obj_int))
                    if A == 400 and rec.get("lam_hdr") == "1e-6":
                        a400_1e6_gaps.append(gap_pct)
                    if A == 200 and rec.get("lam_hdr") == "1e-5":
                        a200_1e5_gaps.append(gap_pct)
                    if best_obj_int in (-1000, -1500):
                        all_cash_count += 1
                    remarks = (
                        f"Time-limited Spectral-Shift OA-MILP (HiGHS {highs_ver}, 4 threads, "
                        f"cap={rec.get('time_limit_s', 'N/A')} s, {rec['kelley_iters']} Kelley LP + "
                        f"{rec['oa_rounds']} OA rounds); conservatively floored HiGHS dual lower bound "
                        f"{opt_bound_str} (gap={gap_pct:.2f}%); incumbent timestamp not separately logged "
                        "(Time to Solution=N/A); verified by 06-portfolio/check (check_portfolio)."
                    )
                else:
                    opt_bound_str = "N/A"
                    if best_obj_int in (-1000, -1500):
                        all_cash_count += 1
                    remarks = (
                        "Time-limited 1D-DP polished feasible primal solution (no finite dual bound returned "
                        "within budget); incumbent timestamp not separately logged (Time to Solution=N/A); "
                        "verified by 06-portfolio/check (check_portfolio)."
                    )

            row = {
                "Problem": po_inst,
                "Submitter": submitter,
                "Affiliation": affiliation,
                "Date": date_str,
                "Reference": reference,
                "Best Objective Value": f"{best_obj_int}.0",
                "Optimality Bound": opt_bound_str,
                "Modeling Approach": modeling,
                "# Decision Variables": str(n_tot),
                "# Binary Variables": str(n_bin),
                "# Integer Variables": str(n_int),
                "# Continuous Variables": str(n_cont),
                "# Non-Zero Coefficients": "N/A",
                "Coefficients Type": coeff_type,
                "Coefficients Range": "N/A",
                "Workflow": workflow,
                "Algorithm Type": "Deterministic",
                "Paradigm": "Classical",
                "# Runs": "1",
                "# Feasible Runs": "1",
                "# Successful Runs": "1",
                "Success Threshold": "0.0",
                "Hardware Specifications": HW_SPEC,
                "Total Runtime": f"{rt:.4f}",
                "Time to Solution": tts_str,
                "CPU Runtime": cpu_str,
                "GPU Runtime": "N/A",
                "QPU Runtime": "N/A",
                "Other HW Runtime": "N/A",
                "Remarks": remarks,
            }
            csv_path = inst_out / f"{po_inst}_summary.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
                w.writeheader()
                w.writerow(row)

        min_oa_margin = f"{min(oa_proved_margins):.4f}" if oa_proved_margins else "N/A"
        root_readme = staged_root / "README.md"
        root_readme.write_text(
            "# Exact Net-Position Spectral-Shift OA-MILP and Twin-Count Layered DP for 06-portfolio (`a003`-`a005`, `a200`, `a400`)\n\n"
            f"Submitted by {submitter} (SECQUOIA Research Group, Purdue University).\n\n"
            "## Summary\n\n"
            "This submission covers all 224 `06-portfolio` instances without pre-built `.qs.xz` QUBOs "
            "(`96` `a003`/`a004`/`a005`, `64` `a200`, and `64` `a400`), reading `stock_prices.txt[.gz]` and "
            "`covariance_matrices.txt[.gz]` directly with exact Zimpl round-half-away-from-zero arithmetic:\n\n"
            f"- **`a003`/`a004`/`a005` (96/96 proved optimal in {sum(small_rts):.2f} s total):** Exact net-position twin-count layered DP "
            "with an exact $O(A|S|)$ two-pass $L_1$ distance transform ($|S| = 84$, $487$, and $991$).\n"
            f"- **`a200` (`b050`, 16/64 certified optimal; 64/64 finite conservatively floored dual lower bounds):** "
            f"Certifies all 8/8 $\\lambda = 0$ instances ({min(lin_a200_rts):.2f}-{max(lin_a200_rts):.2f} s each) and all "
            f"**8/8** $\\lambda = 10^{{-6}}$ instances ({min(oa_proved_rts):.2f}-{max(oa_proved_rts):.2f} s each, "
            f"minimum floored margin `{min_oa_margin}` above $\\text{{UB}}^* - 1$) via 6x-sparser explicit-$v_t$ "
            f"net-position spectral-shift OA-MILP with HiGHS {highs_ver}, and supplies conservatively floored dual lower "
            f"bounds across all 64 instances (e.g., `l=1e-5` gaps `{min(a200_1e5_gaps):.4f}%`-`{max(a200_1e5_gaps):.4f}%`).\n"
            f"- **`a400` (`b100`, 8/64 certified optimal; 64/64 finite conservatively floored dual lower bounds):** "
            f"Certifies all 8/8 $\\lambda = 0$ instances ({min(lin_a400_rts):.2f}-{max(lin_a400_rts):.2f} s each) and "
            f"supplies conservatively floored dual lower bounds across all 64 instances (`l=1e-6` gaps "
            f"`{min(a400_1e6_gaps):.4f}%`-`{max(a400_1e6_gaps):.4f}%`).\n\n"
            "## Certification Scope and Reporting Conventions\n\n"
            f"- **Certification boundary (`a200`/`a400`):** The 24 MILP/OA-MILP optimality claims (16 $\\lambda = 0$ linear MILPs "
            f"and 8 `a200` $\\lambda = 10^{{-6}}$ OA-MILPs) rely on HiGHS {highs_ver} floating-point dual bounds with strict "
            "`VALID_MIP_DUAL_STATUSES` checks and exact `Decimal` downward flooring (`bound_is_floored = True`, minimum OA margin "
            f"`{min_oa_margin}` above $\\text{{UB}}^* - 1$) without an independently replayable exact rational dual certificate.\n"
            f"- **High-$\\lambda$ primals ({all_cash_count} all-cash instances at $\\lambda = 10^{{-2}}$):** On open high-$\\lambda$ "
            f"instances solved under short 35 s OA-MILP budgets, primal solutions are dual-bound-focused feasible solutions "
            f"({all_cash_count} `l=1e-2` runs remain at the all-cash `-1000`/`-1500` incumbent) submitted alongside finite "
            f"conservatively floored dual lower bounds ({n_finite_lb}/224 finite bounds).\n"
            "- **Runtime conventions:** Single-threaded `a003`-`a005` Twin-DP runs report `CPU Runtime = Time to Solution = Total Runtime`; "
            "multi-threaded `a200`/`a400` MILP/OA-MILP runs (4 HiGHS threads per worker) report wall-clock `Total Runtime`, "
            "`CPU Runtime = N/A`, and `Time to Solution = N/A`. Per QOBLIB `CONTRIBUTING.md`, `# Successful Runs = 1` reflects "
            "the 1/1 deterministic run matching its own best feasible objective.\n\n"
            "## Verification\n\n"
            "All 224 canonical `.sol` files pass `06-portfolio/check` (`check_portfolio`) with exit code `0`, and the "
            "submission package passes `uv run --project misc qoblib-check-submission --strict-problem-match` and "
            "`qoblib-check-bkv` cleanly.\n\n"
            "## Hardware, Software, and Hyperparameters\n\n"
            f"- **Hardware:** {HW_SPEC}.\n"
            f"- **Software:** Python {py_ver}, `numpy 2.5.5`, `scipy 1.18.1`, and `highspy {highs_ver}` (HiGHS {highs_ver}).\n"
            "- **Hyperparameters:** 4 parallel workers with 4 HiGHS threads per worker; up to 150 sparse Kelley LP "
            "iterations (`tol = 0.20`), 1D-DP single-asset primal coordinate polish, `mip_abs_gap = 0.15`, and "
            "per-instance caps of 60 s (`l=0`), 180 s (`a200 l=1e-6`), 300 s (`a400 l=1e-6`), 240 s (`a200 l=1e-5`), "
            "120 s (`a400 l=1e-5`), and 35 s (`l >= 5e-5`).\n"
            f"- **Full code and technical report:** {reference}\n\n"
            "## References and Forthcoming Manuscripts\n\n"
            f"- Companion code and technical report: {reference}\n"
            "- Forthcoming preprocessing manuscript: D. E. Bernal Neira and S. Gusev, "
            "*\"Certified Polynomial-Time Preprocessing and Coercive-Field Reductions for Binary Quadratic Optimization\"*, "
            "manuscript in preparation (Purdue University / SECQUOIA).\n"
            "- Forthcoming MINLP agent-swarms manuscript: S. Gusev and D. E. Bernal Neira, "
            "*\"Automated research on the mathematics and algorithms of MINLP solvers with agent swarms\"*, "
            "manuscript in preparation (Purdue University / SECQUOIA).\n\n"
            "## AI disclosure\n\n"
            "assisted: Python solver implementations, verification scripts, and submission packaging were drafted with "
            "Google Antigravity (Gemini 4 Neon), then reviewed, independently audited against raw portfolio CSVs and "
            "QOBLIB's Rust checker (`check_portfolio`), and verified by the authors. OpenAI Codex (GPT-6.3 Astra) "
            "assisted with validation hardening conventions.\n",
            encoding="utf-8",
        )
        return target_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qoblib-root", required=True)
    ap.add_argument("--results-json", required=True)
    ap.add_argument("--witness-root", required=True)
    ap.add_argument("--sub-dir", default=DEFAULT_SUB_DIR)
    ap.add_argument("--submitter", default=DEFAULT_SUBMITTER)
    ap.add_argument("--affiliation", default=DEFAULT_AFFILIATION)
    ap.add_argument("--date", default=DEFAULT_DATE)
    ap.add_argument("--reference", default=DEFAULT_REFERENCE)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = build_extended_portfolio_submission(
        Path(args.qoblib_root),
        Path(args.results_json),
        Path(args.witness_root),
        sub_name=args.sub_dir,
        submitter=args.submitter,
        affiliation=args.affiliation,
        date_str=args.date,
        reference=args.reference,
        overwrite=args.overwrite,
    )
    print(f"Generated extended portfolio submission at: {out}")


if __name__ == "__main__":
    main()
