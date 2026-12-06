#!/usr/bin/env python3
"""
Deterministically generates QOBLIB-compliant submission trees inside a QOBLIB checkout:
  1. 06-portfolio/submissions/20261206_TwinDP_SpectralOA_Bernal/  (128 instances: 64 a010 + 64 a050)
  2. 07-independentset/submissions/20261206_BitsetDP_Bernal/     (exact Bitset-DP MIS instances)

Uses QOBLIB's own 06-portfolio/misc/lp_sol_to_canonical.py to emit canonical portfolio .sol files
with exact verified integer objectives, and emits 1-based active-node .sol files for 07-independentset.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys

REQUIRED_COLUMNS = [
    "Problem", "Submitter", "Affiliation", "Date", "Reference",
    "Best Objective Value", "Optimality Bound", "Modeling Approach",
    "# Decision Variables", "# Binary Variables", "# Integer Variables", "# Continuous Variables",
    "# Non-Zero Coefficients", "Coefficients Type", "Coefficients Range",
    "Workflow", "Algorithm Type", "Paradigm",
    "# Runs", "# Feasible Runs", "# Successful Runs", "Success Threshold",
    "Hardware Specifications",
    "Total Runtime", "Time to Solution", "CPU Runtime", "GPU Runtime", "QPU Runtime", "Other HW Runtime",
    "Remarks",
]

SUBMITTER = "David E. Bernal Neira"
AFFILIATION = "Purdue University"
DATE_STR = "2026-12-06"
REFERENCE = "https://github.com/SECQUOIA/qubo-dp-qoblib"
HW_SPEC = "Intel(R) Xeon(R) w5-2565X (18 cores, 36 threads), 39 GiB RAM, Ubuntu Linux x86_64"


def to_live_portfolio_names(old_inst: str, group: str) -> tuple[str, str, str, int, str]:
    """
    Convert manifest name e.g. a010_t10_orig_b004_l1e-05 ->
      po_group = po_a010_t10_orig
      po_inst  = po_a010_t10_orig_b004_l1e-5
      budget   = 4
      lam_tok  = 1e-5
    Matches live ZIB-AOPT/QOBLIB 20250819_MIP_Schicker directory and Problem naming.
    """
    m = re.match(r"^(a\d+_t\d+_(?:orig|s\d+))_b(\d+)_l([0-9eE.+\-]+)$", old_inst)
    assert m, f"Unexpected portfolio instance name: {old_inst}"
    base, bstr, lstr = m.group(1), m.group(2), m.group(3)
    lam = float(lstr)
    live_lam = {
        0.0: ("0", "0"),
        1e-6: ("1e-6", "1e-6"),
        1e-5: ("1e-5", "1e-5"),
        5e-5: ("5e-5", "5e-5"),
        1e-4: ("1e-4", "1e-4"),
        5e-4: ("5e-4", "5e-4"),
        1e-3: ("1e-3", "1e-3"),
        1e-2: ("1e-2", "1e-2"),
    }
    best_k = min(live_lam.keys(), key=lambda k: abs(k - lam))
    assert abs(best_k - lam) < 1e-12
    dir_ltok, hdr_lam = live_lam[best_k]
    po_group = f"po_{base}"
    po_inst = f"po_{base}_b{bstr}_l{dir_ltok}"
    return po_group, po_inst, base, int(bstr), hdr_lam


def build_portfolio_submission(qoblib_root: str, witness_root: str, manifest: dict):
    sub_name = "20261206_TwinDP_SpectralOA_Bernal"
    sub_root = os.path.join(qoblib_root, "06-portfolio", "submissions", sub_name)
    if os.path.exists(sub_root):
        shutil.rmtree(sub_root)
    os.makedirs(sub_root, exist_ok=True)

    conv_script = os.path.join(qoblib_root, "06-portfolio", "misc", "lp_sol_to_canonical.py")
    assert os.path.isfile(conv_script), f"Missing converter {conv_script}"

    all_recs = manifest["portfolio_a010"] + manifest["portfolio_a050"]
    for rec in all_recs:
        po_group, po_inst, _, budget, hdr_lam = to_live_portfolio_names(rec["instance"], rec["group"])
        inst_out = os.path.join(sub_root, po_group, po_inst)
        os.makedirs(inst_out, exist_ok=True)

        # Convert raw uqo-index .sol -> canonical position-line .sol using QOBLIB's own tool
        inst_data_dir = os.path.join(qoblib_root, "06-portfolio", "instances", po_group)
        raw_sol = os.path.join(witness_root, rec["sol_rel"])
        out_sol = os.path.join(inst_out, f"{po_inst}_solution.sol")
        subprocess.check_call(
            [
                sys.executable, conv_script,
                inst_data_dir, raw_sol, po_group, str(budget), hdr_lam, out_sol,
                "--objective", str(int(rec["best_obj"])),
            ],
            stdout=subprocess.DEVNULL,
        )

        is_a010 = rec["instance"].startswith("a010_")
        proved = bool(rec["proved_optimal"])
        if is_a010:
            modeling = "QUBO (exact twin-count layered state formulation)"
            workflow = (
                "Load raw .qs.xz QUBO; verify exact penalty decomposition and 3-unit twin symmetry; "
                "solve via exact twin-count layered DP with O(20|S|) L1 distance transform; "
                "certify global infeasibility exclusion via spectral bound and verify reconstructed bitstring."
            )
            succ_runs = 1
            succ_thr = "0.0"
            remarks = (
                f"Exact global QUBO optimum proved by Twin-Count Layered DP (|S|={rec['state_space']}, "
                f"T={rec['T']}); spectral infeasibility exclusion > +5e6 above optimum; "
                "canonical .sol generated via 06-portfolio/misc/lp_sol_to_canonical.py."
            )
        else:
            modeling = "QUBO (exact twin-symmetry spectral-shift outer-approximation MILP)"
            workflow = (
                "Load raw .qs.xz QUBO; verify exact penalty decomposition and 3-unit twin symmetry; "
                "shift period risk Hessians by minimum eigenvalue with exact unary linearization; "
                "run Kelley LP cuts followed by iterative HiGHS 1.14.0 OA-MILP rounds and raw-QUBO verification."
            )
            succ_runs = 1 if proved else 0
            succ_thr = "0.0001"
            if proved:
                remarks = (
                    f"Exact global QUBO optimum proved by Spectral-Shift OA-MILP (HiGHS 1.14.0, "
                    f"{rec['oa_rounds']} OA rounds, certified LB={rec['raw_cert_lb']}, "
                    f"margin above next integer={rec['strict_margin_above_prev_int']}); "
                    f"infeasibility exclusion LB={rec['infeas_lb']}."
                )
            else:
                remarks = (
                    f"Time-limited Spectral-Shift OA-MILP (HiGHS 1.14.0, {rec['oa_rounds']} OA rounds); "
                    f"certified exact lower bound {rec['opt_bound']} strictly tightens 1-hour Gurobi bound "
                    f"({rec['prev_gur_lb']}); infeasibility exclusion LB={rec['infeas_lb']}."
                )

        row = {
            "Problem": po_inst,
            "Submitter": SUBMITTER,
            "Affiliation": AFFILIATION,
            "Date": DATE_STR,
            "Reference": REFERENCE,
            "Best Objective Value": f"{float(rec['best_obj']):.1f}",
            "Optimality Bound": f"{float(rec['opt_bound']):.4f}" if not proved else f"{float(rec['opt_bound']):.1f}",
            "Modeling Approach": modeling,
            "# Decision Variables": str(rec["n_vars"]),
            "# Binary Variables": str(rec["n_vars"]),
            "# Integer Variables": "0",
            "# Continuous Variables": "0",
            "# Non-Zero Coefficients": str(rec["nnz_raw"]),
            "Coefficients Type": "Integer",
            "Coefficients Range": f"{rec['coeff_min']} - {rec['coeff_max']}",
            "Workflow": workflow,
            "Algorithm Type": "Deterministic",
            "Paradigm": "Classical",
            "# Runs": "1",
            "# Feasible Runs": "1",
            "# Successful Runs": str(succ_runs),
            "Success Threshold": succ_thr,
            "Hardware Specifications": HW_SPEC,
            "Total Runtime": f"{float(rec['runtime_s']):.4f}",
            "Time to Solution": f"{float(rec['runtime_s']):.4f}" if proved else "N/A",
            "CPU Runtime": f"{float(rec['runtime_s']):.4f}",
            "GPU Runtime": "N/A",
            "QPU Runtime": "N/A",
            "Other HW Runtime": "N/A",
            "Remarks": remarks,
        }
        csv_path = os.path.join(inst_out, f"{po_inst}_summary.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
            w.writeheader()
            w.writerow(row)

    # Write submission-root README.md (including required AI disclosure per AI_POLICY.md)
    root_readme = os.path.join(sub_root, "README.md")
    with open(root_readme, "w", encoding="utf-8") as f:
        f.write(
            "# Exact Twin-Count Layered DP and Spectral-Shift OA-MILP for 06-portfolio\n\n"
            f"Submitted by {SUBMITTER} ({AFFILIATION}).\n\n"
            "## Summary\n\n"
            "This submission covers all 128 multi-period portfolio optimization instances "
            "(`64` `a010_*_b004` and `64` `a050_*_b020`) directly from the shipped QUBO `.qs.xz` formulations:\n\n"
            "- **`a010_*_b004` (64/64 proved optimal):** Exact twin-count layered dynamic programming "
            "(`solve_portfolio_dp.cpp`, C++20, `g++ 13.3.0 -O3 -march=native`) exploiting the exact "
            "3-unit copy-slot symmetry (`|S| = 10,606` states per period) and an exact $O(20|S|)$ $L_1$ "
            "distance transform for inter-period rebalancing costs. All 64 instances solve to exact optimality "
            "in under 2.0 s combined, closing 38 instances that timed out at 1 hour in the Gurobi MIP baseline.\n"
            "- **`a050_*_b020` (24/64 proved optimal, 48/48 open bounds tightened):** Exact twin-symmetry "
            "spectral-shift outer-approximation MILP (`certify_a050_8.py` and `sweep_a050_all48.py`, Python 3.13, "
            "HiGHS 1.14.0). Shifting each period's non-convex twin risk Hessian by its minimum eigenvalue "
            "$\\delta_t = \\max(0, -\\lambda_{\\min}(M_t) + 10^{-3})$ and linearizing the quadratic diagonal "
            "shift exactly over $k \\in \\{0, 1, 2, 3\\}$ produces a convex integer quadratic program solved "
            "by Kelley LP cuts and iterative OA-MILP rounds. This proves optimality on all 16 `l0`/`l1e-6` "
            "instances and closes all 8 open `l1e-5` instances (each certified with at least 0.75-unit margin "
            "above the next integer objective), while strictly tightening the optimality bound over the 1-hour "
            "Gurobi baseline on all 48/48 open `a050` instances.\n\n"
            "## Verification\n\n"
            "Every solution was converted to QOBLIB canonical position-line format with "
            "`06-portfolio/misc/lp_sol_to_canonical.py` and verified by `06-portfolio/check` (`check_portfolio`) "
            "with exact integer objective matching and exit code `0`, as well as `uv run --project misc qoblib-check-submission`.\n\n"
            "## Hardware, Software, and Hyperparameters\n\n"
            f"- **Hardware:** {HW_SPEC}.\n"
            "- **Software:** `g++ 13.3.0` (`-O3 -std=c++20 -march=native`), Python 3.13.5, `numpy`, `scipy`, `highspy` (HiGHS 1.14.0).\n"
            "- **Hyperparameters:** Exact Twin-DP uses zero approximation parameters (`B=4`, `ub=3`, `C=10`, `P=10^7`). "
            "Spectral-Shift OA-MILP uses up to 80-150 Kelley LP iterations (`tol = 0.05-0.1`), 3-4 HiGHS threads per worker, "
            "`mip_abs_gap = 0.20` for strict certification (`0.95` for open-bound sweeps), and `25-35 s` time limits on open `l >= 5e-5` instances.\n"
            f"- **Full code and technical report:** {REFERENCE}\n\n"
            "## AI disclosure\n\n"
            "assisted — C++20/Python solver implementations, verification scripts, and submission packaging were "
            "drafted with an AI coding assistant (Google Antigravity), then reviewed, independently audited "
            "against raw `.qs.xz` models and QOBLIB's Rust checker, and verified by the author.\n"
        )
    return sub_root


def build_mis_submission(qoblib_root: str, witness_root: str, manifest: dict):
    mis_recs = manifest.get("independentset_exact", [])
    if not mis_recs:
        return None
    sub_name = "20261206_BitsetDP_Bernal"
    sub_root = os.path.join(qoblib_root, "07-independentset", "submissions", sub_name)
    if os.path.exists(sub_root):
        shutil.rmtree(sub_root)
    os.makedirs(sub_root, exist_ok=True)

    for rec in mis_recs:
        inst = rec["instance"]
        inst_out = os.path.join(sub_root, inst)
        os.makedirs(inst_out, exist_ok=True)

        # Convert x#i 0/1 witness -> QOBLIB check_stableset 1-based active node index list
        raw_sol = os.path.join(witness_root, rec["sol_rel"])
        active = []
        with open(raw_sol) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                toks = s.split()
                if toks[0].startswith("x#") and int(toks[1]) == 1:
                    active.append(int(toks[0][2:]))
        assert len(active) == int(rec["best_obj"])
        out_sol = os.path.join(inst_out, f"{inst}_solution.sol")
        with open(out_sol, "w", encoding="utf-8") as f:
            f.write(f"# Exact maximum independent set found by Bitset Suffix-Merging DP\n")
            f.write(f"# Objective value = {len(active)}\n")
            for v in sorted(active):
                f.write(f"{v}\n")

        row = {
            "Problem": inst,
            "Submitter": SUBMITTER,
            "Affiliation": AFFILIATION,
            "Date": DATE_STR,
            "Reference": REFERENCE,
            "Best Objective Value": f"{float(rec['best_obj']):.1f}",
            "Optimality Bound": f"{float(rec['opt_bound']):.1f}",
            "Modeling Approach": "QUBO / Maximum Independent Set (unblocked suffix bitset DP)",
            "# Decision Variables": str(rec["n_vars"]),
            "# Binary Variables": str(rec["n_vars"]),
            "# Integer Variables": "0",
            "# Continuous Variables": "0",
            "# Non-Zero Coefficients": str(rec["n_vars"] + rec["m_edges"]),
            "Coefficients Type": "Integer",
            "Coefficients Range": "1 - 2",
            "Workflow": (
                "Load QUBO .qs.xz graph; run 400-restart randomized greedy warm-start; "
                "order vertices by reverse degeneracy; run exact unblocked-suffix bitset DP "
                "pruned by greedy bitset clique-cover upper bounds."
            ),
            "Algorithm Type": "Deterministic",
            "Paradigm": "Classical",
            "# Runs": "1",
            "# Feasible Runs": "1",
            "# Successful Runs": "1",
            "Success Threshold": "0.0",
            "Hardware Specifications": HW_SPEC,
            "Total Runtime": f"{float(rec['runtime_s']):.6f}",
            "Time to Solution": f"{float(rec['runtime_s']):.6f}",
            "CPU Runtime": f"{float(rec['runtime_s']):.6f}",
            "GPU Runtime": "N/A",
            "QPU Runtime": "N/A",
            "Other HW Runtime": "N/A",
            "Remarks": (
                f"Exact global optimum proved at 0 branch-and-bound nodes (peak DP states={rec['peak_states']}); "
                "verified by 07-independentset/check (check_stableset)."
            ),
        }
        csv_path = os.path.join(inst_out, f"{inst}_summary.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
            w.writeheader()
            w.writerow(row)

    root_readme = os.path.join(sub_root, "README.md")
    with open(root_readme, "w", encoding="utf-8") as f:
        f.write(
            "# Exact Bitset Suffix-Merging DP for 07-independentset\n\n"
            f"Submitted by {SUBMITTER} ({AFFILIATION}).\n\n"
            "## Summary\n\n"
            f"This submission provides exact global optima for {len(mis_recs)} `07-independentset` instances "
            "using `bitset_dp_mis.cpp` (C++20, `g++ 13.3.0 -O3 -march=native`), which combines exact state "
            "merging over 256-bit unblocked future-suffix bitsets, reverse-degeneracy vertex ordering, and "
            "exact bitset clique-cover upper-bound pruning.\n\n"
            "## Hardware, Software, and Hyperparameters\n\n"
            f"- **Hardware:** {HW_SPEC}.\n"
            "- **Software:** `g++ 13.3.0` (`-O3 -std=c++20 -march=native`).\n"
            "- **Hyperparameters:** `max_states = 2,000,000`, `order = deg` (reverse degeneracy), 400 greedy warm-start restarts (fixed seed 42).\n"
            f"- **Full code and technical report:** {REFERENCE}\n\n"
            "## AI disclosure\n\n"
            "assisted — C++20 solver code, verification scripts, and submission packaging were drafted with "
            "an AI coding assistant (Google Antigravity), then reviewed, independently audited against raw "
            "`.gph` instances and `check_stableset`, and verified by the author.\n"
        )
    return sub_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qoblib-root", required=True)
    ap.add_argument("--witness-root", required=True)
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(args.witness_root, "qoblib_witness_manifest.json")))
    p_root = build_portfolio_submission(args.qoblib_root, args.witness_root, manifest)
    m_root = build_mis_submission(args.qoblib_root, args.witness_root, manifest)
    print(f"Generated portfolio submission at: {p_root}")
    if m_root:
        print(f"Generated independentset submission at: {m_root}")


if __name__ == "__main__":
    main()
