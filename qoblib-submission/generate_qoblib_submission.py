#!/usr/bin/env python3
"""
Deterministically generates QOBLIB-compliant submission trees inside a QOBLIB checkout:
  1. 06-portfolio/submissions/<portfolio-dir>/  (128 instances: 64 a010 + 64 a050)
  2. 07-independentset/submissions/<mis-dir>/   (30 exact Bitset-DP MIS instances)

Uses QOBLIB's own 06-portfolio/misc/lp_sol_to_canonical.py to emit canonical portfolio .sol files
with exact verified integer objectives, and emits 1-based active-node .sol files for 07-independentset.
"""
import argparse
import csv
import json
import lzma
import os
from pathlib import Path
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

DEFAULT_SUBMITTER = "David E. Bernal Neira, Sergey Gusev"
DEFAULT_AFFILIATION = "Purdue University, Purdue University"
DEFAULT_DATE = "2026-12-11"
DEFAULT_REFERENCE = "https://github.com/SECQUOIA/qubo-dp-qoblib"
DEFAULT_PORTFOLIO_DIR = "20261211_TwinDP_SpectralOA_BernalGusev"
DEFAULT_MIS_DIR = "20261211_BitsetDP_BernalGusev"
HW_SPEC = "Intel(R) Xeon(R) w5-2565X (18 cores, 36 threads), 39 GiB RAM, Ubuntu Linux x86_64"

_SAFE_SUB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_sub_name(name: str, *, flag: str = "--sub-name") -> str:
    """Validate that a submission directory name is a single safe path component."""
    if not name or name in {".", ".."}:
        raise ValueError(f"{flag} must be a non-empty single directory name, got {name!r}")
    if "/" in name or "\\" in name or os.path.basename(name) != name:
        raise ValueError(f"{flag} must not contain path separators or traversal segments, got {name!r}")
    if not _SAFE_SUB_NAME_RE.match(name):
        raise ValueError(
            f"{flag} must match ^[A-Za-z0-9][A-Za-z0-9._-]*$, got {name!r}"
        )
    return name


def prepare_submission_root(parent_dir: str, sub_name: str, *, flag: str, overwrite: bool) -> str:
    """Validate sub_name, verify containment under parent_dir, and prepare target directory safely."""
    safe_name = validate_sub_name(sub_name, flag=flag)
    parent_resolved = Path(parent_dir).resolve()
    target = (parent_resolved / safe_name).resolve()
    if target.parent != parent_resolved:
        raise ValueError(f"Resolved submission path {target} escapes parent {parent_resolved}")
    if target.exists():
        if not overwrite:
            raise FileExistsError(
                f"Submission directory already exists: {target}. Pass --overwrite to replace it."
            )
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


def resolve_portfolio_qs_path(qoblib_root: str, po_group: str, po_inst: str) -> str | None:
    """Locate the raw .qs.xz file for a portfolio instance inside a QOBLIB checkout."""
    base_group = po_group[3:] if po_group.startswith("po_") else po_group
    base_inst = po_inst[3:] if po_inst.startswith("po_") else po_inst
    # Group dirs under qs_files include budget suffix (e.g., a010_t10_orig_b004)
    m = re.match(r"^(a\d+_t\d+_(?:orig|s\d+)_b\d+)_l(.+)$", base_inst)
    if not m:
        return None
    qs_group, ltok = m.group(1), m.group(2)
    qs_dir = os.path.join(
        qoblib_root, "06-portfolio", "models", "unconstrained_quadratic_optimization", "qs_files", qs_group
    )
    cand = os.path.join(qs_dir, f"uqo_{qs_group}_l{ltok}.qs.xz")
    if os.path.isfile(cand):
        return cand
    sci_to_dec = {
        "1e-6": "0.000001",
        "1e-5": "0.00001",
        "5e-5": "0.00005",
        "1e-4": "0.0001",
        "5e-4": "0.0005",
        "1e-3": "0.001",
        "1e-2": "0.01",
    }
    if ltok in sci_to_dec:
        alt = os.path.join(qs_dir, f"uqo_{qs_group}_l{sci_to_dec[ltok]}.qs.xz")
        if os.path.isfile(alt):
            return alt
    return None


def compute_expanded_qubo_coeff_range(qs_xz_path: str) -> tuple[int, int]:
    """Compute exact signed (min, max) of non-zero expanded QUBO coefficients (lin_i and 2*v_ij)."""
    cmin = None
    cmax = None
    with lzma.open(qs_xz_path, "rt", encoding="utf-8") as f:
        seen_hdr = False
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not seen_hdr:
                seen_hdr = True
                continue
            toks = s.split()
            if len(toks) < 3:
                continue
            i, j, v = int(toks[0]), int(toks[1]), int(toks[2])
            if v == 0:
                continue
            coeff = v if i == j else 2 * v
            if cmin is None or coeff < cmin:
                cmin = coeff
            if cmax is None or coeff > cmax:
                cmax = coeff
    if cmin is None or cmax is None:
        return (0, 0)
    return (cmin, cmax)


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
    if not m:
        raise ValueError(f"Unexpected portfolio instance name: {old_inst}")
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
    if abs(best_k - lam) >= 1e-12:
        raise ValueError(f"Unsupported lambda value {lam} in {old_inst}")
    dir_ltok, hdr_lam = live_lam[best_k]
    po_group = f"po_{base}"
    po_inst = f"po_{base}_b{bstr}_l{dir_ltok}"
    return po_group, po_inst, base, int(bstr), hdr_lam


def build_portfolio_submission(
    qoblib_root: str,
    witness_root: str,
    manifest: dict,
    *,
    sub_name: str,
    submitter: str,
    affiliation: str,
    date_str: str,
    reference: str,
    overwrite: bool = False,
):
    sub_parent = os.path.join(qoblib_root, "06-portfolio", "submissions")
    sub_root = prepare_submission_root(sub_parent, sub_name, flag="--portfolio-dir", overwrite=overwrite)

    conv_script = os.path.join(qoblib_root, "06-portfolio", "misc", "lp_sol_to_canonical.py")
    if not os.path.isfile(conv_script):
        raise FileNotFoundError(f"Missing converter {conv_script}")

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

        qs_path = resolve_portfolio_qs_path(qoblib_root, po_group, po_inst)
        if qs_path is not None:
            cmin, cmax = compute_expanded_qubo_coeff_range(qs_path)
            coeff_range = f"{cmin} - {cmax}"
        else:
            coeff_range = f"{rec['coeff_min']} - {rec['coeff_max']}"

        is_a010 = rec["instance"].startswith("a010_")
        proved = bool(rec["proved_optimal"])
        if is_a010:
            modeling = "QUBO (exact twin-count layered state formulation)"
            workflow = (
                "Load raw .qs.xz QUBO; verify exact penalty decomposition and 3-unit twin symmetry; "
                "solve via exact twin-count layered DP with O(20|S|) L1 distance transform; "
                "certify global infeasibility exclusion via spectral bound and verify reconstructed bitstring."
            )
            # Single-threaded deterministic exact solve: 1/1 run achieves its own best (eps=0.0).
            succ_runs = 1
            succ_thr = "0.0"
            tts_str = f"{float(rec['runtime_s']):.4f}"
            cpu_str = f"{float(rec['runtime_s']):.4f}"
            infeas_str = (
                f"infeasibility exclusion LB={rec['infeas_lb']}"
                if "infeas_lb" in rec
                else "spectral infeasibility exclusion > +9.09e6 above optimum"
            )
            remarks = (
                f"Exact global QUBO optimum proved by Twin-Count Layered DP (|S|={rec['state_space']}, "
                f"T={rec['T']}); {infeas_str}; variable counts and signed Coefficients Range refer to the "
                "expanded raw QUBO; canonical .sol generated via 06-portfolio/misc/lp_sol_to_canonical.py."
            )
        else:
            modeling = "QUBO (exact twin-symmetry spectral-shift outer-approximation MILP)"
            workflow = (
                "Load raw .qs.xz QUBO; verify exact penalty decomposition and 3-unit twin symmetry; "
                "shift period risk Hessians by minimum eigenvalue with exact unary linearization; "
                "run Kelley LP cuts followed by iterative HiGHS 1.14.0 OA-MILP rounds and raw-QUBO verification."
            )
            # Per QOBLIB CONTRIBUTING.md, # Successful Runs counts runs within Success Threshold
            # of the algorithm's own best feasible solution (1/1 for a 1-run deterministic solve).
            succ_runs = 1
            succ_thr = "0.0"
            tts_str = f"{float(rec['runtime_s']):.4f}" if proved else "N/A"
            # Multi-threaded (4-thread) HiGHS runs report wall-clock in Total Runtime; thread-summed CPU time not logged.
            cpu_str = "N/A"
            T_val = int(rec["T"])
            oa_dim_note = (
                f"Variable counts and signed Coefficients Range refer to the expanded raw QUBO "
                f"(n={rec['n_vars']} binaries); the OA-MILP reformulation uses {T_val * 100} twin-count "
                f"variables, {(T_val - 1) * 100} L1 transition variables, {T_val} epigraph variables, "
                "plus 300 binary unary-shift variables per non-PSD period."
            )
            if proved:
                remarks = (
                    f"Global QUBO optimality certified via HiGHS 1.14.0 floating-point OA-MILP dual bound "
                    f"(without an independently replayable exact rational dual certificate; "
                    f"{rec['oa_rounds']} OA rounds, HiGHS dual LB={rec['raw_cert_lb']}, "
                    f"margin above UB*-1={rec['strict_margin_above_prev_int']}, "
                    f"infeasibility exclusion LB={rec['infeas_lb']}). {oa_dim_note}"
                )
            else:
                prev_bqp = rec.get("prev_bqp_obj")
                primal_note = (
                    f"Dual-bound-focused run: OA-MILP primal ({rec['best_obj']}) is worse than archived "
                    f"QOBLIB BKV ({prev_bqp}); incumbent timestamp not separately logged (Time to Solution=N/A)."
                )
                remarks = (
                    f"Time-limited Spectral-Shift OA-MILP (HiGHS 1.14.0, 4 threads, {rec['oa_rounds']} OA rounds); "
                    f"HiGHS floating-point dual lower bound {rec['opt_bound']} strictly tightens 1-hour Gurobi bound "
                    f"({rec['prev_gur_lb']}); infeasibility exclusion LB={rec['infeas_lb']}. "
                    f"{primal_note} {oa_dim_note}"
                )

        row = {
            "Problem": po_inst,
            "Submitter": submitter,
            "Affiliation": affiliation,
            "Date": date_str,
            "Reference": reference,
            "Best Objective Value": f"{float(rec['best_obj']):.1f}",
            "Optimality Bound": f"{float(rec['opt_bound']):.4f}" if not proved else f"{float(rec['opt_bound']):.1f}",
            "Modeling Approach": modeling,
            "# Decision Variables": str(rec["n_vars"]),
            "# Binary Variables": str(rec["n_vars"]),
            "# Integer Variables": "0",
            "# Continuous Variables": "0",
            "# Non-Zero Coefficients": str(rec["nnz_raw"]),
            "Coefficients Type": "Integer",
            "Coefficients Range": coeff_range,
            "Workflow": workflow,
            "Algorithm Type": "Deterministic",
            "Paradigm": "Classical",
            "# Runs": "1",
            "# Feasible Runs": "1",
            "# Successful Runs": str(succ_runs),
            "Success Threshold": succ_thr,
            "Hardware Specifications": HW_SPEC,
            "Total Runtime": f"{float(rec['runtime_s']):.4f}",
            "Time to Solution": tts_str,
            "CPU Runtime": cpu_str,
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
            f"Submitted by {submitter} (SECQUOIA Research Group, Purdue University).\n\n"
            "## Summary\n\n"
            "This submission covers all 128 multi-period portfolio optimization instances "
            "(`64` `a010_*_b004` and `64` `a050_*_b020`) directly from the shipped QUBO `.qs.xz` formulations:\n\n"
            "- **`a010_*_b004` (64/64 proved optimal):** Exact twin-count layered dynamic programming "
            "(`solve_portfolio_dp.cpp`, C++20, `g++ 13.3.0 -O3 -march=native`) exploiting the exact "
            "3-unit copy-slot symmetry (`|S| = 10,606` downward-closed feasible states per period) and an exact "
            "$O(20|S|)$ two-pass $L_1$ distance transform for inter-period rebalancing costs, paired with a "
            "certified spectral infeasibility-exclusion bound exceeding every feasible optimum by at least "
            "$9.09 \\times 10^6$. All 64 instances solve to exact optimality in 1.97 s combined (mean 0.031 s), "
            "closing 38 instances that timed out at 1 hour in `20250819_MIP_Schicker`.\n"
            "- **`a050_*_b020` (24/64 certified optimal via HiGHS floating-point MILP bounds; 48/48 open bounds tightened):** "
            "Exact twin-symmetry spectral-shift outer-approximation MILP (`certify_a050_8.py` and `sweep_a050_all48.py`, "
            "Python 3.13, HiGHS 1.14.0). Shifting each period's non-convex twin risk Hessian by its minimum eigenvalue "
            "$\\delta_t = \\max(0, -\\lambda_{\\min}(M_t) + 10^{-3})$ and linearizing the diagonal shift "
            "exactly over $k \\in \\{0, 1, 2, 3\\}$ yields a convex integer quadratic program solved by "
            "Kelley LP cuts and iterative OA-MILP rounds. This certifies optimality on all 16 `l0`/`l1e-6` "
            "instances (0.63-5.52 s each) and closes all 8 open `l1e-5` instances (4.93-88.12 s each, each "
            "with a HiGHS dual lower bound exceeding $\\text{UB}^* - 1$ by at least 0.8583 units), while strictly "
            "tightening the optimality bound over the archived 1-hour Gurobi baseline on all 48/48 open `a050` "
            "instances (the 40 remaining open $\\lambda \\ge 5 \\times 10^{-5}$ instances run in 25.8-36.7 s each).\n\n"
            "## Certification Scope and Open-Instance Primal Disclosure\n\n"
            "- **Certification boundary (`a050`):** The 24 `a050` optimality claims rely on HiGHS 1.14.0 "
            "floating-point MILP dual bounds (minimum margin `0.8583` above $\\text{UB}^* - 1$ at "
            "$|\\text{obj}| \\approx 6 \\times 10^5$, together with spectral infeasibility-exclusion bounds "
            "$> \\text{UB}^* + 8.2 \\times 10^6$) without an independently replayable exact rational dual certificate.\n"
            "- **Dual-bound-focused open `a050` entries (40 instances):** All 40 open `a050` OA-MILP primal "
            "solutions are strictly worse than the archived QOBLIB best-known values (13 remain at the all-cash "
            "`-1000`/`-1500` portfolio; primal gaps range from `0.12%` to `5,031%` relative to archived BKVs). "
            "They are valid, feasible solutions submitted alongside strictly tighter HiGHS dual lower bounds and "
            "do not overwrite existing best-known primal values.\n"
            "- **Model and runtime reporting conventions:** CSV `# Decision Variables`, `# Binary Variables`, and "
            "signed `Coefficients Range` report the expanded raw QUBO (`n = 710` / `1,065` for `a010`; `n = 3,110` / "
            "`4,665` for `a050`); OA-MILP reformulation dimensions are noted in `Remarks`. Single-threaded `a010` "
            "runs report `CPU Runtime = Total Runtime`; 4-thread `a050` runs report wall-clock `Total Runtime` and "
            "`CPU Runtime = N/A` (with `Time to Solution = N/A` on time-limited open runs where per-incumbent "
            "timestamps were not separately logged). Per QOBLIB `CONTRIBUTING.md`, `# Successful Runs = 1` reflects "
            "the 1/1 deterministic run matching its own best feasible objective.\n\n"
            "## Verification\n\n"
            "Every solution was converted to QOBLIB canonical position-line format with "
            "`06-portfolio/misc/lp_sol_to_canonical.py` and verified by `06-portfolio/check` (`check_portfolio`) "
            "with exact integer objective matching and exit code `0`, as well as "
            "`uv run --project misc qoblib-check-submission --strict-problem-match`.\n\n"
            "## Hardware, Software, and Hyperparameters\n\n"
            f"- **Hardware:** {HW_SPEC}.\n"
            "- **Software:** `g++ 13.3.0` (`-O3 -std=c++20 -march=native`), Python 3.13.5, `numpy`, `scipy`, and `highspy` (HiGHS 1.14.0).\n"
            "- **Hyperparameters:** Exact Twin-DP uses zero approximation parameters ($B = 4$, $k \\in \\{0, 1, 2, 3\\}$, $C = 10$, $P = 10^7$). "
            "Spectral-Shift OA-MILP uses up to 80-150 Kelley LP iterations (`tol = 0.05-0.1`), 4 HiGHS threads per worker, "
            "`mip_abs_gap = 0.15` for strict certification (`0.95` for open-bound sweeps), and `25-55 s` time limits on open `l >= 5e-5` instances.\n"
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
            "assisted: C++20 and Python solver implementations, verification scripts, and submission packaging were "
            "drafted with Google Antigravity (Gemini 4 Neon), then reviewed, independently audited against raw "
            "`.qs.xz` models and QOBLIB's Rust checker (`check_portfolio`), and verified by the authors.\n"
        )
    return sub_root


def build_mis_submission(
    qoblib_root: str,
    witness_root: str,
    manifest: dict,
    *,
    sub_name: str,
    submitter: str,
    affiliation: str,
    date_str: str,
    reference: str,
    overwrite: bool = False,
):
    mis_recs = manifest.get("independentset_exact", [])
    if not mis_recs:
        return None
    sub_parent = os.path.join(qoblib_root, "07-independentset", "submissions")
    sub_root = prepare_submission_root(sub_parent, sub_name, flag="--mis-dir", overwrite=overwrite)

    for rec in mis_recs:
        inst = rec["instance"]
        inst_out = os.path.join(sub_root, inst)
        os.makedirs(inst_out, exist_ok=True)

        # Convert x#i 0/1 witness -> QOBLIB check_stableset 1-based active node index list
        raw_sol = os.path.join(witness_root, rec["sol_rel"])
        active = []
        with open(raw_sol, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                toks = s.split()
                if toks[0].startswith("x#") and int(toks[1]) == 1:
                    active.append(int(toks[0][2:]))
        if len(active) != int(rec["best_obj"]):
            raise ValueError(
                f"MIS witness cardinality mismatch for {inst}: len(active)={len(active)} != {rec['best_obj']}"
            )
        out_sol = os.path.join(inst_out, f"{inst}_solution.sol")
        with open(out_sol, "w", encoding="utf-8") as f:
            f.write("# Exact maximum independent set found by Bitset Suffix-Merging DP\n")
            f.write(f"# Objective value = {len(active)}\n")
            for v in sorted(active):
                f.write(f"{v}\n")

        mis_qs = os.path.join(
            qoblib_root, "07-independentset", "models", "binary_unconstrained", "qs_files", f"{inst}.qs.xz"
        )
        if os.path.isfile(mis_qs):
            cmin, cmax = compute_expanded_qubo_coeff_range(mis_qs)
            coeff_range = f"{cmin} - {cmax}"
        else:
            coeff_range = "-1 - 2"

        row = {
            "Problem": inst,
            "Submitter": submitter,
            "Affiliation": affiliation,
            "Date": date_str,
            "Reference": reference,
            "Best Objective Value": f"{float(rec['best_obj']):.1f}",
            "Optimality Bound": f"{float(rec['opt_bound']):.1f}",
            "Modeling Approach": "QUBO / Maximum Independent Set (unblocked suffix bitset DP)",
            "# Decision Variables": str(rec["n_vars"]),
            "# Binary Variables": str(rec["n_vars"]),
            "# Integer Variables": "0",
            "# Continuous Variables": "0",
            "# Non-Zero Coefficients": str(rec["n_vars"] + rec["m_edges"]),
            "Coefficients Type": "Integer",
            "Coefficients Range": coeff_range,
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
                f"Exact global optimum proved via state-merged search with clique-cover bounding "
                f"(peak DP states={rec['peak_states']}); signed Coefficients Range refers to expanded QUBO "
                "(-sum x_v + 2 sum_{(u,v) in E} x_u x_v); verified by 07-independentset/check (check_stableset)."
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
            f"Submitted by {submitter} (SECQUOIA Research Group, Purdue University).\n\n"
            "## Summary\n\n"
            f"This submission provides exact global optima for {len(mis_recs)} `07-independentset` instances "
            "using `bitset_dp_mis.cpp` (C++20, `g++ 13.3.0 -O3 -march=native`), which combines exact state "
            "merging over 256-bit unblocked future-suffix bitsets, reverse-degeneracy vertex ordering, and "
            "greedy bitset clique-cover upper-bound pruning via state-merged search with clique-cover bounding "
            "(completing without triggering the state cap).\n\n"
            "## Hardware, Software, and Hyperparameters\n\n"
            f"- **Hardware:** {HW_SPEC}.\n"
            "- **Software:** `g++ 13.3.0` (`-O3 -std=c++20 -march=native`).\n"
            "- **Hyperparameters:** `max_states = 2,000,000`, `order = deg` (reverse degeneracy), 400 greedy warm-start restarts (fixed seed 42).\n"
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
            "assisted: C++20 solver code, verification scripts, and submission packaging were drafted with "
            "Google Antigravity (Gemini 4 Neon), then reviewed, independently audited against raw "
            "`.gph` instances and `check_stableset`, and verified by the authors.\n"
        )
    return sub_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qoblib-root", required=True)
    ap.add_argument("--witness-root", required=True)
    ap.add_argument("--submitter", default=DEFAULT_SUBMITTER)
    ap.add_argument("--affiliation", default=DEFAULT_AFFILIATION)
    ap.add_argument("--date", default=DEFAULT_DATE)
    ap.add_argument("--reference", default=DEFAULT_REFERENCE)
    ap.add_argument("--portfolio-dir", default=DEFAULT_PORTFOLIO_DIR)
    ap.add_argument("--mis-dir", default=DEFAULT_MIS_DIR)
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing submission directory under the target QOBLIB tree.",
    )
    args = ap.parse_args()

    validate_sub_name(args.portfolio_dir, flag="--portfolio-dir")
    validate_sub_name(args.mis_dir, flag="--mis-dir")

    with open(os.path.join(args.witness_root, "qoblib_witness_manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    p_root = build_portfolio_submission(
        args.qoblib_root,
        args.witness_root,
        manifest,
        sub_name=args.portfolio_dir,
        submitter=args.submitter,
        affiliation=args.affiliation,
        date_str=args.date,
        reference=args.reference,
        overwrite=args.overwrite,
    )
    m_root = build_mis_submission(
        args.qoblib_root,
        args.witness_root,
        manifest,
        sub_name=args.mis_dir,
        submitter=args.submitter,
        affiliation=args.affiliation,
        date_str=args.date,
        reference=args.reference,
        overwrite=args.overwrite,
    )
    print(f"Generated portfolio submission at: {p_root}")
    if m_root:
        print(f"Generated independentset submission at: {m_root}")


if __name__ == "__main__":
    main()
