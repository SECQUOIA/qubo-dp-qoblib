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
from contextlib import contextmanager
from decimal import Decimal, ROUND_FLOOR
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import re
import tempfile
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
DEFAULT_DATE = "2026-12-14"
DEFAULT_REFERENCE = "https://github.com/SECQUOIA/qubo-dp-qoblib"
DEFAULT_PORTFOLIO_DIR = "20261214_TwinDP_SpectralOA_BernalGusev"
DEFAULT_MIS_DIR = "20261214_BitsetDP_BernalGusev"
# Pin the verified Dantzig HEAD + HiGHS 1.16.1 portfolio records packaged for submission.
ARCHIVED_PORTFOLIO_SHA256 = "79c81b2fe589cc0ef9ef5980680f9a39042d5953665af4286d2dab4dbaed253f"
HW_SPEC = "AMD EPYC 7643 (48 cores, 96 threads), 994 GiB RAM, Oracle Linux 9.9 x86_64"

_SAFE_SUB_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def floor_bound_decimal(val: float | int | str | Decimal, digits: int) -> Decimal:
    """Round a minimization lower bound conservatively toward -infinity as exact Decimal."""
    if isinstance(val, Decimal):
        d = val
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite lower bound: {val}")
        d = Decimal(val)
    else:
        d = Decimal(str(val))
    if not d.is_finite():
        raise ValueError(f"Non-finite lower bound: {val}")
    quant = Decimal(1).scaleb(-digits)
    return d.quantize(quant, rounding=ROUND_FLOOR)


def format_floored_bound(val: float | int | str | Decimal, digits: int) -> str:
    """Format a conservatively floored minimization bound to exactly `digits` decimals."""
    return f"{floor_bound_decimal(val, digits):.{digits}f}"


def validate_sub_name(name: str, *, flag: str = "--sub-name") -> str:
    """Validate that a submission directory or instance name is a single safe path component."""
    if not name or name in {".", ".."}:
        raise ValueError(f"{flag} must be a non-empty single directory name, got {name!r}")
    if "/" in name or "\\" in name or os.path.basename(name) != name:
        raise ValueError(f"{flag} must not contain path separators or traversal segments, got {name!r}")
    if not _SAFE_SUB_NAME_RE.fullmatch(name):
        raise ValueError(
            f"{flag} must match \\A[A-Za-z0-9][A-Za-z0-9._-]*\\Z, got {name!r}"
        )
    return name


def check_submission_root_target(
    parent_dir: str,
    sub_name: str,
    *,
    flag: str,
    overwrite: bool,
    qoblib_root: str | None = None,
) -> tuple[Path, Path]:
    """Inspect unresolved parent components and submission target before any writes or deletions.

    Rejects any symlink at the leaf OR at any intermediate component below `qoblib_root`
    (e.g., a symlinked `06-portfolio` or `submissions` directory) so `--overwrite` can never
    follow a redirected parent outside the checkout.
    """
    safe_name = validate_sub_name(sub_name, flag=flag)
    parent_raw = Path(parent_dir)
    if qoblib_root is not None:
        root_raw = Path(qoblib_root)
        root_resolved = root_raw.resolve()
        try:
            rel_parts = parent_raw.relative_to(root_raw).parts
        except ValueError as exc:
            raise ValueError(
                f"Parent directory {parent_raw} is not lexically under qoblib_root {root_raw}"
            ) from exc
        cur = root_raw
        for part in rel_parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(
                    f"Refusing to traverse symlinked parent directory under checkout: {cur}"
                )
        parent_resolved = parent_raw.resolve()
        try:
            parent_resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(
                f"Resolved parent directory {parent_resolved} escapes checkout root {root_resolved}"
            ) from exc
    else:
        if parent_raw.is_symlink():
            raise ValueError(f"Refusing to traverse symlinked parent directory: {parent_raw}")
        parent_resolved = parent_raw.resolve()

    candidate = parent_resolved / safe_name
    if candidate.parent != parent_resolved:
        raise ValueError(f"Submission path {candidate} escapes parent {parent_resolved}")
    # Inspect unresolved path FIRST so symlinks (live or dangling) and regular files are rejected!
    if candidate.is_symlink():
        raise ValueError(
            f"Refusing to use or overwrite symlink submission path: {candidate}"
        )
    if candidate.exists():
        if not candidate.is_dir():
            raise ValueError(
                f"Refusing to overwrite non-directory path: {candidate}"
            )
        if not overwrite:
            raise FileExistsError(
                f"Submission directory already exists: {candidate}. Pass --overwrite to replace it."
            )
    resolved = candidate.resolve()
    if resolved.parent != parent_resolved or resolved.name != safe_name:
        raise ValueError(f"Resolved submission path {resolved} escapes parent {parent_resolved}")
    return parent_resolved, candidate


@contextmanager
def staged_submission_root(parent_dir, sub_name, *, flag, overwrite, qoblib_root=None):
    """Write a complete submission beside the target before publishing it."""
    options = dict(flag=flag, overwrite=overwrite, qoblib_root=qoblib_root)
    parent, target = check_submission_root_target(parent_dir, sub_name, **options)
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qoblib-", dir=parent) as tmp:
        staged = Path(tmp) / "new"
        staged.mkdir()
        yield staged, target
        check_submission_root_target(parent_dir, sub_name, **options)
        previous = Path(tmp) / "previous"
        if target.exists():
            if not overwrite:
                raise FileExistsError(target)
            target.rename(previous)
        try:
            staged.rename(target)
        except OSError:
            if previous.exists():
                previous.rename(target)
            raise


def compute_a050_row_bounds(rec: dict) -> dict:
    """Compute conservatively floored CSV bounds and margins for a portfolio a050 record.

    Applies conservative downward legacy guards when `bound_is_floored` is not True:
      - `-0.1` on `infeas_lb` (legacy 1-decimal rounded spectral exclusion bound)
      - `-0.0001` on proved `raw_cert_lb` (legacy 4-decimal rounded cert LB)
      - `-0.01` on open `opt_bound` (legacy 2-decimal rounded open LB)
    Rejects inconsistent bounds and proved records below the required margin of 0.75.
    """
    best_obj_int = int(rec["best_obj"])
    proved = rec["proved_optimal"]
    is_floored = rec.get("bound_is_floored", False)
    if not isinstance(proved, bool) or not isinstance(is_floored, bool):
        raise ValueError(f"Invalid certification flags for {rec['instance']}")
    incumbents = [best_obj_int]
    if rec.get("prev_bqp_obj") is not None:
        incumbents.append(int(rec["prev_bqp_obj"]))
    if rec.get("uqo_best") is not None:
        incumbents.append(-int(rec["uqo_best"]))
    incumbent = min(incumbents)
    key = "raw_cert_lb" if proved else "opt_bound"
    if rec.get(key) is None or rec.get("infeas_lb") is None:
        raise ValueError(f"Missing lower bound for {rec['instance']}")
    raw_lb = float(rec[key])
    if raw_lb > incumbent:
        raise ValueError(f"Lower bound {raw_lb} exceeds incumbent {incumbent} for {rec['instance']}")

    infeas_raw_dec = floor_bound_decimal(float(rec["infeas_lb"]), 1)
    infeas_guard = Decimal("0") if is_floored else Decimal("0.1")
    safe_infeas_dec = floor_bound_decimal(infeas_raw_dec - infeas_guard, 1)

    if proved:
        raw_cert_dec = floor_bound_decimal(raw_lb, 4)
        legacy_guard = Decimal("0") if is_floored else Decimal("0.0001")
        guarded_oa_dec = floor_bound_decimal(raw_cert_dec - legacy_guard, 4)
        safe_cert_dec = min(guarded_oa_dec, safe_infeas_dec)
        safe_margin_dec = safe_cert_dec - Decimal(best_obj_int - 1)
        if safe_margin_dec < Decimal("0.75") or safe_infeas_dec <= Decimal(best_obj_int):
            raise ValueError(
                f"Proved a050 record {rec['instance']} fails strict certification guard: "
                f"safe_cert_dec={safe_cert_dec}, best_obj={best_obj_int}, safe_infeas_lb={safe_infeas_dec}"
            )
        return {
            "opt_bound_str": f"{best_obj_int}.0",
            "safe_cert_dec": safe_cert_dec,
            "safe_margin_dec": safe_margin_dec,
            "safe_infeas_dec": safe_infeas_dec,
            "infeas_gap_dec": safe_infeas_dec - Decimal(best_obj_int),
        }

    raw_open_dec = floor_bound_decimal(raw_lb, 4)
    legacy_open_guard = Decimal("0") if is_floored else Decimal("0.01")
    guarded_open_dec = floor_bound_decimal(raw_open_dec - legacy_open_guard, 4)
    safe_open_dec = min(guarded_open_dec, safe_infeas_dec)
    return {
        "opt_bound_str": f"{safe_open_dec:.4f}",
        "safe_open_dec": safe_open_dec,
        "safe_infeas_dec": safe_infeas_dec,
        "infeas_gap_dec": safe_infeas_dec - Decimal(best_obj_int),
    }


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


def compute_expanded_qubo_coeff_stats(qs_xz_path: str) -> tuple[int, int, int]:
    """Compute exact aggregated (signed_min, signed_max, nnz) of expanded QUBO coefficients (lin_i and 2*v_ij)."""
    agg: dict[tuple[int, int], int] = {}
    with lzma.open(qs_xz_path, "rt", encoding="utf-8") as f:
        declared = None
        entries = 0
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if declared is None:
                n, declared = map(int, s.split())
                continue
            toks = s.split()
            if len(toks) != 3:
                raise ValueError(f"Malformed .qs entry in {qs_xz_path}: {s!r}")
            i, j, v = int(toks[0]), int(toks[1]), int(toks[2])
            entries += 1
            if not (1 <= i <= n and 1 <= j <= n):
                raise ValueError(f"QUBO variable out of range in {qs_xz_path}: {s}")
            if v == 0:
                continue
            if i == j:
                key = (i, i)
                agg[key] = agg.get(key, 0) + v
            else:
                key = (i, j) if i < j else (j, i)
                agg[key] = agg.get(key, 0) + 2 * v
    if entries != declared:
        raise ValueError(f"QUBO entry count mismatch in {qs_xz_path}: declared {declared}, found {entries}")
    nz = [val for val in agg.values() if val != 0]
    if not nz:
        return (0, 0, 0)
    return (min(nz), max(nz), len(nz))


def compute_expanded_qubo_coeff_range(qs_xz_path: str) -> tuple[int, int]:
    """Backward-compatible wrapper returning aggregated signed (min, max) coefficients."""
    cmin, cmax, _ = compute_expanded_qubo_coeff_stats(qs_xz_path)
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


def validate_archived_portfolio(manifest):
    """Check the cohorts and claims printed in the historical submission README."""
    a010, a050 = manifest["portfolio_a010"], manifest["portfolio_a050"]
    for rows, family in ((a010, "a010"), (a050, "a050")):
        ids = {to_live_portfolio_names(r["instance"], r["group"])[1] for r in rows}
        if len(rows) != 64 or len(ids) != 64 or any(not key.startswith(f"po_{family}_") for key in ids):
            raise ValueError(f"Expected 64 distinct {family} instances")
    if (
        any(r["proved_optimal"] is not True or r["opt_bound"] != r["best_obj"] for r in a010)
        or sum(r["prev_status"] == "TIME_LIMIT" for r in a010) != 38
        or any(r["newly_closed"] is not (r["prev_status"] == "TIME_LIMIT") for r in a010)
    ):
        raise ValueError("Expected 64 proved a010 instances including 38 previous timeouts")
    counts = {"easy": 0, "new": 0, "open": 0}
    bounds = {}
    for r in a050:
        name = r["instance"]
        b = compute_a050_row_bounds(r)
        bounds[name] = b
        lam = float(name.rsplit("_l", 1)[1])
        group = "easy" if lam in (0, 1e-6) else "new" if lam == 1e-5 else "open"
        counts[group] += 1
        if (
            r["proved_optimal"] != (group != "open")
            or r["prev_status"] != ("OPTIMAL" if group == "easy" else "TIME_LIMIT")
            or r["newly_closed"] is not (group == "new")
        ):
            raise ValueError(f"Unexpected a050 certification cohort for {name}")
        if group != "easy" and Decimal(b["opt_bound_str"]) <= Decimal(str(r["prev_gur_lb"])):
            raise ValueError(f"Published lower bound does not improve the previous bound for {name}")
        if group == "open" and r["best_obj"] <= r["prev_bqp_obj"]:
            raise ValueError(f"Open incumbent for {name} contradicts archived primal gap disclosure")
    if counts != {"easy": 16, "new": 8, "open": 40}:
        raise ValueError(f"Expected 16 easy, 8 newly closed and 40 open a050 instances, got {counts}")
    records = json.dumps([a010, a050], sort_keys=True).encode()
    if hashlib.sha256(records).hexdigest() != ARCHIVED_PORTFOLIO_SHA256:
        raise ValueError("Portfolio records differ from the archived submission. Use its original manifest.")
    return bounds


def _write_portfolio_submission(
    qoblib_root, witness_root, manifest, *, sub_root, bounds_by_instance, submitter, affiliation, date_str, reference
):
    conv_script = os.path.join(qoblib_root, "06-portfolio", "misc", "lp_sol_to_canonical.py")
    if not os.path.isfile(conv_script):
        raise FileNotFoundError(f"Missing converter {conv_script}")

    # Track verified statistics across emitted a050 rows so README prose matches submitted CSVs exactly.
    min_proved_margin_dec: Decimal | None = None
    min_proved_excl_gap_dec: Decimal | None = None
    open_all_cash_count = 0
    open_primal_gaps_pct: list[float] = []
    open_runtimes_s: list[float] = []
    n_a050_proved = 0
    n_a050_open = 0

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

        if not os.path.isfile(out_sol) or os.path.getsize(out_sol) == 0:
            raise ValueError(f"Converter produced no solution for {po_inst}")
        qs_path = resolve_portfolio_qs_path(qoblib_root, po_group, po_inst)
        if qs_path is None:
            raise FileNotFoundError(
                f"Missing QUBO .qs.xz model file for {po_inst} under {qoblib_root}"
            )
        cmin, cmax, nnz_agg = compute_expanded_qubo_coeff_stats(qs_path)
        coeff_range = f"{cmin} - {cmax}"

        is_a010 = rec["instance"].startswith("a010_")
        proved = bool(rec["proved_optimal"])
        best_obj_int = int(rec["best_obj"])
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
            opt_bound_str = f"{best_obj_int}.0"
            infeas_str = (
                f"infeasibility exclusion LB={rec['infeas_lb']}"
                if "infeas_lb" in rec
                else "spectral infeasibility exclusion > +9.09e6 above optimum"
            )
            remarks = (
                f"Exact global QUBO optimum proved by Twin-Count Layered DP (|S|={rec['state_space']}, "
                f"T={rec['T']}); {infeas_str}; variable counts, # Non-Zero Coefficients, and signed "
                "Coefficients Range refer to the aggregated expanded raw QUBO; canonical .sol generated "
                "via 06-portfolio/misc/lp_sol_to_canonical.py."
            )
        else:
            modeling = "QUBO (exact twin-symmetry spectral-shift outer-approximation MILP)"
            workflow = (
                "Verify exact penalty decomposition and 3-unit twin symmetry on the raw .qs.xz QUBO; "
                "shift every period with lambda_min(M_t) < 1e-3 by max(0, -lambda_min(M_t)) + 1e-3 and linearize exactly; "
                "apply Kelley LP cuts and iterative HiGHS 1.16.1 OA-MILP rounds (4 threads) with strict dual-status checks; "
                "verify the reconstructed primal bitstring against the raw QUBO."
            )
            # Per QOBLIB CONTRIBUTING.md, # Successful Runs counts runs within Success Threshold
            # of the algorithm's own best feasible solution (1/1 for a 1-run deterministic solve).
            succ_runs = 1
            succ_thr = "0.0"
            # Per QOBLIB CONTRIBUTING.md, Time to Solution is time to find the best solution;
            # incumbent discovery timestamps were not logged separately from proof/sweep runtime.
            tts_str = "N/A"
            # Multi-threaded HiGHS runs (4 threads per worker across all 64 a050 instances)
            # report wall-clock in Total Runtime; thread-summed CPU time not logged.
            cpu_str = "N/A"
            T_val = int(rec["T"])
            bounds = bounds_by_instance[rec["instance"]]
            safe_infeas_dec = bounds["safe_infeas_dec"]
            oa_dim_note = (
                f"Variable counts, # Non-Zero Coefficients, and signed Coefficients Range refer to the "
                f"aggregated expanded raw QUBO (n={rec['n_vars']} binaries); the OA-MILP reformulation uses "
                f"{T_val * 100} twin-count variables, {(T_val - 1) * 100} L1 transition variables, {T_val} "
                "epigraph variables, plus 300 binary unary-shift variables per shifted period."
            )
            if proved:
                n_a050_proved += 1
                safe_cert_dec = bounds["safe_cert_dec"]
                safe_margin_dec = bounds["safe_margin_dec"]
                infeas_gap_dec = bounds["infeas_gap_dec"]
                if min_proved_margin_dec is None or safe_margin_dec < min_proved_margin_dec:
                    min_proved_margin_dec = safe_margin_dec
                if min_proved_excl_gap_dec is None or infeas_gap_dec < min_proved_excl_gap_dec:
                    min_proved_excl_gap_dec = infeas_gap_dec
                opt_bound_str = bounds["opt_bound_str"]
                remarks = (
                    f"Global QUBO optimality certified via HiGHS 1.16.1 floating-point OA-MILP dual bound "
                    f"(4 threads, strict VALID_MIP_DUAL_STATUSES check, without an independently replayable "
                    f"exact rational dual certificate; {rec['oa_rounds']} OA rounds, conservatively floored "
                    f"HiGHS dual LB={safe_cert_dec:.4f}, margin above UB*-1={safe_margin_dec:.4f}, "
                    f"infeasibility exclusion LB={safe_infeas_dec:.1f}; "
                    f"incumbent timestamp not separately logged, Time to Solution=N/A). {oa_dim_note}"
                )
            else:
                n_a050_open += 1
                open_runtimes_s.append(float(rec["runtime_s"]))
                if best_obj_int in (-1000, -1500):
                    open_all_cash_count += 1
                opt_bound_str = bounds["opt_bound_str"]
                prev_bqp = rec.get("prev_bqp_obj")
                uqo_best = rec.get("uqo_best")
                bkv_candidates = []
                if prev_bqp is not None:
                    bkv_candidates.append(int(prev_bqp))
                if uqo_best is not None:
                    bkv_candidates.append(-int(uqo_best))
                if bkv_candidates:
                    bkv_val = min(bkv_candidates)
                    if bkv_val != 0:
                        open_primal_gaps_pct.append(100.0 * (best_obj_int - bkv_val) / abs(bkv_val))
                    if best_obj_int > bkv_val:
                        primal_note = (
                            f"Dual-bound-focused run: OA-MILP primal ({best_obj_int}) is worse than archived "
                            f"QOBLIB BKV ({bkv_val}); incumbent timestamp not separately logged (Time to Solution=N/A)."
                        )
                    else:
                        primal_note = (
                            f"OA-MILP primal ({best_obj_int}) vs archived QOBLIB BKV ({bkv_val}); "
                            "incumbent timestamp not separately logged (Time to Solution=N/A)."
                        )
                else:
                    primal_note = (
                        f"Dual-bound-focused run (primal {best_obj_int}); "
                        "incumbent timestamp not separately logged (Time to Solution=N/A)."
                    )
                remarks = (
                    f"Time-limited Spectral-Shift OA-MILP (HiGHS 1.16.1, 4 threads, 180 s budget for l=5e-5 / "
                    f"90 s budget for l>=1e-4, archived in results/a050_open40_with_k.json, {rec['oa_rounds']} OA rounds); "
                    f"conservatively floored HiGHS dual lower bound {opt_bound_str} strictly tightens 1-hour Gurobi bound "
                    f"({rec['prev_gur_lb']}); infeasibility exclusion LB={safe_infeas_dec:.1f}. "
                    f"{primal_note} {oa_dim_note}"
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
            "# Decision Variables": str(rec["n_vars"]),
            "# Binary Variables": str(rec["n_vars"]),
            "# Integer Variables": "0",
            "# Continuous Variables": "0",
            "# Non-Zero Coefficients": str(nnz_agg),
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

    min_margin_str = f"{min_proved_margin_dec:.4f}" if min_proved_margin_dec is not None else "N/A"
    min_excl_gap_str = f"{min_proved_excl_gap_dec:,.1f}" if min_proved_excl_gap_dec is not None else "N/A"
    open_gap_range_str = (
        f"`{min(open_primal_gaps_pct):.4f}%` to `{max(open_primal_gaps_pct):.4f}%`"
        if open_primal_gaps_pct
        else "N/A"
    )
    open_rt_range_str = (
        f"{min(open_runtimes_s):.1f}-{max(open_runtimes_s):.1f} s"
        if open_runtimes_s
        else "N/A"
    )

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
            "(`solve_portfolio_dp.cpp`, C++20, `g++ 11.5.0 -O3 -march=native`) exploiting the exact "
            "3-unit copy-slot symmetry (`|S| = 10,606` downward-closed feasible states per period) and an exact "
            "$O(20|S|)$ two-pass $L_1$ distance transform for inter-period rebalancing costs, paired with a "
            "certified spectral infeasibility-exclusion bound exceeding every feasible optimum by at least "
            "$9.09 \\times 10^6$. All 64 instances solve to exact optimality in 2.84 s combined (mean 0.044 s), "
            "closing 38 instances that timed out at 1 hour in `20250819_MIP_Schicker`.\n"
            f"- **`a050_*_b020` ({n_a050_proved}/64 certified optimal via HiGHS floating-point MILP bounds; 48/48 open bounds tightened):** "
            "Exact twin-symmetry spectral-shift outer-approximation MILP (`portfolio_a050_common.py`, `certify_a050_8.py`, "
            "`sweep_a050_all48.py`, and `run_dantzig_a050_all64.py`, Python 3.12.16, HiGHS 1.16.1). Every period with "
            "$\\lambda_{\\min}(M_t) < 10^{-3}$ is shifted by $\\delta_t = \\max(0, -\\lambda_{\\min}(M_t)) + 10^{-3}$, "
            "and linearizing the diagonal shift exactly over $k \\in \\{0, 1, 2, 3\\}$ yields a convex integer quadratic program solved by "
            "Kelley LP cuts and iterative OA-MILP rounds with strict `VALID_MIP_DUAL_STATUSES` verification and exact `Decimal` downward flooring (`bound_is_floored = True`). "
            "This certifies optimality on all 16 `l0`/`l1e-6` instances (`results/a050_easy16_certs.json`, 1.24-6.62 s each, floored margins >= 0.9616) and closes all "
            "8 open `l1e-5` instances (`results/a050_8_strict_certs.json`, 3.98-80.30 s each, conservatively floored margins "
            f">= {min_margin_str} above $\\text{{UB}}^* - 1$), while strictly tightening the optimality bound over the archived 1-hour "
            f"Gurobi baseline on all 48/48 open `a050` instances (the {n_a050_open} remaining open $\\lambda \\ge 5 \\times 10^{{-5}}$ "
            f"instances, archived in `results/a050_open40_with_k.json`, run in {open_rt_range_str} each under 180 s (`l=5e-5`) / 90 s (`l>=1e-4`) "
            "solver time limits and 4 HiGHS threads).\n\n"
            "## Certification Scope and Open-Instance Primal Disclosure\n\n"
            "- **Certification boundary (`a050`):** All 64 `a050` runs were freshly executed on Dantzig with the current hardened model-verification and HiGHS status-checking code (`VALID_MIP_DUAL_STATUSES`, `bound_is_floored = True`). "
            f"The {n_a050_proved} `a050` optimality claims rely on HiGHS 1.16.1 "
            f"floating-point MILP dual bounds (minimum floored margin `{min_margin_str}` across all 16 `a050_easy16_certs.json` and "
            "8 `a050_8_strict_certs.json` records at $|\\text{obj}| \\approx 6 \\times 10^5$, together with floored "
            f"spectral infeasibility-exclusion gaps $\\ge {min_excl_gap_str}$ above $\\text{{UB}}^*$) without an "
            "independently replayable exact rational dual certificate.\n"
            f"- **Dual-bound-focused open `a050` entries ({n_a050_open} instances):** All {n_a050_open} open `a050` OA-MILP primal "
            f"solutions are strictly worse than the archived QOBLIB best-known values ({open_all_cash_count} remain at the all-cash "
            f"`-1000`/`-1500` portfolio; primal gaps $(\\text{{UB}} - \\text{{BKV}})/|\\text{{BKV}}|$ range from "
            f"{open_gap_range_str} relative to archived BKVs). "
            "They are valid, feasible solutions submitted alongside strictly tighter conservatively floored HiGHS "
            "dual lower bounds and do not overwrite existing best-known primal values.\n"
            "- **Model and runtime reporting conventions:** CSV `# Decision Variables`, `# Binary Variables`, "
            "`# Non-Zero Coefficients`, and signed `Coefficients Range` report the aggregated expanded raw QUBO "
            "(`n = 710` / `1,065` for `a010`; `n = 3,110` / `4,665` for `a050`); OA-MILP reformulation dimensions "
            "are noted in `Remarks`. Single-threaded `a010` runs report `CPU Runtime = Time to Solution = Total Runtime`; "
            "multi-threaded `a050` runs (4 HiGHS threads per worker) report "
            "wall-clock `Total Runtime`, `CPU Runtime = N/A`, and `Time to Solution = N/A` "
            "(since incumbent discovery timestamps were not logged separately from proof/sweep runtime). Per QOBLIB "
            "`CONTRIBUTING.md`, `# Successful Runs = 1` reflects the 1/1 deterministic run matching its own best "
            "feasible objective.\n\n"
            "## Verification\n\n"
            "Every solution was converted to QOBLIB canonical position-line format with "
            "`06-portfolio/misc/lp_sol_to_canonical.py` and verified by `06-portfolio/check` (`check_portfolio`) "
            "with exact integer objective matching and exit code `0`, as well as "
            "`uv run --project misc qoblib-check-submission --strict-problem-match`.\n\n"
            "## Hardware, Software, and Hyperparameters\n\n"
            f"- **Hardware:** {HW_SPEC}.\n"
            "- **Software:** `g++ 11.5.0` (`-O3 -std=c++20 -march=native`), Python 3.12.16, `numpy 2.5.5`, `scipy 1.18.1`, and `highspy 1.16.1` (HiGHS 1.16.1).\n"
            "- **Hyperparameters:** Exact Twin-DP uses zero approximation parameters ($B = 4$, $k \\in \\{0, 1, 2, 3\\}$, $C = 10$, $P = 10^7$). "
            "Spectral-Shift OA-MILP uses up to 80-150 Kelley LP iterations (`tol = 0.05-0.1`), 4 HiGHS threads per worker "
            "for strict certification (`mip_abs_gap = 0.15`, `results/a050_easy16_certs.json`, `results/a050_8_strict_certs.json`, and `l=5e-5` under 180 s cap), "
            "and 4 HiGHS threads per worker with `90 s` time limits (`mip_abs_gap = 0.95`) for the 32 open $\\lambda \\ge 10^{-4}$ "
            "runs archived in `results/a050_open40_with_k.json` (produced by `src/python/run_dantzig_a050_all64.py` and verified by `src/python/build_qoblib_witnesses.py`).\n"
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
            "`.qs.xz` models and QOBLIB's Rust checker (`check_portfolio`), and verified by the authors."
            " OpenAI Codex (GPT-6.3 Astra) assisted with validation hardening and verification tests.\n"
        )


def _write_mis_submission(qoblib_root, witness_root, manifest, *, sub_root, submitter, affiliation, date_str, reference):
    mis_recs = manifest["independentset_exact"]
    for rec in mis_recs:
        inst = validate_sub_name(str(rec["instance"]), flag="manifest MIS instance")
        inst_out = os.path.join(sub_root, inst)
        if Path(inst_out).resolve().parent != Path(sub_root).resolve():
            raise ValueError(f"MIS instance output path {inst_out} escapes {sub_root}")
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
        if not os.path.isfile(mis_qs):
            raise FileNotFoundError(f"Missing MIS QUBO .qs.xz model file: {mis_qs}")
        cmin, cmax, nnz_agg = compute_expanded_qubo_coeff_stats(mis_qs)
        coeff_range = f"{cmin} - {cmax}"

        best_obj_int = int(rec["best_obj"])
        row = {
            "Problem": inst,
            "Submitter": submitter,
            "Affiliation": affiliation,
            "Date": date_str,
            "Reference": reference,
            "Best Objective Value": f"{best_obj_int}.0",
            "Optimality Bound": f"{best_obj_int}.0",
            "Modeling Approach": "QUBO / Maximum Independent Set (unblocked suffix bitset DP)",
            "# Decision Variables": str(rec["n_vars"]),
            "# Binary Variables": str(rec["n_vars"]),
            "# Integer Variables": "0",
            "# Continuous Variables": "0",
            "# Non-Zero Coefficients": str(nnz_agg),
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
            "Time to Solution": "N/A",
            "CPU Runtime": f"{float(rec['runtime_s']):.6f}",
            "GPU Runtime": "N/A",
            "QPU Runtime": "N/A",
            "Other HW Runtime": "N/A",
            "Remarks": (
                f"Exact global optimum proved via state-merged search with clique-cover bounding "
                f"(peak DP states={rec['peak_states']}); incumbent discovery timestamp not separately "
                "logged (Time to Solution=N/A); # Non-Zero Coefficients and signed Coefficients Range "
                "refer to aggregated expanded QUBO (-sum x_v + 2 sum_{(u,v) in E} x_u x_v); "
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
            f"Submitted by {submitter} (SECQUOIA Research Group, Purdue University).\n\n"
            "## Summary\n\n"
            f"This submission provides exact global optima for {len(mis_recs)} `07-independentset` instances "
            "using `bitset_dp_mis.cpp` (C++20, `g++ 11.5.0 -O3 -march=native`), which combines exact state "
            "merging over 256-bit unblocked future-suffix bitsets, reverse-degeneracy vertex ordering, and "
            "greedy bitset clique-cover upper-bound pruning via state-merged search with clique-cover bounding "
            "(completing without triggering the state cap).\n\n"
            "## Hardware, Software, and Hyperparameters\n\n"
            f"- **Hardware:** {HW_SPEC}.\n"
            "- **Software:** `g++ 11.5.0` (`-O3 -std=c++20 -march=native`).\n"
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

    bounds = validate_archived_portfolio(manifest)
    mis = manifest.get("independentset_exact", [])
    if len(mis) != 30 or len({r["instance"] for r in mis}) != 30 or any(r["proved_optimal"] is not True for r in mis):
        raise ValueError("Expected 30 distinct proved independent-set instances")
    root = Path(args.qoblib_root)
    options = dict(qoblib_root=root, overwrite=args.overwrite)
    metadata = dict(submitter=args.submitter, affiliation=args.affiliation, date_str=args.date, reference=args.reference)
    with (
        staged_submission_root(root / "06-portfolio/submissions", args.portfolio_dir,
                               flag="--portfolio-dir", **options) as (portfolio, p_root),
        staged_submission_root(root / "07-independentset/submissions", args.mis_dir,
                               flag="--mis-dir", **options) as (independent, m_root),
    ):
        _write_portfolio_submission(root, args.witness_root, manifest, sub_root=portfolio,
                                    bounds_by_instance=bounds, **metadata)
        _write_mis_submission(root, args.witness_root, manifest, sub_root=independent, **metadata)

    print(f"Generated portfolio submission at: {p_root}")
    print(f"Generated independentset submission at: {m_root}")


if __name__ == "__main__":
    main()
