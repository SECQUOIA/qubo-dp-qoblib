#!/usr/bin/env python3
"""
Complete verification & statistical analysis of the 3,975-instance QUBOLib + QOBLIB
Raw vs. Strong vs. Weak DP sweep + 11-instance OpenMP open-QPLIB exact proofs.
"""
import argparse
import csv
from fractions import Fraction
import glob
import gzip
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict

REPO_ROOT = Path(__file__).resolve().parents[2]
OPTIMAL_STATUSES = frozenset({
    "OPTIMAL_EMPTY", "OPTIMAL_TRIVIAL", "OPTIMAL_PREPROCESSED", "OPTIMAL_EXACT_VE",
    "OPTIMAL_DENSE_FDP", "OPTIMAL_PRUNED_DP",
})
COMPLETED_STATUSES = OPTIMAL_STATUSES | {"SKIPPED_WIDTH", "BOUND_ONLY", "TIME_LIMIT", "MEM_LIMIT", "NUMERICAL"}

def sgm(vals, shift=0.01):
    if not vals:
        return None
    return math.exp(sum(math.log(max(0.0, v) + shift) for v in vals) / len(vals)) - shift

def _has_opt_status(m):
    return m.get("status") in OPTIMAL_STATUSES

def _is_strict_exact_flags(m):
    return _has_opt_status(m) and m.get("residual_exact") is True and m.get("exact_int") is True

def parse_exact_rational(val_str):
    if val_str is None:
        return None
    s = str(val_str).strip()
    if not s:
        return None
    try:
        if "//" in s:
            num, den = s.split("//", 1)
            return Fraction(int(num.strip()), int(den.strip()))
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def is_worker_error_record(r):
    if not isinstance(r, dict):
        return True
    if str(r.get("status", "")).startswith("ERROR"):
        return True
    for k in ("raw", "strong", "weak"):
        mode = r.get(k)
        status = mode.get("status") if isinstance(mode, dict) else None
        if not isinstance(status, str) or (status not in COMPLETED_STATUSES and not status.startswith("VERIFY_FAILED")):
            return True
    return False


def ingest_sweep_records(records_iter):
    """Deduplicate sweep records by instance_id while separating ERROR_WORKER rows.

    Returns (completed_recs_by_id, worker_errors_by_id). A completed record always
    supersedes an earlier ERROR_WORKER row for the same instance_id.
    """
    completed = {}
    worker_errors = {}
    for o in records_iter:
        if not isinstance(o, dict) or type(o.get("instance_id")) is not int:
            continue
        iid = o["instance_id"]
        if is_worker_error_record(o):
            if iid not in completed:
                worker_errors[iid] = o
        else:
            completed[iid] = o
            worker_errors.pop(iid, None)
    return completed, worker_errors


def is_mode_verify_failed(m):
    if str(m.get("status", "")).startswith("VERIFY_FAILED"):
        return True
    for key in ("obj_verified", "obj_dp", "verify_diff", "verify_diff_exact"):
        value = m.get(key)
        if value is not None and (type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max):
            return True
    if any(key in m and type(m[key]) is not bool for key in ("exact_int", "residual_exact")):
        return True
    v_exact_str = m.get("verify_diff_exact_str")
    if v_exact_str is not None:
        frac = parse_exact_rational(v_exact_str)
        if frac is None or frac < 0 or (_is_strict_exact_flags(m) and frac != 0):
            return True
    obj_exact_str = m.get("obj_verified_str")
    if obj_exact_str is not None and parse_exact_rational(obj_exact_str) is None:
        return True
    v_exact = m.get("verify_diff_exact")
    if v_exact is not None and (v_exact < 0 or (_is_strict_exact_flags(m) and v_exact != 0)):
        return True
    obj = m.get("obj_verified")
    if obj is None:
        return m.get("verify_diff") is not None or m.get("obj_dp") is not None
    tol = 1e-5 * max(1.0, abs(obj))
    if m.get("verify_diff") is not None and not 0 <= m["verify_diff"] <= tol:
        return True
    if m.get("obj_dp") is not None and abs(obj - m["obj_dp"]) > tol:
        return True
    return False


def is_complete_mode(m):
    """Only verified candidates and genuine width skips may be reused on resume."""
    if m["status"] not in COMPLETED_STATUSES or is_mode_verify_failed(m):
        return False
    if m["status"] == "SKIPPED_WIDTH" and m.get("obj_verified") is None:
        return True
    if m["status"] == "NUMERICAL" and (m.get("lb") is not None or m.get("lb_dp") is not None):
        return False
    return all(m.get(k) is not None for k in ("obj_verified", "obj_dp", "verify_diff"))


def is_opt(m):
    return _has_opt_status(m) and not is_mode_verify_failed(m)


def is_strict_exact_opt(m):
    return _is_strict_exact_flags(m) and not is_mode_verify_failed(m)

def check_record_cross_mode_consistency(r):
    """Return (exact_mismatch_vals_or_None, non_exact_diff_tuple_or_None).

    Always compares available exact Rational (Fraction) values whenever at least
    two strict-exact modes supply `obj_verified_str`, independently of any legacy
    strict-exact mode lacking `obj_verified_str`, and independently checks all-mode
    consistency when any non-exact mode is present.
    """
    exact_vals = {}
    exact_fracs = {}
    all_vals = {}
    for mode in ("raw", "strong", "weak"):
        m = r[mode]
        if is_opt(m) and m["obj_verified"] is not None:
            all_vals[mode] = m["obj_verified"]
            if is_strict_exact_opt(m):
                exact_vals[mode] = m["obj_verified"]
                fr = parse_exact_rational(m.get("obj_verified_str"))
                if fr is not None:
                    exact_fracs[mode] = fr

    exact_mismatch = None
    rounded_diff = None
    if len(exact_fracs) >= 2 and len(set(exact_fracs.values())) > 1:
        exact_mismatch = {k: str(v) for k, v in exact_fracs.items()}
    elif len(exact_vals) >= 2:
        vs = list(exact_vals.values())
        if max(vs) - min(vs) > 1e-6 * max(1.0, max(abs(x) for x in vs)):
            exact_mismatch = exact_vals
    if len(all_vals) >= 2 and len(exact_vals) < len(all_vals):
        vs = list(all_vals.values())
        if max(vs) - min(vs) > 1e-5 * max(1.0, max(abs(x) for x in vs)):
            rounded_diff = (
                all_vals,
                {k: (r[k].get("exact_int"), r[k].get("residual_exact")) for k in all_vals},
            )
    return exact_mismatch, rounded_diff


def launcher_shards(run_dir: Path):
    """Only the numbered files created by the sweep launcher."""
    return sorted(p for p in run_dir.iterdir()
                  if re.fullmatch(r"shard_[0-9]{2,}(?:\.jsonl|\.log|_ids\.txt)", p.name) and p.is_file())


def load_raw_sweep_records(sweep_input: str) -> list[dict]:
    p = Path(sweep_input)
    raw_loaded: list[dict] = []
    if p.is_file():
        files = [p]
    elif (p / "sweep_run_config.json").is_file() or (p / "preserved_completed.jsonl").is_file():
        files = [fp for fp in launcher_shards(p) if fp.suffix == ".jsonl"]
        preserved = p / "preserved_completed.jsonl"
        if preserved.is_file():
            files.insert(0, preserved)
    elif p.is_dir():
        jl_files = sorted(p.glob("*.jsonl"))
        gz_files = sorted(p.glob("*.jsonl.gz"))
        if gz_files and (jl_files or len(gz_files) > 1):
            raise ValueError("Ambiguous sweep directory. Select one .jsonl.gz archive explicitly.")
        files = jl_files or gz_files
    else:
        raise FileNotFoundError(f"Sweep input path not found: {sweep_input}")
    for fp in files:
        opener = gzip.open if fp.name.endswith(".gz") else open
        with opener(fp, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    raw_loaded.append(json.loads(s))
                except Exception:
                    pass
    return raw_loaded


def is_complete_record(row):
    return (not is_worker_error_record(row)
            and type(row.get("instance_id")) is int
            and all(is_complete_mode(row[k]) for k in ("raw", "strong", "weak")))


def load_sweep_records(sweep_input: str) -> dict[int, dict]:
    """Keep only validated records for export, before deduplicating retries."""
    return {row["instance_id"]: row for row in load_raw_sweep_records(sweep_input)
            if is_complete_record(row)}


def main():
    ap = argparse.ArgumentParser(description="Verify and analyze the 3,975-instance QUBOLib + QOBLIB DP sweep.")
    ap.add_argument("--sweep-input", default=os.environ.get("QUBOLIB_SWEEP_INPUT", str(REPO_ROOT / "results" / "qubolib_dp_sweep_raw.jsonl.gz")), help="Path to raw sweep .jsonl.gz archive or directory of shard *.jsonl files")
    ap.add_argument("--cohort-tsv", default=os.environ.get("QUBOLIB_COHORT_TSV", str(REPO_ROOT / "results" / "qubolib_dp_sweep_cohort_ids.tsv")), help="Path to cohort_ids.tsv manifest")
    ap.add_argument("--census-tsv", default=os.environ.get("QUBOLIB_CENSUS_TSV"), help="Optional census_all_9294.tsv (uses cohort_tsv + index.db if omitted)")
    ap.add_argument("--db-path", default=os.environ.get("QUBOLIB_INDEX_DB"), required=not bool(os.environ.get("QUBOLIB_INDEX_DB")), help="Path to QUBOLib index.db (or set QUBOLIB_INDEX_DB)")
    ap.add_argument("--qplib-open11", default=os.environ.get("QPLIB11_JSONL", str(REPO_ROOT / "results" / "qplib_open11_exact_openmp.jsonl")), help="Path to qplib_open11_exact_openmp.jsonl")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "build" / "qubolib_dp_study_summary.json"), help="Output path for summary JSON")
    args = ap.parse_args()

    # Load QUBOLib index.db optimality, best known values, and instance names
    con = sqlite3.connect(args.db_path)
    sol_info = {}
    inst_names = {}
    for iid, sense, nm in con.execute("SELECT instance, sense, name FROM Instances"):
        sol_info[iid] = {"sense": sense, "proven_opt": False, "best_val": None, "opt_val": None}
        inst_names[iid] = nm
    for iid, val, opt in con.execute("SELECT instance, value, optimal FROM Solutions WHERE value IS NOT NULL"):
        si = sol_info[iid]
        if opt == 1:
            si["proven_opt"] = True
            si["opt_val"] = val
        if si["best_val"] is None:
            si["best_val"] = val
        else:
            if si["sense"] == "min":
                if val < si["best_val"]: si["best_val"] = val
            else:
                if val > si["best_val"]: si["best_val"] = val
    for iid, qval, popt in con.execute("SELECT instance, qubo_value, proven_optimal FROM SolutionRecords WHERE qubo_value IS NOT NULL"):
        si = sol_info[iid]
        if popt == 1:
            si["proven_opt"] = True
            if si["opt_val"] is None: si["opt_val"] = qval
        if si["best_val"] is None:
            si["best_val"] = qval
        else:
            if si["sense"] == "min":
                if qval < si["best_val"]: si["best_val"] = qval
            else:
                if qval > si["best_val"]: si["best_val"] = qval
    con.close()

    # Load all sweep JSONL / .jsonl.gz records (deduplicated by instance_id; separate ERROR_WORKER rows)
    recs, worker_errors = ingest_sweep_records(load_raw_sweep_records(args.sweep_input))

    # Load cohort manifest & family metadata (census_tsv if given, else cohort_tsv + index.db + sweep records)
    cohort_ids = []
    fam_map = {}
    with open(args.cohort_tsv, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            iid = int(r["instance_id"])
            cohort_ids.append(iid)
            m_orig = int(recs[iid]["m_orig"]) if iid in recs else 0
            fam_map[iid] = (r["collection"], r["family"], inst_names.get(iid, ""), int(r["n_orig"]), m_orig)
    if args.census_tsv and os.path.isfile(args.census_tsv):
        with open(args.census_tsv, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                fam_map[int(r["instance_id"])] = (r["collection"], r["family"], r["name"], int(r["n_orig"]), int(r["m_orig"]))

    unexpected = (recs.keys() | worker_errors.keys()).difference(cohort_ids)
    if unexpected:
        raise ValueError(f"Sweep contains IDs outside the selected cohort: {sorted(unexpected)[:10]}")
    missing = [iid for iid in cohort_ids if iid not in recs]
    print(
        f"Loaded {len(recs)} / {len(cohort_ids)} completed sweep records "
        f"(worker_errors={len(worker_errors)}, missing={len(missing)})"
    )

    # Load open11 QPLIB OpenMP proofs
    qplib_open11 = {}
    if os.path.exists(args.qplib_open11):
        with open(args.qplib_open11, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    qplib_open11[int(o["instance_id"])] = o
    print(f"Loaded {len(qplib_open11)} OpenMP QPLIB proofs")

    # --------------------------------------------------------
    # 1. Correctness & Cross-Mode Consistency Audit
    # --------------------------------------------------------
    verify_failures = []
    cross_mode_exact_mismatches = []
    cross_mode_rounded_diffs = []
    qubolib_opt_conflicts = []
    strict_improvements = []

    for iid, r in sorted(recs.items()):
        col, fam, name, n_orig, m_orig = fam_map[iid]
        sense = r.get("sense", sol_info[iid]["sense"])
        si = sol_info[iid]

        for mode in ("raw", "strong", "weak"):
            m = r[mode]
            if is_mode_verify_failed(m):
                verify_failures.append((iid, col, fam, name, mode, m.get("obj_dp"), m.get("obj_verified"), m.get("verify_diff"), m.get("exact_int"), m.get("residual_exact")))

        # Cross-mode consistency: check exact modes and independently check all modes
        # whenever a non-exact/rounded mode is also present.
        exact_mismatch, rounded_diff = check_record_cross_mode_consistency(r)
        if exact_mismatch is not None:
            cross_mode_exact_mismatches.append((iid, col, fam, name, exact_mismatch))
        if rounded_diff is not None:
            all_vals, flags = rounded_diff
            cross_mode_rounded_diffs.append((iid, col, fam, name, all_vals, flags))

        # Compare a verified objective with the catalogue, preferring exact solves.
        best_our = None
        best_mode = None
        for mode in ("raw", "strong", "weak"):
            m = r[mode]
            if is_strict_exact_opt(m) and m["obj_verified"] is not None:
                best_our = m["obj_verified"]
                best_mode = mode
                break
        if best_our is None:
            for mode in ("raw", "strong", "weak"):
                m = r[mode]
                if is_opt(m) and m["obj_verified"] is not None:
                    best_our = m["obj_verified"]
                    best_mode = mode
                    break

        if best_our is not None:
            if si["proven_opt"] and si["opt_val"] is not None:
                diff = abs(best_our - si["opt_val"])
                if diff > 1e-4 * max(1.0, abs(si["opt_val"])):
                    # Check if we beat a supposedly "proven_opt" or disagree!
                    qubolib_opt_conflicts.append((iid, col, fam, name, sense, best_our, si["opt_val"], best_mode))
            if si["best_val"] is not None:
                eps = 1e-5 * max(1.0, abs(si["best_val"]))
                improved = (best_our < si["best_val"] - eps) if sense == "min" else (best_our > si["best_val"] + eps)
                if improved:
                    strict_improvements.append((iid, col, fam, name, sense, si["best_val"], best_our, best_mode, si["proven_opt"]))

    print("\n=== VERIFICATION AUDIT ===")
    print(f"  Worker error records:             {len(worker_errors)}")
    for iid, er in list(sorted(worker_errors.items()))[:10]: print("   ", iid, er.get("status"), er.get("error"))
    print(f"  Verify diff failures (>1e-5 rel): {len(verify_failures)}")
    for x in verify_failures[:10]: print("   ", x)
    print(f"  Exact cross-mode mismatches:      {len(cross_mode_exact_mismatches)}")
    for x in cross_mode_exact_mismatches[:10]: print("   ", x)
    print(f"  Non-exact/rounded mode diffs:     {len(cross_mode_rounded_diffs)}")
    for x in cross_mode_rounded_diffs[:10]: print("   ", x)
    print(f"  QUBOLib proven_opt conflicts:     {len(qubolib_opt_conflicts)}")
    for x in qubolib_opt_conflicts[:10]: print("   ", x)
    print(f"  Strict incumbent improvements:    {len(strict_improvements)}")
    for x in strict_improvements[:20]: print("   ", x)

    # --------------------------------------------------------
    # 2. Aggregate Breakdown by Collection and by MQLib Family
    # --------------------------------------------------------
    def init_bucket():
        return {
            "N": 0,
            "raw_opt": 0, "raw_ve": 0, "raw_dense": 0, "raw_pruned": 0,
            "str_opt": 0, "str_zero": 0, "str_dp": 0,
            "wk_opt": 0, "wk_zero": 0, "wk_dp": 0,
            "union_opt": 0,
            "str_unlocked": 0, "str_unlocked_dp": 0, "str_unlocked_zero": 0,
            "wk_unlocked": 0, "wk_unlocked_dp": 0, "wk_unlocked_zero": 0,
            "raw_only_vs_wk": 0, "raw_only_vs_str": 0,
            "new_cat_proofs_any": 0, "new_cat_proofs_raw": 0, "new_cat_proofs_str": 0, "new_cat_proofs_wk": 0,
            "new_cat_proofs_beyond_zero": 0,
            "new_cat_strict_exact": 0,
            "hub_fixed_raw": 0, "hub_fixed_wk": 0,
            "w_drop_str": 0, "w_drop_wk": 0,
            "comp_split_str": 0, "comp_split_wk": 0,
            "exact_int_raw": 0,
        }

    by_col = defaultdict(init_bucket)
    by_mqfam = defaultdict(init_bucket)
    by_qobfam = defaultdict(init_bucket)
    by_minlpfam = defaultdict(init_bucket)
    by_arxiv_n = defaultdict(init_bucket)

    unlocked_via_dp_examples = []
    raw_only_examples = []

    # Speedup cohorts: instances solved by DP (n_res > 0) in BOTH raw and strong/weak
    mut_str_raw_dp, mut_str_dp, mut_str_tot = [], [], []
    mut_wk_raw_dp, mut_wk_dp, mut_wk_tot = [], [], []
    # Hard subset where raw_dp_s >= 0.01s
    hard_wk_raw_dp, hard_wk_dp, hard_wk_tot = [], [], []
    hard_str_raw_dp, hard_str_dp, hard_str_tot = [], [], []
    # Width reduction stats (when raw mf_w is finite <= 52 or raw > 52 -> finite)
    mf_pairs_str, mf_pairs_wk = [], []
    state_pairs_str, state_pairs_wk = [], []

    def add_to_bucket(b, r, si):
        rr, rs, rw = r["raw"], r["strong"], r["weak"]
        ro, so, wo = is_opt(rr), is_opt(rs), is_opt(rw)
        b["N"] += 1
        if rr.get("exact_int"): b["exact_int_raw"] += 1
        if rr.get("hub_fixed", 0) > 0: b["hub_fixed_raw"] += 1
        if rw.get("hub_fixed", 0) > 0: b["hub_fixed_wk"] += 1

        if ro:
            b["raw_opt"] += 1
            if rr["status"] == "OPTIMAL_EXACT_VE": b["raw_ve"] += 1
            elif rr["status"] == "OPTIMAL_DENSE_FDP": b["raw_dense"] += 1
            elif rr["status"] == "OPTIMAL_PRUNED_DP": b["raw_pruned"] += 1
        if so:
            b["str_opt"] += 1
            if rs["status"] == "OPTIMAL_PREPROCESSED": b["str_zero"] += 1
            else: b["str_dp"] += 1
        if wo:
            b["wk_opt"] += 1
            if rw["status"] == "OPTIMAL_PREPROCESSED": b["wk_zero"] += 1
            else: b["wk_dp"] += 1
        if ro or so or wo:
            b["union_opt"] += 1

        if (not ro) and so:
            b["str_unlocked"] += 1
            if rs["status"] == "OPTIMAL_PREPROCESSED": b["str_unlocked_zero"] += 1
            else: b["str_unlocked_dp"] += 1
        if (not ro) and wo:
            b["wk_unlocked"] += 1
            if rw["status"] == "OPTIMAL_PREPROCESSED": b["wk_unlocked_zero"] += 1
            else: b["wk_unlocked_dp"] += 1
        if ro and (not wo): b["raw_only_vs_wk"] += 1
        if ro and (not so): b["raw_only_vs_str"] += 1

        if rs["mf_w"] < rr["mf_w"]: b["w_drop_str"] += 1
        if rw["mf_w"] < rr["mf_w"]: b["w_drop_wk"] += 1
        if rs["n_comp"] > rr["n_comp"] and rs["n"] > 0: b["comp_split_str"] += 1
        if rw["n_comp"] > rr["n_comp"] and rw["n"] > 0: b["comp_split_wk"] += 1

        # Legacy new_cat_proofs_* fields count optimal statuses, including
        # numerical ones. Keep them stable for the frozen tables.
        if not si["proven_opt"]:
            if any(is_strict_exact_opt(m) for m in (rr, rs, rw)):
                b["new_cat_strict_exact"] += 1
            if ro or so or wo: b["new_cat_proofs_any"] += 1
            if ro: b["new_cat_proofs_raw"] += 1
            if so: b["new_cat_proofs_str"] += 1
            if wo: b["new_cat_proofs_wk"] += 1
            # Beyond preprocessing zero-residual alone:
            if (ro or so or wo) and (rs["status"] != "OPTIMAL_PREPROCESSED") and (rw["status"] != "OPTIMAL_PREPROCESSED"):
                b["new_cat_proofs_beyond_zero"] += 1

    all_bucket = init_bucket()
    non_arxiv_bucket = init_bucket()

    for iid, r in sorted(recs.items()):
        col, fam, name, n_orig, m_orig = fam_map[iid]
        si = sol_info[iid]
        add_to_bucket(all_bucket, r, si)
        add_to_bucket(by_col[col], r, si)
        if not col.startswith("arXiv"):
            add_to_bucket(non_arxiv_bucket, r, si)
        if col == "mqlib":
            add_to_bucket(by_mqfam[fam], r, si)
        elif col == "qoblib":
            add_to_bucket(by_qobfam[fam], r, si)
        elif col == "minlplib":
            add_to_bucket(by_minlpfam[fam], r, si)
        elif col.startswith("arXiv"):
            add_to_bucket(by_arxiv_n[(col, n_orig)], r, si)

        rr, rs, rw = r["raw"], r["strong"], r["weak"]
        ro, so, wo = is_opt(rr), is_opt(rs), is_opt(rw)

        if (not ro) and wo and rw["status"] != "OPTIMAL_PREPROCESSED":
            unlocked_via_dp_examples.append({
                "id": iid, "col": col, "fam": fam, "name": name, "n_orig": n_orig,
                "raw_mf": rr["mf_w"], "raw_fw": rr["fw"], "raw_status": rr["status"],
                "str_n": rs["n"], "str_mf": rs["mf_w"], "str_status": rs["status"],
                "wk_n": rw["n"], "wk_mf": rw["mf_w"], "wk_fw": rw["fw"], "wk_comp": rw["n_comp"],
                "wk_status": rw["status"], "wk_prep_s": rw["prep_s"], "wk_dp_s": rw["dp_s"],
                "was_open": not si["proven_opt"], "obj": rw["obj_verified"],
            })
        if ro and (not wo):
            raw_only_examples.append({
                "id": iid, "col": col, "fam": fam, "name": name, "n_orig": n_orig,
                "raw_mf": rr["mf_w"], "raw_fw": rr["fw"], "raw_thin": rr["is_thin"], "raw_status": rr["status"], "raw_dp_s": rr["dp_s"],
                "wk_n": rw["n"], "wk_mf": rw["mf_w"], "wk_fw": rw["fw"], "wk_thin": rw["is_thin"], "wk_status": rw["status"],
            })

        # Speedup pairs (mutually solved by DP, or solved by preprocessing->0)
        if ro and so:
            mut_str_raw_dp.append(rr["dp_s"])
            mut_str_dp.append(rs["dp_s"])
            mut_str_tot.append(rs["total_s"])
            if rr["dp_s"] >= 0.01:
                hard_str_raw_dp.append(rr["dp_s"])
                hard_str_dp.append(rs["dp_s"])
                hard_str_tot.append(rs["total_s"])
            if rr["peak_states"] > 0:
                state_pairs_str.append((rr["peak_states"], rs["peak_states"]))
        if ro and wo:
            mut_wk_raw_dp.append(rr["dp_s"])
            mut_wk_dp.append(rw["dp_s"])
            mut_wk_tot.append(rw["total_s"])
            if rr["dp_s"] >= 0.01:
                hard_wk_raw_dp.append(rr["dp_s"])
                hard_wk_dp.append(rw["dp_s"])
                hard_wk_tot.append(rw["total_s"])
            if rr["peak_states"] > 0:
                state_pairs_wk.append((rr["peak_states"], rw["peak_states"]))

        if rr["mf_w"] <= 52:
            mf_pairs_str.append((rr["mf_w"], rs["mf_w"]))
            mf_pairs_wk.append((rr["mf_w"], rw["mf_w"]))

    print("\n=== SUMMARY BY COLLECTION ===")
    print(f"  NewCat counts unflagged optimal statuses. "
          f"{all_bucket['new_cat_strict_exact']} have strict exact-integer results.")
    hdr = f"{'Collection':24s} {'N':>5s} {'RawOpt':>6s} {'StrOpt':>6s} {'(0+DP)':>9s} {'WkOpt':>6s} {'(0+DP)':>9s} {'WkUnlk':>6s} {'(viaDP)':>7s} {'RawOnly':>7s} {'NewCat':>6s} {'(>Zero)':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for label, b in list(sorted(by_col.items())) + [("NON-ARXIV TOTAL", non_arxiv_bucket), ("ALL COHORT", all_bucket)]:
        print(f"{label:24s} {b['N']:5d} {b['raw_opt']:6d} {b['str_opt']:6d} {b['str_zero']:4d}+{b['str_dp']:<4d} {b['wk_opt']:6d} {b['wk_zero']:4d}+{b['wk_dp']:<4d} {b['wk_unlocked']:6d} {b['wk_unlocked_dp']:7d} {b['raw_only_vs_wk']:7d} {b['new_cat_proofs_any']:6d} {b['new_cat_proofs_beyond_zero']:7d}")

    print("\n=== MQLIB SUB-FAMILIES ===")
    for fam, b in sorted(by_mqfam.items()):
        print(f"  {fam:22s} {b['N']:5d} {b['raw_opt']:6d} {b['str_opt']:6d} {b['str_zero']:4d}+{b['str_dp']:<4d} {b['wk_opt']:6d} {b['wk_zero']:4d}+{b['wk_dp']:<4d} {b['wk_unlocked']:6d} {b['wk_unlocked_dp']:7d} {b['raw_only_vs_wk']:7d} {b['new_cat_proofs_any']:6d} {b['new_cat_proofs_beyond_zero']:7d}")

    print("\n=== QOBLIB SUB-FAMILIES ===")
    for fam, b in sorted(by_qobfam.items()):
        print(f"  {fam:22s} {b['N']:5d} {b['raw_opt']:6d} {b['str_opt']:6d} {b['str_zero']:4d}+{b['str_dp']:<4d} {b['wk_opt']:6d} {b['wk_zero']:4d}+{b['wk_dp']:<4d} {b['wk_unlocked']:6d} {b['wk_unlocked_dp']:7d} {b['raw_only_vs_wk']:7d} {b['new_cat_proofs_any']:6d} {b['new_cat_proofs_beyond_zero']:7d}")

    print("\n=== MINLPLIB SUB-FAMILIES ===")
    for fam, b in sorted(by_minlpfam.items()):
        print(f"  {fam:22s} {b['N']:5d} {b['raw_opt']:6d} {b['str_opt']:6d} {b['str_zero']:4d}+{b['str_dp']:<4d} {b['wk_opt']:6d} {b['wk_zero']:4d}+{b['wk_dp']:<4d} {b['wk_unlocked']:6d} {b['wk_unlocked_dp']:7d} {b['raw_only_vs_wk']:7d} {b['new_cat_proofs_any']:6d} {b['new_cat_proofs_beyond_zero']:7d}")

    print("\n=== ARXIV XORSAT BY SIZE ===")
    for (col, n), b in sorted(by_arxiv_n.items()):
        print(f"  {col:22s} n={n:3d}: N={b['N']:3d} raw_opt={b['raw_opt']:3d} wk_opt={b['wk_opt']:3d} (raw_ve={b['raw_ve']}, raw_dense={b['raw_dense']}, raw_pruned={b['raw_pruned']})")

    print("\n=== SPEEDUP & STATE REDUCTION ON MUTUALLY SOLVED INSTANCES ===")
    for label, raw_times, dp_times, total_times in (
        ("Strong", mut_str_raw_dp, mut_str_dp, mut_str_tot),
        ("Weak", mut_wk_raw_dp, mut_wk_dp, mut_wk_tot),
    ):
        if not raw_times:
            print(f"  No mutually solved Raw & {label} instances")
            continue
        raw_s, dp_s = sgm(raw_times), sgm(dp_times)
        print(f"  All mutually solved Raw & {label} ({len(raw_times)}): SGM raw_dp={raw_s:.5f}s, "
              f"dp={dp_s:.5f}s (DP speedup={raw_s/max(1e-9,dp_s):.2f}x), total={sgm(total_times):.5f}s")
    if hard_str_raw_dp:
        print(f"  Non-trivial (raw_dp >= 10ms) Raw & Strong ({len(hard_str_raw_dp)}): SGM raw_dp={sgm(hard_str_raw_dp):.4f}s, str_dp={sgm(hard_str_dp):.4f}s (DP speedup={sgm(hard_str_raw_dp)/max(1e-9,sgm(hard_str_dp)):.2f}x), str_tot={sgm(hard_str_tot):.4f}s (e2e={sgm(hard_str_raw_dp)/max(1e-9,sgm(hard_str_tot)):.2f}x)")
    if hard_wk_raw_dp:
        print(f"  Non-trivial (raw_dp >= 10ms) Raw & Weak   ({len(hard_wk_raw_dp)}): SGM raw_dp={sgm(hard_wk_raw_dp):.4f}s, wk_dp={sgm(hard_wk_dp):.4f}s (DP speedup={sgm(hard_wk_raw_dp)/max(1e-9,sgm(hard_wk_dp)):.2f}x), wk_tot={sgm(hard_wk_tot):.4f}s (e2e={sgm(hard_wk_raw_dp)/max(1e-9,sgm(hard_wk_tot)):.2f}x)")
    if state_pairs_wk:
        sr_raw = sgm([a for a, b in state_pairs_wk], shift=1.0)
        sr_wk = sgm([b for a, b in state_pairs_wk], shift=1.0)
        print(f"  Peak DP table states (Raw vs Weak, n={len(state_pairs_wk)}): SGM raw={sr_raw:.1f} vs weak={sr_wk:.1f} ({sr_raw/max(1.0,sr_wk):.2f}x smaller)")

    print(f"\n=== TOP EXAMPLES UNLOCKED SPECIFICALLY VIA DP BY WEAK ({len(unlocked_via_dp_examples)} total) ===")
    unlocked_via_dp_examples.sort(key=lambda x: (-x["raw_mf"], -x["n_orig"]))
    for ex in unlocked_via_dp_examples[:25]:
        print(f"  id={ex['id']:4d} {ex['col']}/{ex['fam']}/{ex['name']} n={ex['n_orig']} -> wk_n={ex['wk_n']}(comp={ex['wk_comp']}) | mf: {ex['raw_mf']}->{ex['wk_mf']} | wk_dp={ex['wk_dp_s']:.3f}s prep={ex['wk_prep_s']:.2f}s open={ex['was_open']}")

    print(f"\n=== RAW-ONLY EXAMPLES ({len(raw_only_examples)} total) ===")
    for ex in raw_only_examples[:20]:
        print(f"  id={ex['id']:4d} {ex['col']}/{ex['fam']}/{ex['name']} n={ex['n_orig']}->{ex['wk_n']} | raw: mf={ex['raw_mf']} fw={ex['raw_fw']} thin={ex['raw_thin']} {ex['raw_status']} ({ex['raw_dp_s']:.3f}s) | wk: mf={ex['wk_mf']} fw={ex['wk_fw']} thin={ex['wk_thin']} {ex['wk_status']}")

    # Save structured JSON summary
    summary = {
        "total_loaded": len(recs),
        "total_cohort": len(cohort_ids),
        "missing": len(missing),
        "audit": {
            "worker_errors": len(worker_errors),
            "verify_failures": len(verify_failures),
            "cross_mode_exact_mismatches": len(cross_mode_exact_mismatches),
            "cross_mode_rounded_diffs": len(cross_mode_rounded_diffs),
            "qubolib_opt_conflicts": len(qubolib_opt_conflicts),
            "strict_improvements": strict_improvements,
        },
        "all_bucket": all_bucket,
        "non_arxiv_bucket": non_arxiv_bucket,
        "by_col": dict(by_col),
        "by_mqfam": dict(by_mqfam),
        "by_qobfam": dict(by_qobfam),
        "by_minlpfam": dict(by_minlpfam),
        "unlocked_via_dp_examples": unlocked_via_dp_examples,
        "raw_only_examples": raw_only_examples,
        "qplib_open11": qplib_open11,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / out.name
        staged.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        staged.replace(out)
    print(f"\nSaved summary to {args.out_json}")

if __name__ == "__main__":
    main()
