#!/usr/bin/env python3
"""
Deterministically generates LaTeX macros (dp_synergy_macros.tex) and pure
booktabs tabular bodies (tables/dp_*_table.tex) for the preprocessing-before-DP
subsection and supplementary material of qubo-preprocessing-benchmarks.

Hand-written table wrappers (tables/table_dp_*.tex) own the captions and notes
and are not overwritten by this script.
"""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import glob
import gzip
import json
import math
import os
import re


def fmt_int(v: int) -> str:
    return f"{int(v):,}"


def fmt_f(v: float, nd: int = 2) -> str:
    return f"{float(v):.{nd}f}"


def sgm(vals, shift=0.01):
    return math.exp(sum(math.log(max(0.0, v) + shift) for v in vals) / len(vals)) - shift


def is_opt(m):
    return str(m.get("status", "")).startswith("OPTIMAL")


def parse_rat(s: str) -> Fraction:
    s = str(s).strip()
    if "//" in s:
        a, b = s.split("//")
        return Fraction(int(a), int(b))
    return Fraction(s)


def recompute_census_dedup(dp_witness_gz: str, parent_census_csv: str, census_tsv: str) -> dict:
    with gzip.open(dp_witness_gz, "rt", encoding="utf-8") as f:
        dp_recs = [json.loads(l) for l in f if l.strip()]
    sweep_recs = [r for r in dp_recs if r["mode"] != "openmp_double_pass_thin_level"]
    if len({int(r["instance_id"]) for r in sweep_recs}) != len(sweep_recs):
        raise ValueError("Expected one retained sweep witness per instance")

    opt_by_id = {}
    if str(parent_census_csv).endswith(".json"):
        with open(parent_census_csv, encoding="utf-8") as f:
            cmap = json.load(f)
        for k, v in cmap.items():
            iid = int(k)
            objective = parse_rat(v["objective_exact"] if isinstance(v, dict) else v)
            if opt_by_id.setdefault(iid, objective) != objective:
                raise ValueError(f"Conflicting census optima for instance {iid}")
    else:
        with open(parent_census_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["global_optimal"].lower() == "true":
                    iid = int(row["instance_id"])
                    objective = parse_rat(row["objective_exact"])
                    if opt_by_id.setdefault(iid, objective) != objective:
                        raise ValueError(f"Conflicting census optima for instance {iid}")

    ov_ids = set(int(r["instance_id"]) for r in sweep_recs) & set(opt_by_id)
    overlap_recs = [r for r in sweep_recs if int(r["instance_id"]) in ov_ids]
    outside_recs = [r for r in sweep_recs if int(r["instance_id"]) not in ov_ids]
    outside_na = [r for r in outside_recs if not r["collection"].startswith("arXiv")]
    outside_arxiv = [r for r in outside_recs if r["collection"].startswith("arXiv")]

    exact_overlap = [r for r in overlap_recs if r["exact_int"] and r["residual_exact"]]
    exact_overlap_empty = sum(1 for r in exact_overlap if r["status"] == "OPTIMAL_PREPROCESSED")
    exact_overlap_dp = len(exact_overlap) - exact_overlap_empty

    rounded_empty_overlap = [
        r for r in overlap_recs
        if r["status"] == "OPTIMAL_PREPROCESSED" and not (r["exact_int"] and r["residual_exact"])
    ]
    for r in exact_overlap + rounded_empty_overlap:
        iid = int(r["instance_id"])
        if parse_rat(r["obj_verified_str"]) != opt_by_id[iid]:
            raise ValueError(f"Instance {iid} ({r['status']}) disagrees with the census optimum")

    float_ve_overlap = [r for r in overlap_recs if r["status"] == "OPTIMAL_EXACT_VE" and not r["exact_int"]]
    if len(exact_overlap) + len(rounded_empty_overlap) + len(float_ve_overlap) != len(overlap_recs):
        raise ValueError(
            f"Unclassified overlap records: {len(exact_overlap)} + {len(rounded_empty_overlap)} + "
            f"{len(float_ve_overlap)} != {len(overlap_recs)}"
        )
    disagreements = []
    for r in float_ve_overlap:
        iid = int(r["instance_id"])
        c_val = opt_by_id[iid]
        d_val = parse_rat(r["obj_verified_str"])
        if c_val != d_val:
            if not ((r["sense"] == "min" and d_val > c_val) or
                    (r["sense"] == "max" and d_val < c_val)):
                raise ValueError(f"Instance {iid} is not strictly worse than the census optimum")
            rel = abs(float(c_val - d_val)) / max(1.0, abs(float(c_val)))
            disagreements.append({
                "instance_id": iid,
                "name": r["name"],
                "sense": r["sense"],
                "mode": r["mode"],
                "status": r["status"],
                "strict_incumbent_improvement": r["strict_incumbent_improvement"],
                "rel_gap": rel,
            })

    fams14 = {
        "SteinLib", "GlasgowIsomorphism", "ImageSegmentation", "BiqMac",
        "GKA", "OR-Library", "Beasley", "Rudy", "Dharwadker", "DIMACS",
        "Literature", "TSPLIB95", "spin-glass", "torus",
    }
    mq_total = mq_sel = mq_only_nw = max_n_cohort = 0
    required_cols = {"collection", "family", "n_orig", "m_orig", "historical_n_weak"}
    with open(census_tsv, encoding="utf-8") as f:
        rdr = csv.DictReader(f, delimiter="\t")
        missing_cols = sorted(required_cols - set(rdr.fieldnames or ()))
        if missing_cols:
            raise ValueError(
                f"--recompute-dedup requires full census_all_9294.tsv columns {sorted(required_cols)}; "
                f"{census_tsv} is missing {missing_cols}"
            )
        for row in rdr:
            col, fam = row["collection"], row["family"]
            n, m, nw = int(row["n_orig"]), int(row["m_orig"]), int(row["historical_n_weak"])
            deg = 2.0 * m / max(1, n)
            if col in ("minlplib", "qplib", "qoblib"):
                max_n_cohort = max(max_n_cohort, n)
            elif col == "mqlib":
                mq_total += 1
                in_f, in_d, in_nw = fam in fams14, deg <= 12.0, nw <= 600
                if in_f or in_d or in_nw:
                    mq_sel += 1
                    max_n_cohort = max(max_n_cohort, n)
                    if in_nw and not in_f and not in_d:
                        mq_only_nw += 1

    return {
        "source_dp_witnesses": "witnesses/qubolib/qubolib_1610_new_proofs.jsonl.gz",
        "source_parent_census": "qubo-preprocessing-benchmarks/paper/data/followup_census_v023_20261214/generated/certified_optima_map.json",
        "sweep_total_without_catalog_flag": len(sweep_recs),
        "overlap_with_parent_census": len(overlap_recs),
        "overlap_non_planted": sum(1 for r in overlap_recs if not r["collection"].startswith("arXiv")),
        "overlap_planted": sum(1 for r in overlap_recs if r["collection"].startswith("arXiv")),
        "overlap_exact_int_exact_matches": len(exact_overlap),
        "overlap_exact_int_dp": exact_overlap_dp,
        "overlap_exact_int_empty_residual": exact_overlap_empty,
        "overlap_rounded_empty_exact_matches": len(rounded_empty_overlap),
        "outside_census_total": len(outside_recs),
        "outside_census_planted": len(outside_arxiv),
        "outside_census_non_planted": len(outside_na),
        "outside_census_non_planted_raw_retained": sum(1 for r in outside_na if r["mode"] == "raw"),
        "outside_census_non_planted_weak_retained": sum(1 for r in outside_na if r["mode"] == "weak"),
        "outside_census_non_planted_exact_int": sum(1 for r in outside_na if r["exact_int"] and r["residual_exact"]),
        "outside_census_non_planted_float_or_rounded": sum(1 for r in outside_na if not (r["exact_int"] and r["residual_exact"])),
        "outside_census_non_planted_rounded_ve": sum(
            1 for r in outside_na if r["status"] == "OPTIMAL_EXACT_VE" and not r["residual_exact"]
        ),
        "overlap_float_ve_comparable": len(float_ve_overlap),
        "overlap_float_ve_disagreements_count": len(disagreements),
        "overlap_float_ve_disagreements_min_rel_gap": min((d["rel_gap"] for d in disagreements), default=0.0),
        "overlap_float_ve_disagreements_max_rel_gap": max((d["rel_gap"] for d in disagreements), default=0.0),
        "overlap_float_ve_disagreements": disagreements,
        "mqlib_selection_only_via_historical_n_weak": mq_only_nw,
        "mqlib_excluded_from_3002": mq_total - mq_sel,
        "max_n_orig_in_cohort": max_n_cohort,
    }


def compute_metrics_from_sweep(sweep_path: str, census_tsv: str, *, expected_summary=None) -> dict:
    recs = {}
    if os.path.isfile(sweep_path):
        paths = [sweep_path]
    else:
        jl_paths = sorted(glob.glob(os.path.join(sweep_path, "*.jsonl")))
        gz_paths = sorted(glob.glob(os.path.join(sweep_path, "*.jsonl.gz")))
        if gz_paths and (jl_paths or len(gz_paths) > 1):
            raise ValueError("Ambiguous sweep directory. Select one .jsonl.gz archive explicitly.")
        paths = jl_paths or gz_paths
    for p in paths:
        opener = gzip.open if p.endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as f:
            for l in f:
                s = l.strip()
                if s:
                    r = json.loads(s)
                    if str(r.get("status", "")).startswith("ERROR") or not all(
                        k in r and isinstance(r[k], dict) for k in ("raw", "strong", "weak")
                    ):
                        continue
                    iid = int(r["instance_id"])
                    if iid in recs:
                        raise ValueError(
                            f"Multiple sweep records for instance {iid}. Select a single archive "
                            "or a directory of disjoint shards with --sweep-dir."
                        )
                    recs[iid] = r
    if len(recs) != 3975:
        raise ValueError(f"Expected 3975 sweep records from {sweep_path}, got {len(recs)}")

    col_of = {}
    with open(census_tsv, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            col_of[int(row["instance_id"])] = row["collection"]

    if expected_summary is not None:
        expected_by_col = expected_summary["by_col"]
        counts = defaultdict(Counter)
        gains = {}
        for iid, r in recs.items():
            raw, strong, weak = (is_opt(r[k]) for k in ("raw", "strong", "weak"))
            if weak and not raw and r["weak"]["status"] != "OPTIMAL_PREPROCESSED":
                gains[iid] = (r["weak"]["status"], r["weak"]["prep_s"], r["weak"]["dp_s"])
            counts[col_of[iid]].update(
                N=1, raw_opt=raw, str_opt=strong, wk_opt=weak, union_opt=raw or strong or weak,
                str_unlocked=strong and not raw, wk_unlocked=weak and not raw,
                str_zero=r["strong"]["status"] == "OPTIMAL_PREPROCESSED",
                wk_zero=r["weak"]["status"] == "OPTIMAL_PREPROCESSED",
            )
        if counts.keys() != expected_by_col.keys() or any(
            count != expected_by_col[col][key]
            for col, bucket in counts.items() for key, count in bucket.items()
        ):
            raise ValueError("Sweep disagrees with fixed-cutoff solve counts by collection")

        expected_gains = {
            row["id"]: (row["wk_status"], row["wk_prep_s"], row["wk_dp_s"])
            for row in expected_summary["unlocked_via_dp_examples"]
        }
        if gains != expected_gains:
            raise ValueError("Residual gains disagree with the fixed-cutoff paper timings")

    na_reduced = na_w_drop = na_w_same = na_w_inc = 0
    hub_fixed_raw_total = hub_fixed_raw_opt = 0
    wk_beats_str = wk_beats_str_zero = wk_beats_str_dp = str_beats_wk = 0
    str_only_cases = []

    for iid, r in sorted(recs.items()):
        rr, rs, rw = r["raw"], r["strong"], r["weak"]
        if rr.get("hub_fixed", 0) > 0:
            hub_fixed_raw_total += 1
            if is_opt(rr):
                hub_fixed_raw_opt += 1
        if is_opt(rw) and not is_opt(rs):
            wk_beats_str += 1
            if rw["status"] == "OPTIMAL_PREPROCESSED":
                wk_beats_str_zero += 1
            else:
                wk_beats_str_dp += 1
        if is_opt(rs) and not is_opt(rw):
            str_beats_wk += 1
            str_only_cases.append({
                "instance_id": iid,
                "str_prep_s": round(rs["prep_s"], 3),
                "wk_prep_s": round(rw["prep_s"], 3),
                "wk_n": rw["n"],
                "wk_mf": rw["mf_w"],
            })
        if not col_of[iid].startswith("arXiv") and rw["n"] < r["n_orig"]:
            na_reduced += 1
            if rw["mf_w"] < rr["mf_w"]:
                na_w_drop += 1
            elif rw["mf_w"] == rr["mf_w"]:
                na_w_same += 1
            else:
                na_w_inc += 1

    def cohort_stats(min_raw_dp_s: float):
        rdp, wdp, wtot, rst, wst = [], [], [], [], []
        n_zero_wk = 0
        for _, r in recs.items():
            rr, rw = r["raw"], r["weak"]
            if is_opt(rr) and is_opt(rw) and rr["dp_s"] >= min_raw_dp_s:
                rdp.append(rr["dp_s"])
                wdp.append(rw["dp_s"])
                wtot.append(rw["prep_s"] + rw["dp_s"])
                rst.append(max(1, int(rr["peak_states"])))
                wst.append(max(1, int(rw["peak_states"])))
                if rw["status"] == "OPTIMAL_PREPROCESSED":
                    n_zero_wk += 1
        sgm_r = sgm(rdp, 0.01)
        sgm_w = sgm(wdp, 0.01)
        sgm_t = sgm(wtot, 0.01)
        gm_rs = math.exp(sum(math.log(x) for x in rst) / len(rst))
        gm_ws = math.exp(sum(math.log(x) for x in wst) / len(wst))
        return {
            "N": len(rdp),
            "n_weak_empty_residual": n_zero_wk,
            "sgm_raw_dp": sgm_r,
            "sgm_wk_dp": sgm_w,
            "sgm_wk_tot": sgm_t,
            "dp_speedup": sgm_r / max(1e-9, sgm_w),
            "e2e_speedup": sgm_r / max(1e-9, sgm_t),
            "state_comp": gm_rs / max(1e-9, gm_ws),
        }

    return {
        "source_sweep_n": len(recs),
        "na_reduced": na_reduced,
        "na_w_drop": na_w_drop,
        "na_w_same": na_w_same,
        "na_w_inc": na_w_inc,
        "hub_fixed_raw_total": hub_fixed_raw_total,
        "hub_fixed_raw_opt": hub_fixed_raw_opt,
        "wk_beats_str": wk_beats_str,
        "wk_beats_str_zero": wk_beats_str_zero,
        "wk_beats_str_dp": wk_beats_str_dp,
        "str_beats_wk": str_beats_wk,
        "str_only_cases": str_only_cases,
        "strata": {
            "all": cohort_stats(0.0),
            "10ms": cohort_stats(0.01),
            "500ms": cohort_stats(0.5),
            "1s": cohort_stats(1.0),
        },
    }


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, ".."))

    ap = argparse.ArgumentParser(description="Generate LaTeX macros and tabular bodies for the DP study.")
    ap.add_argument("--results-dir", default=os.path.join(repo_root, "results"))
    ap.add_argument("--out-dir", help="Write generated tables, macros and any recomputed census JSON here")
    ap.add_argument("--sweep-dir", help="Recompute the fixed-cutoff paper metrics from one .jsonl.gz archive or a directory of JSONL shards")
    ap.add_argument("--census-tsv", default=None, help="Optional full census_all_9294.tsv (required with --recompute-dedup) or cohort TSV (defaults to results/qubolib_dp_sweep_cohort_ids.tsv for --sweep-dir)")
    ap.add_argument("--recompute-dedup", default=None, help="Optional parent census witnesses.csv path to recompute dp_synergy_census_dedup.json")
    ap.add_argument("--skip-macro-check", action="store_true", help="Skip unused/undefined macro verification")
    args = ap.parse_args()

    with open(os.path.join(args.results_dir, "qubolib_dp_study_summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(args.results_dir, "thin_level_hub_guard_results.json"), encoding="utf-8") as f:
        guard = json.load(f)

    dedup_path = os.path.join(args.results_dir, "dp_synergy_census_dedup.json")
    with open(dedup_path, encoding="utf-8") as f:
        dedup = json.load(f)
    if args.recompute_dedup:
        if not args.census_tsv:
            raise ValueError("--census-tsv is required with --recompute-dedup")
        dp_wit = os.path.join(repo_root, "witnesses/qubolib/qubolib_1610_new_proofs.jsonl.gz")
        checked = recompute_census_dedup(dp_wit, args.recompute_dedup, args.census_tsv)
        if checked != dedup:
            raise ValueError("Census inputs disagree with the frozen paper breakdown")
        if args.out_dir:
            dedup_path = os.path.join(args.out_dir, os.path.basename(dedup_path))

    with open(os.path.join(args.results_dir, "dp_synergy_computed_metrics.json"), encoding="utf-8") as f:
        computed = json.load(f)
    if args.sweep_dir:
        census_tsv = args.census_tsv or os.path.join(args.results_dir, "qubolib_dp_sweep_cohort_ids.tsv")
        if not os.path.isfile(census_tsv):
            raise ValueError(f"Missing cohort/census TSV {census_tsv} required for --sweep-dir recomputation")
        recomputed = compute_metrics_from_sweep(args.sweep_dir, census_tsv, expected_summary=summary)
        if any(recomputed[k] != v for k, v in computed.items() if k != "strata"):
            raise ValueError("Sweep disagrees with fixed-cutoff preprocessing or solve metrics")
        # Captions and protocol constants describe the fixed-cutoff sweep. The
        # archived timing metrics are rounded to six places.
        for group, metrics in computed["strata"].items():
            for key, value in metrics.items():
                actual = recomputed["strata"][group][key]
                if not math.isclose(actual, value, rel_tol=0, abs_tol=5e-7):
                    raise ValueError(
                        f"--sweep-dir disagrees with the fixed-cutoff paper results "
                        f"for {group}.{key} (expected {value}, got {actual})"
                    )
        computed = recomputed

    c_all = computed["strata"]["all"]
    c_10ms = computed["strata"]["10ms"]
    c_500ms = computed["strata"]["500ms"]
    c_1s = computed["strata"]["1s"]

    qplib_ids = set(range(5808, 5831))
    minlp_ids = set(range(6264, 6293))
    g_qplib = [r for r in guard if r["instance_id"] in qplib_ids]
    g_minlp = [r for r in guard if r["instance_id"] in minlp_ids]

    def gstats(sub, cfg):
        opt = sum(1 for r in sub if is_opt(r[cfg]))
        gained = sum(1 for r in sub if (not is_opt(r["raw"])) and is_opt(r[cfg]))
        lost = sum(1 for r in sub if is_opt(r["raw"]) and (not is_opt(r[cfg])))
        thin_t = sum(1 for r in sub if r[cfg].get("thin_guarded"))
        hub_t = sum(1 for r in sub if r[cfg].get("pre_hubs", 0) > 0)
        return opt, gained, lost, thin_t, hub_t

    ab = summary["all_bucket"]
    if c_all["N"] != ab["raw_opt"] - ab["raw_only_vs_wk"] or computed["source_sweep_n"] != ab["N"]:
        raise ValueError("Sweep and study summary disagree on the cohort or the jointly solved count")
    if dedup["sweep_total_without_catalog_flag"] != ab["new_cat_proofs_any"]:
        raise ValueError("Census and study summary disagree on unflagged solved instances")
    nb = summary["non_arxiv_bucket"]
    bc = summary["by_col"]
    stein = summary["by_mqfam"]["SteinLib"]
    res_gains = summary["unlocked_via_dp_examples"]
    max_res_gain_s = max(x["wk_prep_s"] + x["wk_dp_s"] for x in res_gains)

    planted_cols = [bc["arXiv-1903-10928-3r3x"], bc["arXiv-1903-10928-5r5x"], bc["arXiv-2103-08464-3r3x"]]
    planted = {
        k: sum(c[k] for c in planted_cols)
        for k in ("N", "raw_opt", "str_opt", "wk_opt", "wk_zero", "wk_unlocked", "wk_unlocked_dp", "raw_only_vs_wk")
    }
    if not (planted["raw_opt"] == planted["str_opt"] == planted["wk_opt"]):
        raise ValueError("Planted solve counts must agree across modes")

    macros = [
        # Cohort & protocol constants
        ("DPCohortTotal", fmt_int(ab["N"])),
        ("DPNonPlantedTotal", fmt_int(nb["N"])),
        ("DPPlantedTotal", fmt_int(planted["N"])),
        ("DPMQLibTotal", fmt_int(bc["mqlib"]["N"])),
        ("DPMQLibExcluded", fmt_int(dedup["mqlib_excluded_from_3002"])),
        ("DPMQLibOnlyWeakFilter", fmt_int(dedup["mqlib_selection_only_via_historical_n_weak"])),
        ("DPMaxCohortN", fmt_int(dedup["max_n_orig_in_cohort"])),
        ("DPPrepBudgetSec", "5.0"),
        ("DPTimeLimitSec", "6.0"),
        ("DPVEMaxWidth", "22"),
        ("DPPrunedMaxFW", "48"),
        # Main non-planted solve counts
        ("DPNonPlantedRawOpt", fmt_int(nb["raw_opt"])),
        ("DPNonPlantedStrongOpt", fmt_int(nb["str_opt"])),
        ("DPNonPlantedStrongLost", fmt_int(nb["raw_only_vs_str"])),
        ("DPNonPlantedWeakOpt", fmt_int(nb["wk_opt"])),
        ("DPNonPlantedWeakGained", fmt_int(nb["wk_unlocked"])),
        ("DPNonPlantedWeakGainedZero", fmt_int(nb["wk_unlocked_zero"])),
        ("DPNonPlantedWeakGainedDP", fmt_int(nb["wk_unlocked_dp"])),
        ("DPNonPlantedWeakLost", fmt_int(nb["raw_only_vs_wk"])),
        ("DPNonPlantedWeakNetOverStrong", fmt_int(nb["wk_opt"] - nb["str_opt"])),
        ("DPResidualGainMaxTotalSec", fmt_f(max_res_gain_s, 2)),
        ("DPSteinLibWeakGained", fmt_int(stein["wk_unlocked"])),
        ("DPSteinLibWeakGainedDP", fmt_int(stein["wk_unlocked_dp"])),
        ("DPPlantedSolved", fmt_int(planted["raw_opt"])),
        # Timing comparison (Weak vs Raw jointly solved)
        ("DPMutAllN", fmt_int(c_all["N"])),
        ("DPMutAllRawSGM", fmt_f(c_all["sgm_raw_dp"], 3)),
        ("DPMutAllWeakTotSGM", fmt_f(c_all["sgm_wk_tot"], 3)),
        ("DPMutAllDPSpeedup", fmt_f(c_all["dp_speedup"], 2)),
        ("DPMutAllETESpeedup", fmt_f(c_all["e2e_speedup"], 2)),
        ("DPMutOneSecN", fmt_int(c_1s["N"])),
        ("DPMutOneSecWeakZero", str(c_1s["n_weak_empty_residual"])),
        ("DPMutOneSecRawSGM", fmt_f(c_1s["sgm_raw_dp"], 3)),
        ("DPMutOneSecWeakTotSGM", fmt_f(c_1s["sgm_wk_tot"], 3)),
        ("DPMutOneSecETESpeedup", fmt_f(c_1s["e2e_speedup"], 2)),
        # Guard ablation (55 instances)
        ("DPGuardTotal", str(len(guard))),
        ("DPGuardQPLIBRawOpt", str(gstats(g_qplib, "raw")[0])),
        ("DPGuardQPLIBVanOpt", str(gstats(g_qplib, "weak_vanilla")[0])),
        ("DPGuardQPLIBVanLost", str(gstats(g_qplib, "weak_vanilla")[2])),
        ("DPGuardQPLIBThinOpt", str(gstats(g_qplib, "weak_thin_guard")[0])),
        ("DPGuardQPLIBThinTriggered", str(gstats(g_qplib, "weak_thin_guard")[3])),
        ("DPGuardMINLPVanOpt", str(gstats(g_minlp, "weak_vanilla")[0])),
        ("DPGuardMINLPHubThinOpt", str(gstats(g_minlp, "weak_hub_and_thin_guard")[0])),
        ("DPGuardMINLPThinTriggered", str(gstats(g_minlp, "weak_thin_guard")[3])),
        ("DPGuardMINLPHubTriggered", str(gstats(g_minlp, "weak_hub_and_thin_guard")[4])),
        # Deduplicated catalogue counts (relative to parent census)
        ("DPSweepNoFlagTotal", fmt_int(dedup["sweep_total_without_catalog_flag"])),
        ("DPCensusOverlap", fmt_int(dedup["overlap_with_parent_census"])),
        ("DPPlantedOutsideCensus", fmt_int(dedup["outside_census_planted"])),
        ("DPNewNonPlantedOutsideCensus", fmt_int(dedup["outside_census_non_planted"])),
        ("DPNewOutsideRawRetained", fmt_int(dedup["outside_census_non_planted_raw_retained"])),
        ("DPNewOutsideWeakRetained", fmt_int(dedup["outside_census_non_planted_weak_retained"])),
        ("DPNewExactIntOutsideCensus", fmt_int(dedup["outside_census_non_planted_exact_int"])),
        ("DPNewFloatOutsideCensus", fmt_int(dedup["outside_census_non_planted_float_or_rounded"])),
        ("DPNewRoundedVEOutsideCensus", fmt_int(dedup["outside_census_non_planted_rounded_ve"])),
        ("DPOverlapExactIntMatch", fmt_int(dedup["overlap_exact_int_exact_matches"])),
        ("DPOverlapRoundedEmptyMatch", str(dedup["overlap_rounded_empty_exact_matches"])),
        ("DPOverlapFloatVEComparable", str(dedup["overlap_float_ve_comparable"])),
        ("DPOverlapFloatVEDisagree", str(dedup["overlap_float_ve_disagreements_count"])),
    ]

    # Validate macros against canonical authored files in script_dir BEFORE writing
    if not args.skip_macro_check:
        defined = {k for k, _ in macros} | {"DPTableDir"}
        scan_files = [
            os.path.join(script_dir, "dp_synergy_subsection.tex"),
            os.path.join(script_dir, "dp_synergy_supplement.tex"),
            os.path.join(script_dir, "BRIDGE_EDITS.md"),
            os.path.join(script_dir, "tables", "table_dp_collection.tex"),
            os.path.join(script_dir, "tables", "table_dp_speedup.tex"),
            os.path.join(script_dir, "tables", "table_dp_guard_ablation.tex"),
        ]
        blob = ""
        for p in scan_files:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Expected authored file missing: {p}")
            with open(p, encoding="utf-8") as f:
                blob += "\n" + f.read()
        used = set(re.findall(r"\\(DP[A-Za-z]+)", blob))
        unused = sorted(defined - used)
        undefined = sorted(used - defined)
        if undefined:
            raise ValueError(f"Undefined DP macros referenced: {undefined}")
        if unused:
            raise ValueError(f"Unused DP macros emitted: {unused}")

    args.out_dir = args.out_dir or script_dir
    os.makedirs(args.out_dir, exist_ok=True)
    if args.recompute_dedup:
        tmp_dedup = dedup_path + ".tmp"
        with open(tmp_dedup, "w", encoding="utf-8") as f:
            json.dump(dedup, f, indent=2)
            f.write("\n")
        os.replace(tmp_dedup, dedup_path)
    macros_path = os.path.join(args.out_dir, "dp_synergy_macros.tex")
    metrics_source_comment = (
        "%   * --sweep-dir recomputed metrics (override of results/dp_synergy_computed_metrics.json)\n"
        if args.sweep_dir
        else "%   * results/dp_synergy_computed_metrics.json\n"
    )
    with open(macros_path, "w", encoding="utf-8") as f:
        f.write("% ==============================================================================\n")
        f.write("% dp_synergy_macros.tex\n")
        f.write("% Deterministically generated by generate_dp_synergy_latex.py from:\n")
        f.write("%   * results/qubolib_dp_study_summary.json\n")
        f.write(metrics_source_comment)
        f.write("%   * results/thin_level_hub_guard_results.json\n")
        f.write("%   * results/dp_synergy_census_dedup.json\n")
        f.write("% ==============================================================================\n")
        f.write("\\providecommand{\\DPTableDir}{tables}\n")
        for k, v in macros:
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # Table 1: Single-value cells, clean booktabs spanners, 1 pooled planted control row
    def col_row(label, b):
        return (
            f"{label} & {fmt_int(b['N'])} & {fmt_int(b['raw_opt'])} & {fmt_int(b['str_opt'])} & "
            f"{fmt_int(b['wk_opt'])} & {fmt_int(b['wk_zero'])} & "
            f"{fmt_int(b['wk_unlocked'])} & {fmt_int(b['wk_unlocked_dp'])} & {fmt_int(b['raw_only_vs_wk'])} \\\\"
        )

    t1_lines = [
        "% Auto-generated by generate_dp_synergy_latex.py",
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        " & & & & \\multicolumn{2}{c}{Weak} & \\multicolumn{3}{c}{Weak vs.\\ Raw} \\\\",
        "\\cmidrule(lr){5-6}\\cmidrule(l){7-9}",
        "Collection & $N$ & Raw & Strong & Solved & Empty & Gained & Residual DP & Lost \\\\",
        "\\midrule",
        col_row("\\texttt{MINLPLib}", bc["minlplib"]),
        col_row("\\texttt{QPLIB}", bc["qplib"]),
        col_row("\\texttt{QOBLIB}", bc["qoblib"]),
        col_row("\\texttt{MQLib}", bc["mqlib"]),
        "\\midrule",
        col_row("\\textbf{Non-planted total}", nb),
        col_row("Planted XORSAT", planted),
        "\\midrule",
        col_row("\\textbf{All tested}", ab),
        "\\bottomrule",
        "\\end{tabular}",
    ]

    # Table 2: Runtime summary (Supplementary Material; Peak states column omitted)
    def spd_row(label, st):
        return (
            f"{label} & {fmt_int(st['N'])} & {fmt_int(st['n_weak_empty_residual'])} & "
            f"{st['sgm_raw_dp']:.3f} & {st['sgm_wk_dp']:.3f} & {st['sgm_wk_tot']:.3f} & "
            f"{st['dp_speedup']:.2f}$\\times$ & {st['e2e_speedup']:.2f}$\\times$ \\\\"
        )

    t2_lines = [
        "% Auto-generated by generate_dp_synergy_latex.py",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        " & & & \\multicolumn{3}{c}{Shifted geom.\\ mean (s)} & \\multicolumn{2}{c}{Ratio (Raw / Weak)} \\\\",
        "\\cmidrule(lr){4-6}\\cmidrule(l){7-8}",
        "Cumulative subset & $N$ & Weak empty & Raw DP & Weak DP & Weak total & DP & Total \\\\",
        "\\midrule",
        spd_row("All jointly solved", c_all),
        spd_row("Raw DP $\\ge 0.01$~s", c_10ms),
        spd_row("Raw DP $\\ge 0.50$~s", c_500ms),
        spd_row("Raw DP $\\ge 1.00$~s", c_1s),
        "\\bottomrule",
        "\\end{tabular}",
    ]

    # Table 3: Compact guard ablation with split Triggered (Thin / Hub) columns and --- for disabled rules
    def g_row(grp_label, sub, cfg_label, cfg_key, thin_on, hub_on):
        opt, gained, lost, thin_t, hub_t = gstats(sub, cfg_key)
        if cfg_key == "raw":
            return f"{grp_label} & {cfg_label} & {opt}/{len(sub)} & --- & --- & --- & --- \\\\"
        t_cell = str(thin_t) if thin_on else "---"
        h_cell = str(hub_t) if hub_on else "---"
        return f"{grp_label} & {cfg_label} & {opt}/{len(sub)} & {gained} & {lost} & {t_cell} & {h_cell} \\\\"

    t3_lines = [
        "% Auto-generated by generate_dp_synergy_latex.py",
        "\\begin{tabular}{@{}llrrrrr@{}}",
        "\\toprule",
        " & & & & & \\multicolumn{2}{c}{Triggered} \\\\",
        "\\cmidrule(l){6-7}",
        "Collection & Configuration & Solved & Gained & Lost & Thin & Hub \\\\",
        "\\midrule",
        g_row(f"\\texttt{{QPLIB}} ({len(g_qplib)})", g_qplib, "Raw", "raw", False, False),
        g_row("", g_qplib, "Weak", "weak_vanilla", False, False),
        g_row("", g_qplib, "Weak + thin-level guard", "weak_thin_guard", True, False),
        g_row("", g_qplib, "Hub fix + Weak + thin-level guard", "weak_hub_and_thin_guard", True, True),
        "\\midrule",
        g_row(f"\\texttt{{MINLPLib}} ({len(g_minlp)})", g_minlp, "Raw", "raw", False, False),
        g_row("", g_minlp, "Weak", "weak_vanilla", False, False),
        g_row("", g_minlp, "Weak + thin-level guard", "weak_thin_guard", True, False),
        g_row("", g_minlp, "Hub fix + Weak + thin-level guard", "weak_hub_and_thin_guard", True, True),
        "\\bottomrule",
        "\\end{tabular}",
    ]

    tables_dir = os.path.join(args.out_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    for fn, lines in [
        ("dp_collection_table.tex", t1_lines),
        ("dp_speedup_table.tex", t2_lines),
        ("dp_guard_ablation_table.tex", t3_lines),
    ]:
        with open(os.path.join(tables_dir, fn), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    print(f"Wrote {len(macros)} macros to {macros_path} and 3 tabular bodies to {tables_dir}")


if __name__ == "__main__":
    main()
