#!/usr/bin/env python3
"""
Deterministically generates LaTeX macros (dp_synergy_macros.tex) and booktabs tables
(dp_synergy_tables.tex and tables/*.tex) for the preprocessing-plus-DP synergy subsection of
qubo-preprocessing-benchmarks, using only frozen repository artifacts by default.
"""
import argparse
import csv
import glob
import gzip
import json
import math
import os


def fmt_int(v: int) -> str:
    return f"{int(v):,}"


def fmt_f(v: float, nd: int = 2) -> str:
    return f"{float(v):.{nd}f}"


def sgm(vals, shift=0.01):
    return math.exp(sum(math.log(max(0.0, v) + shift) for v in vals) / len(vals)) - shift


def is_opt(m):
    return str(m.get("status", "")).startswith("OPTIMAL")


def compute_metrics_from_sweep(sweep_path: str, census_tsv: str) -> dict:
    recs = {}
    if os.path.isfile(sweep_path):
        paths = [sweep_path]
    else:
        paths = sorted(glob.glob(os.path.join(sweep_path, "*.jsonl"))) + sorted(
            glob.glob(os.path.join(sweep_path, "*.jsonl.gz"))
        )
    for p in paths:
        opener = gzip.open if p.endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as f:
            for l in f:
                s = l.strip()
                if s:
                    r = json.loads(s)
                    recs[int(r["instance_id"])] = r
    if len(recs) != 3975:
        raise ValueError(f"Expected 3975 sweep records from {sweep_path}, got {len(recs)}")

    col_of = {}
    with open(census_tsv, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            col_of[int(row["instance_id"])] = row["collection"]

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
                # Geometric mean of max(1, peak_states) (empty-residual closures floored to 1)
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

    ap = argparse.ArgumentParser(description="Generate LaTeX macros and tables for the DP synergy study.")
    ap.add_argument("--results-dir", default=os.path.join(repo_root, "results"))
    ap.add_argument("--witness-summary", default=os.path.join(repo_root, "witnesses/qubolib/qubolib_witness_summary.json"))
    ap.add_argument("--out-dir", default=script_dir)
    ap.add_argument("--sweep-dir", default=None, help="Optional raw sweep .jsonl.gz file or JSONL directory to recompute metrics from scratch")
    ap.add_argument("--census-tsv", default=None, help="Optional frozen cohort/census TSV (defaults to results/qubolib_dp_sweep_cohort_ids.tsv when --sweep-dir is set)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    summary = json.load(open(os.path.join(args.results_dir, "qubolib_dp_study_summary.json"), encoding="utf-8"))
    qubo_w = json.load(open(args.witness_summary, encoding="utf-8"))
    guard = json.load(open(os.path.join(args.results_dir, "thin_level_hub_guard_results.json"), encoding="utf-8"))
    qplib11 = [
        json.loads(l)
        for l in open(os.path.join(args.results_dir, "qplib_open11_exact_openmp.jsonl"), encoding="utf-8")
        if l.strip()
    ]
    qplib11.sort(key=lambda r: r["n"])

    if args.sweep_dir:
        census_tsv = args.census_tsv or os.path.join(args.results_dir, "qubolib_dp_sweep_cohort_ids.tsv")
        if not os.path.isfile(census_tsv):
            raise ValueError(f"Missing cohort/census TSV {census_tsv} required for --sweep-dir recomputation")
        computed = compute_metrics_from_sweep(args.sweep_dir, census_tsv)
    else:
        computed = json.load(open(os.path.join(args.results_dir, "dp_synergy_computed_metrics.json"), encoding="utf-8"))

    c_all = computed["strata"]["all"]
    c_10ms = computed["strata"]["10ms"]
    c_500ms = computed["strata"]["500ms"]
    c_1s = computed["strata"]["1s"]

    qplib_ids = set(range(5808, 5831))
    minlp_ids = set(range(6264, 6293))
    other_ids = {8928, 9230, 9242}
    g_qplib = [r for r in guard if r["instance_id"] in qplib_ids]
    g_minlp = [r for r in guard if r["instance_id"] in minlp_ids]
    g_other = [r for r in guard if r["instance_id"] in other_ids]

    def gstats(sub, cfg):
        opt = sum(1 for r in sub if is_opt(r[cfg]))
        reg = sum(1 for r in sub if is_opt(r["raw"]) and not is_opt(r[cfg]))
        unlk = sum(1 for r in sub if (not is_opt(r["raw"])) and is_opt(r[cfg]))
        mean_n = sum(r[cfg]["n"] for r in sub) / len(sub)
        return opt, unlk, reg, mean_n

    ab = summary["all_bucket"]
    nb = summary["non_arxiv_bucket"]
    bc = summary["by_col"]

    macros = [
        ("DPCohortTotal", fmt_int(ab["N"])),
        ("DPCohortTotalRuns", fmt_int(ab["N"] * 3)),
        ("DPNonArxivTotal", fmt_int(nb["N"])),
        ("DPArxivTotal", fmt_int(ab["N"] - nb["N"])),
        ("DPPrepBudgetSec", "5.0"),
        ("DPTimeLimitSec", "6.0"),
        ("DPVEMaxWidth", "22"),
        ("DPPrunedMaxFW", "48"),
        ("DPVerifyFailures", str(summary["audit"]["verify_failures"])),
        ("DPCrossModeMismatches", str(summary["audit"]["cross_mode_exact_mismatches"])),
        ("DPCatalogueConflicts", str(summary["audit"]["qubolib_opt_conflicts"])),
        # Non-arXiv totals
        ("DPNonArxivRawOpt", fmt_int(nb["raw_opt"])),
        ("DPNonArxivRawVE", fmt_int(nb["raw_ve"])),
        ("DPNonArxivRawDense", fmt_int(nb["raw_dense"])),
        ("DPNonArxivRawPruned", fmt_int(nb["raw_pruned"])),
        ("DPNonArxivStrongOpt", fmt_int(nb["str_opt"])),
        ("DPNonArxivStrongZero", fmt_int(nb["str_zero"])),
        ("DPNonArxivStrongDP", fmt_int(nb["str_dp"])),
        ("DPNonArxivStrongUnlocked", fmt_int(nb["str_unlocked"])),
        ("DPNonArxivStrongUnlockedDP", fmt_int(nb["str_unlocked_dp"])),
        ("DPNonArxivStrongNetOverRaw", fmt_int(nb["str_opt"] - nb["raw_opt"])),
        ("DPNonArxivWeakOpt", fmt_int(nb["wk_opt"])),
        ("DPNonArxivWeakZero", fmt_int(nb["wk_zero"])),
        ("DPNonArxivWeakDP", fmt_int(nb["wk_dp"])),
        ("DPNonArxivWeakUnlocked", fmt_int(nb["wk_unlocked"])),
        ("DPNonArxivWeakUnlockedDP", fmt_int(nb["wk_unlocked_dp"])),
        ("DPNonArxivWeakNetOverRaw", fmt_int(nb["wk_opt"] - nb["raw_opt"])),
        ("DPNonArxivWeakNetOverStrong", fmt_int(nb["wk_opt"] - nb["str_opt"])),
        ("DPNonArxivRawOnly", fmt_int(nb["raw_only_vs_wk"])),
        ("DPNonArxivUnionOpt", fmt_int(nb["union_opt"])),
        # All-cohort totals
        ("DPAllRawOpt", fmt_int(ab["raw_opt"])),
        ("DPAllStrongOpt", fmt_int(ab["str_opt"])),
        ("DPAllStrongZero", fmt_int(ab["str_zero"])),
        ("DPAllStrongDP", fmt_int(ab["str_dp"])),
        ("DPAllWeakOpt", fmt_int(ab["wk_opt"])),
        ("DPAllWeakZero", fmt_int(ab["wk_zero"])),
        ("DPAllWeakDP", fmt_int(ab["wk_dp"])),
        ("DPAllUnionOpt", fmt_int(ab["union_opt"])),
        ("DPAllWithQPLIBOpenMPOpt", fmt_int(ab["union_opt"] + 6)),
        # Weak vs Strong delta
        ("DPWeakOnlyOverStrong", fmt_int(computed["wk_beats_str"])),
        ("DPWeakOnlyOverStrongZero", fmt_int(computed["wk_beats_str_zero"])),
        ("DPWeakOnlyOverStrongDP", fmt_int(computed["wk_beats_str_dp"])),
        ("DPStrongOnlyOverWeak", fmt_int(computed["str_beats_wk"])),
        # Width reduction among Weak-reduced non-arXiv instances
        ("DPNonArxivWeakReduced", fmt_int(computed["na_reduced"])),
        ("DPNonArxivWidthDropped", fmt_int(computed["na_w_drop"])),
        ("DPNonArxivWidthDroppedPct", f"{100.0 * computed['na_w_drop'] / computed['na_reduced']:.1f}\\%"),
        ("DPNonArxivWidthUnchanged", fmt_int(computed["na_w_same"])),
        ("DPNonArxivWidthIncreased", fmt_int(computed["na_w_inc"])),
        # Hub peeling
        ("DPHubFixedRawCount", fmt_int(computed["hub_fixed_raw_total"])),
        ("DPHubFixedRawOpt", fmt_int(computed["hub_fixed_raw_opt"])),
        # Speedups & state compression (Weak vs Raw mutually solved across full 3,975 cohort)
        ("DPMutAllN", fmt_int(c_all["N"])),
        ("DPMutAllDPSpeedup", fmt_f(c_all["dp_speedup"], 2)),
        ("DPMutAllStateComp", fmt_f(c_all["state_comp"], 2)),
        ("DPMutAllWeakTotSGM", fmt_f(c_all["sgm_wk_tot"], 3)),
        ("DPMutTenMsN", fmt_int(c_10ms["N"])),
        ("DPMutTenMsDPSpeedup", fmt_f(c_10ms["dp_speedup"], 2)),
        ("DPMutTenMsStateComp", fmt_f(c_10ms["state_comp"], 2)),
        ("DPMutHalfSecN", fmt_int(c_500ms["N"])),
        ("DPMutHalfSecDPSpeedup", fmt_f(c_500ms["dp_speedup"], 2)),
        ("DPMutHalfSecStateComp", fmt_f(c_500ms["state_comp"], 2)),
        ("DPMutOneSecN", fmt_int(c_1s["N"])),
        ("DPMutOneSecWeakZero", str(c_1s["n_weak_empty_residual"])),
        ("DPMutOneSecRawSGM", fmt_f(c_1s["sgm_raw_dp"], 3)),
        ("DPMutOneSecWeakDPSGM", fmt_f(c_1s["sgm_wk_dp"], 3)),
        ("DPMutOneSecWeakTotSGM", fmt_f(c_1s["sgm_wk_tot"], 3)),
        ("DPMutOneSecDPSpeedup", fmt_f(c_1s["dp_speedup"], 2)),
        ("DPMutOneSecETESpeedup", fmt_f(c_1s["e2e_speedup"], 2)),
        ("DPMutOneSecStateComp", fmt_f(c_1s["state_comp"], 2)),
        # New QUBOLib optimal statuses & verified incumbent improvements
        ("DPNewProofsSweepTotal", fmt_int(ab["new_cat_proofs_any"])),
        ("DPNewProofsSweepNonArxiv", fmt_int(nb["new_cat_proofs_any"])),
        ("DPNewProofsSweepBeyondZero", fmt_int(ab["new_cat_proofs_beyond_zero"])),
        ("DPNewProofsTotal", fmt_int(qubo_w.get("total_new_solver_optimal_statuses", qubo_w.get("total_new_catalogue_proofs")))),
        ("DPNewProofsNonArxiv", fmt_int(qubo_w.get("solver_optimal_statuses_non_arxiv", qubo_w.get("new_proofs_non_arxiv")))),
        ("DPNewProofsArxiv", fmt_int(qubo_w.get("exact_integer_proofs_arxiv", qubo_w.get("new_proofs_arxiv")))),
        ("DPNewProofsBeyondZero", fmt_int(qubo_w.get("statuses_beyond_zero_residual", qubo_w.get("new_proofs_beyond_zero_residual")))),
        ("DPNewProofsExactIntNonArxiv", fmt_int(qubo_w.get("exact_integer_proofs_non_arxiv", qubo_w.get("new_proofs_strict_exact_int_non_arxiv")))),
        ("DPNewProofsFloatVENonArxiv", fmt_int(qubo_w.get("continuous_weight_statuses_non_arxiv", qubo_w.get("new_proofs_float64_ve_non_arxiv")))),
        ("DPIncumbentImprovementsTotal", fmt_int(qubo_w["total_strict_incumbent_improvements"])),
        ("DPIncumbentImprovementsSweep", fmt_int(qubo_w["total_strict_incumbent_improvements"] - 3)),
        ("DPIncumbentImprovementsQPLIB", "3"),
        # Open QPLIB OpenMP proofs
        ("DPQPLIBOpenTotal", str(len(qplib11))),
        ("DPQPLIBOpenExtraOverSweep", "6"),
        ("DPQPLIBOpenThreads", str(qplib11[0]["threads"])),
        ("DPQPLIBOpenWallSec", fmt_f(sum(r["total_s"] for r in qplib11), 1)),
        ("DPQPLIBMaxOptObj", "1,198"),
        ("DPQPLIBMaxPrevObj", "1,190"),
        # Guard ablation (55 instances: 23 QPLIB + 29 MINLPLib + 3 MQLib)
        ("DPGuardTotal", str(len(guard))),
        ("DPGuardOtherTotal", str(len(g_other))),
        ("DPGuardQPLIBRawOpt", str(gstats(g_qplib, "raw")[0])),
        ("DPGuardQPLIBVanOpt", str(gstats(g_qplib, "weak_vanilla")[0])),
        ("DPGuardQPLIBVanReg", str(gstats(g_qplib, "weak_vanilla")[2])),
        ("DPGuardQPLIBThinOpt", str(gstats(g_qplib, "weak_thin_guard")[0])),
        ("DPGuardQPLIBThinReg", str(gstats(g_qplib, "weak_thin_guard")[2])),
        ("DPGuardMINLPRawOpt", str(gstats(g_minlp, "raw")[0])),
        ("DPGuardMINLPVanOpt", str(gstats(g_minlp, "weak_vanilla")[0])),
        ("DPGuardMINLPHubThinOpt", str(gstats(g_minlp, "weak_hub_and_thin_guard")[0])),
        ("DPGuardMINLPHubThinUnlocked", str(gstats(g_minlp, "weak_hub_and_thin_guard")[1])),
    ]

    macros_path = os.path.join(args.out_dir, "dp_synergy_macros.tex")
    with open(macros_path, "w", encoding="utf-8") as f:
        f.write("% ==============================================================================\n")
        f.write("% dp_synergy_macros.tex\n")
        f.write("% Deterministically generated by generate_dp_synergy_latex.py from:\n")
        f.write("%   * results/qubolib_dp_study_summary.json\n")
        f.write("%   * results/dp_synergy_computed_metrics.json\n")
        f.write("%   * results/qplib_open11_exact_openmp.jsonl\n")
        f.write("%   * results/thin_level_hub_guard_results.json\n")
        f.write("%   * witnesses/qubolib/qubolib_witness_summary.json\n")
        f.write("% ==============================================================================\n")
        f.write("\\providecommand{\\DPTableDir}{tables}\n")
        for k, v in macros:
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # Table 1: Collection-level closures (house casing matching manuscript.tex)
    def col_row(label, b, extra_note=""):
        return (
            f"{label} & {fmt_int(b['N'])} & {fmt_int(b['raw_opt'])} & "
            f"{fmt_int(b['str_opt'])} ({fmt_int(b['str_zero'])}+{fmt_int(b['str_dp'])}) & "
            f"{fmt_int(b['wk_opt'])} ({fmt_int(b['wk_zero'])}+{fmt_int(b['wk_dp'])}) & "
            f"{fmt_int(b['wk_unlocked'])} ({fmt_int(b['wk_unlocked_dp'])}) & "
            f"{fmt_int(b['raw_only_vs_wk'])} & "
            f"{fmt_int(b['new_cat_proofs_any'])}{extra_note} ({fmt_int(b['new_cat_proofs_beyond_zero'])}) \\\\"
        )

    t1_lines = [
        "% Auto-generated by generate_dp_synergy_latex.py",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "Collection & $N$ & Raw & Strong (0+DP) & Weak (0+DP) & Weak Unl. & Raw-Only & New Opt. \\\\",
        "\\midrule",
        col_row("\\texttt{MINLPLib}", bc["minlplib"]),
        col_row("\\texttt{QPLIB}$^{\\dagger}$", bc["qplib"], "$^{\\dagger}$"),
        col_row("\\texttt{QOBLIB}", bc["qoblib"]),
        col_row("\\texttt{MQLib}", bc["mqlib"]),
        "\\midrule",
        col_row("\\textbf{Non-arXiv subtotal}", nb),
        col_row("\\texttt{arXiv-1903-10928-3r3x}", bc["arXiv-1903-10928-3r3x"]),
        col_row("\\texttt{arXiv-1903-10928-5r5x}", bc["arXiv-1903-10928-5r5x"]),
        col_row("\\texttt{arXiv-2103-08464-3r3x}", bc["arXiv-2103-08464-3r3x"]),
        "\\midrule",
        col_row("\\textbf{Sweep total}", ab),
        "\\bottomrule",
        "\\end{tabular}",
    ]

    # Table 2: Speedup & state-compression by Raw DP difficulty threshold (Weak vs Raw)
    t2_lines = [
        "% Auto-generated by generate_dp_synergy_latex.py",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        "Mutually Solved Stratum & $N$ & Raw DP (s) & Weak DP (s) & Weak Tot. (s) & DP Speedup & State Comp. \\\\",
        "\\midrule",
        f"All mutually solved & {fmt_int(c_all['N'])} & {c_all['sgm_raw_dp']:.3f} & {c_all['sgm_wk_dp']:.3f} & {c_all['sgm_wk_tot']:.3f} & {c_all['dp_speedup']:.2f}$\\times$ & {c_all['state_comp']:.2f}$\\times$ \\\\",
        f"Raw DP $\\ge 0.01$~s & {fmt_int(c_10ms['N'])} & {c_10ms['sgm_raw_dp']:.3f} & {c_10ms['sgm_wk_dp']:.3f} & {c_10ms['sgm_wk_tot']:.3f} & {c_10ms['dp_speedup']:.2f}$\\times$ & {c_10ms['state_comp']:.2f}$\\times$ \\\\",
        f"Raw DP $\\ge 0.50$~s & {fmt_int(c_500ms['N'])} & {c_500ms['sgm_raw_dp']:.3f} & {c_500ms['sgm_wk_dp']:.3f} & {c_500ms['sgm_wk_tot']:.3f} & {c_500ms['dp_speedup']:.2f}$\\times$ & {c_500ms['state_comp']:.2f}$\\times$ \\\\",
        f"Raw DP $\\ge 1.00$~s & {fmt_int(c_1s['N'])} & {c_1s['sgm_raw_dp']:.3f} & {c_1s['sgm_wk_dp']:.3f} & {c_1s['sgm_wk_tot']:.3f} & {c_1s['dp_speedup']:.2f}$\\times$ & {c_1s['state_comp']:.2f}$\\times$ \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]

    # Table 3: Thin-level guard & pre-preprocessing zero-field hub-gauge ablation (all 55 instances!)
    def g_row(grp_label, sub, cfg_label, cfg_key):
        opt, unlk, reg, mn = gstats(sub, cfg_key)
        return f"{grp_label} & {cfg_label} & {opt}/{len(sub)} & {unlk} & {reg} & {mn:,.1f} \\\\"

    t3_lines = [
        "% Auto-generated by generate_dp_synergy_latex.py",
        "\\begin{tabular}{@{}llrrrr@{}}",
        "\\toprule",
        "Cohort & Configuration & Optimal & Unlocked & Raw Regr. & Mean $n_{\\mathrm{res}}$ \\\\",
        "\\midrule",
        g_row("\\texttt{QPLIB} (23)", g_qplib, "Raw + DP", "raw"),
        g_row("", g_qplib, "Weak (vanilla) + DP", "weak_vanilla"),
        g_row("", g_qplib, "Weak + thin-level guard + DP", "weak_thin_guard"),
        g_row("", g_qplib, "Hub gauge + Weak + thin-level guard + DP", "weak_hub_and_thin_guard"),
        "\\midrule",
        g_row("\\texttt{MINLPLib} (29)", g_minlp, "Raw + DP", "raw"),
        g_row("", g_minlp, "Weak (vanilla) + DP", "weak_vanilla"),
        g_row("", g_minlp, "Weak + thin-level guard + DP", "weak_thin_guard"),
        g_row("", g_minlp, "Hub gauge + Weak + thin-level guard + DP", "weak_hub_and_thin_guard"),
        "\\midrule",
        g_row("\\texttt{MQLib} Raw-only (3)", g_other, "Raw + DP", "raw"),
        g_row("", g_other, "Weak (vanilla) + DP", "weak_vanilla"),
        g_row("", g_other, "Weak + thin-level guard + DP", "weak_thin_guard"),
        g_row("", g_other, "Hub gauge + Weak + thin-level guard + DP", "weak_hub_and_thin_guard"),
        "\\bottomrule",
        "\\end{tabular}",
    ]

    # Table 4: Open QPLIB sporttournament30..50 double-pass exact closures (edge count |E|)
    t4_lines = [
        "% Auto-generated by generate_dp_synergy_latex.py",
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        "Instance & Alias & $n$ & $|E|$ & Prev. Best & Exact Opt. & $\\Delta$ & Wall (s) \\\\",
        "\\midrule",
    ]
    for r in qplib11:
        delta = int(round(r["exact_opt"] - r["qubolib_best"]))
        dstr = f"+{delta}" if delta > 0 else "0"
        nm_tex = r["name"].replace(".qplib", "").replace("_", "\\_")
        al_tex = r["alias"].replace("_", "\\_")
        t4_lines.append(
            f"\\texttt{{{nm_tex}}} & \\texttt{{{al_tex}}} & {fmt_int(r['n'])} & {fmt_int(r['m'])} & "
            f"{fmt_int(int(round(r['qubolib_best'])))} & {fmt_int(int(round(r['exact_opt'])))} & "
            f"{dstr} & {r['total_s']:.2f} \\\\"
        )
    t4_lines += ["\\bottomrule", "\\end{tabular}"]

    tables_dir = os.path.join(args.out_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    for fn, lines in [
        ("dp_collection_table.tex", t1_lines),
        ("dp_speedup_table.tex", t2_lines),
        ("dp_guard_ablation_table.tex", t3_lines),
        ("dp_qplib_open11_table.tex", t4_lines),
    ]:
        with open(os.path.join(tables_dir, fn), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    # Individual table environment wrappers (one prose sentence per line in EVERY caption!)
    wrappers = {
        "table_dp_collection.tex": (
            "\\begin{table}[tbp]\n\\centering\n"
            "\\caption{%\n"
            "Exact closures without branch-and-bound search across \\DPCohortTotal{} frozen \\texttt{QUBOLib.jl} instances under Raw, Strong, and Weak \\texttt{QUBOPreprocessing.jl} (\\DPPrepBudgetSec{}~s soft preparation target) followed by the unified DP engine (\\DPTimeLimitSec{}~s cap).\n"
            "Strong and Weak totals split empty-residual closures (\\texttt{OPTIMAL\\_PREPROCESSED}) and nontrivial DP closures (0+DP).\n"
            "Weak Unl.\\ counts instances unsolved under Raw that Weak closes, with nontrivial DP unlocks in parentheses.\n"
            "Raw-Only counts instances closed under Raw that vanilla Weak does not close within the time limits.\n"
            "New Opt.\\ counts solver-certified optimal statuses on entries lacking a \\texttt{proven\\_optimal = 1} record in \\texttt{index.db}, with the count beyond empty-residual closures in parentheses.\n"
            "$^{\\dagger}$Six additional open \\texttt{QPLIB} instances are closed by checkpointed-traceback OpenMP frontier DP in \\Cref{tab:dp-qplib-open11}, raising \\texttt{QPLIB} new optimal statuses to 11 and the combined total to \\DPNewProofsTotal{} (\\DPNewProofsBeyondZero{} beyond empty residuals).\n"
            "}\\label{tab:dp-collection}\n"
            "\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
            "\\input{\\DPTableDir/dp_collection_table.tex}\n\\end{table}\n"
        ),
        "table_dp_speedup.tex": (
            "\\begin{table}[tbp]\n\\centering\n"
            "\\caption{%\n"
            "Shifted geometric mean (SGM, 0.01~s shift for sub-second DP timings, contrasting with the 1~s shift in \\Cref{tab:deadline-exact}) runtimes and geometric-mean peak DP state compression on mutually solved Raw and Weak instances from the full \\DPCohortTotal{}-instance cohort across increasing Raw DP difficulty thresholds.\n"
            "Weak Tot.\\ reports the shifted geometric mean of combined \\texttt{QUBOPreprocessing.jl} preparation time and downstream DP runtime.\n"
            "Empty-residual closures under Weak have zero DP states and are floored to 1 state when computing geometric-mean state compression.\n"
            "}\\label{tab:dp-speedup}\n"
            "\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\input{\\DPTableDir/dp_speedup_table.tex}\n\\end{table}\n"
        ),
        "table_dp_guard_ablation.tex": (
            "\\begin{table}[tbp]\n\\centering\n"
            "\\caption{%\n"
            "Single-process ablation of the $O(n + |E|)$ thin-level preprocessing guard and pre-preprocessing exact zero-field hub gauge fixing across all \\DPGuardTotal{} target instances (23 \\texttt{QPLIB}, 29 \\texttt{MINLPLib}, and the \\DPGuardOtherTotal{} remaining \\texttt{MQLib} Raw-only regressions) under the \\DPPrepBudgetSec{}~s preparation and \\DPTimeLimitSec{}~s DP caps.\n"
            "Mean $n_{\\mathrm{res}}$ denotes the arithmetic mean residual variable count entering DP across each cohort.\n"
            "Unlike the six-shard sweep in \\Cref{tab:dp-collection}, single-process execution lets \\texttt{QPLIB\\_3838} finish in 4.90~s under Raw, raising Raw \\texttt{QPLIB} closures from 9/23 to 10/23 and vanilla Weak regressions from 7 to 8.\n"
            "Every returned optimal witness agrees across configurations with zero exact verification errors.\n"
            "}\\label{tab:dp-guard-ablation}\n"
            "\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\input{\\DPTableDir/dp_guard_ablation_table.tex}\n\\end{table}\n"
        ),
        "table_dp_qplib_open11.tex": (
            "\\begin{table}[tbp]\n\\centering\n"
            "\\caption{%\n"
            "Double-pass exact optimality certificates for all \\DPQPLIBOpenTotal{} open \\texttt{QPLIB} \\texttt{sporttournament30--50} maximization instances obtained by checkpointed-traceback spin-symmetric frontier DP across \\DPQPLIBOpenThreads{} OpenMP threads in under 750~MiB RAM.\n"
            "Columns report variable count $n$, edge count $|E|$, previous stored \\texttt{QUBOLib.jl} best-known value (Prev.\\ Best), certified exact optimum (Exact Opt.), strict objective improvement $\\Delta$, and combined forward-pass, reversed-pass, and traceback wall time (Wall).\n"
            "Forward and reversed level traversals agree identically on every objective, and each reconstructed witness is verified in exact \\texttt{Rational\\{BigInt\\}} arithmetic on the stored native QUBO.\n"
            "}\\label{tab:dp-qplib-open11}\n"
            "\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\input{\\DPTableDir/dp_qplib_open11_table.tex}\n\\end{table}\n"
        ),
    }

    for fn, content in wrappers.items():
        with open(os.path.join(tables_dir, fn), "w", encoding="utf-8") as f:
            f.write(content)

    # Combined wrapper file (for standalone preview or grouped inclusion)
    with open(os.path.join(args.out_dir, "dp_synergy_tables.tex"), "w", encoding="utf-8") as f:
        f.write("% Drop-in table environments for the preprocessing-plus-DP synergy subsection.\n")
        f.write("% Requires booktabs and dp_synergy_macros.tex.\n")
        f.write("% When integrating into qubo-preprocessing-benchmarks/paper/, redefine:\n")
        f.write("%   \\renewcommand{\\DPTableDir}{data/followup_dp_synergy_20261206/generated}\n\n")
        for fn in ["table_dp_collection.tex", "table_dp_speedup.tex", "table_dp_guard_ablation.tex", "table_dp_qplib_open11.tex"]:
            f.write(f"\\input{{\\DPTableDir/{fn}}}\n")

    print(f"Wrote {len(macros)} macros to {macros_path} and 4 tables + 4 wrappers to {tables_dir}")


if __name__ == "__main__":
    main()
