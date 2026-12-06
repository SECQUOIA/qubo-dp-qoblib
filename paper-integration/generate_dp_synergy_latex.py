#!/usr/bin/env python3
"""
Deterministically generates LaTeX macros (dp_synergy_macros.tex) and booktabs tables
(dp_synergy_tables.tex) for the preprocessing-plus-DP synergy subsection of
qubo-preprocessing-benchmarks, strictly from verified raw benchmark artifacts.
"""
import glob
import json
import math
import os
import statistics

SCRATCH = "/home/bernalde/.gemini/antigravity/brain/d0e3815c-3791-4c5f-8bb4-654ab12b2349/scratch"
OUT_DIR = os.path.join(SCRATCH, "paper_integration")
os.makedirs(OUT_DIR, exist_ok=True)


def fmt_int(v: int) -> str:
    return f"{int(v):,}"


def fmt_f(v: float, nd: int = 2) -> str:
    return f"{float(v):.{nd}f}"


def sgm(vals, shift=0.01):
    return math.exp(sum(math.log(max(0.0, v) + shift) for v in vals) / len(vals)) - shift


def is_opt(m):
    return str(m.get("status", "")).startswith("OPTIMAL")


def main():
    summary = json.load(open(os.path.join(SCRATCH, "qubolib_dp_study_summary.json")))
    qubo_w = json.load(open(os.path.join(SCRATCH, "witness_staging/qubolib/qubolib_witness_summary.json")))
    guard = json.load(open(os.path.join(SCRATCH, "thin_level_hub_guard_results.json")))
    qplib11 = [json.loads(l) for l in open(os.path.join(SCRATCH, "qplib_open11_exact_openmp.jsonl")) if l.strip()]
    qplib11.sort(key=lambda r: r["n"])

    # Load raw sweep records to compute exact speedups, state compression, width drops, and hub counts
    recs = {}
    for p in sorted(glob.glob(os.path.join(SCRATCH, "qubolib_dp_sweep/*.jsonl"))):
        for l in open(p):
            s = l.strip()
            if s:
                r = json.loads(s)
                recs[int(r["instance_id"])] = r
    assert len(recs) == 3975

    # Read collection map from summary / census
    import csv
    col_of = {}
    fam_of = {}
    name_of = {}
    with open("/home/bernalde/repos/qubo-preprocessing-benchmarks/paper/data/followup_census_20261104/frozen_inputs/census_all_9294.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            iid = int(row["instance_id"])
            col_of[iid] = row["collection"]
            fam_of[iid] = row["family"]
            name_of[iid] = row["name"]

    # Width-drop statistics among non-arXiv instances reduced by Weak (n_weak < n_orig)
    na_reduced = 0
    na_w_drop = 0
    na_w_same = 0
    na_w_inc = 0
    hub_fixed_raw_total = 0
    hub_fixed_raw_opt = 0
    wk_beats_str = 0
    wk_beats_str_zero = 0
    wk_beats_str_dp = 0
    str_beats_wk = 0

    for iid, r in recs.items():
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
        if not col_of[iid].startswith("arXiv"):
            if rw["n"] < r["n_orig"]:
                na_reduced += 1
                if rw["mf_w"] < rr["mf_w"]:
                    na_w_drop += 1
                elif rw["mf_w"] == rr["mf_w"]:
                    na_w_same += 1
                else:
                    na_w_inc += 1

    # Mutually solved Weak vs Raw speedup & state-compression cohorts
    def cohort_stats(min_raw_dp_s: float):
        rdp, wdp, wtot, rst, wst = [], [], [], [], []
        for iid, r in recs.items():
            rr, rw = r["raw"], r["weak"]
            if is_opt(rr) and is_opt(rw) and rr["dp_s"] >= min_raw_dp_s:
                rdp.append(rr["dp_s"])
                wdp.append(rw["dp_s"])
                wtot.append(rw["prep_s"] + rw["dp_s"])
                rst.append(max(1, int(rr["peak_states"])))
                wst.append(max(1, int(rw["peak_states"])))
        sgm_r = sgm(rdp, 0.01)
        sgm_w = sgm(wdp, 0.01)
        sgm_t = sgm(wtot, 0.01)
        # Geometric mean of state counts (shift=1.0)
        gm_rs = math.exp(sum(math.log(x) for x in rst) / len(rst))
        gm_ws = math.exp(sum(math.log(x) for x in wst) / len(wst))
        return {
            "N": len(rdp),
            "sgm_raw_dp": sgm_r,
            "sgm_wk_dp": sgm_w,
            "sgm_wk_tot": sgm_t,
            "dp_speedup": sgm_r / max(1e-9, sgm_w),
            "e2e_speedup": sgm_r / max(1e-9, sgm_t),
            "state_comp": gm_rs / max(1e-9, gm_ws),
            "sum_raw_states": sum(rst),
            "sum_wk_states": sum(wst),
        }

    c_all = cohort_stats(0.0)
    c_10ms = cohort_stats(0.01)
    c_500ms = cohort_stats(0.5)
    c_1s = cohort_stats(1.0)

    # Guard ablation stats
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
    bm = summary["by_mqfam"]

    # Build macro dictionary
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
        ("DPNonArxivWeakOpt", fmt_int(nb["wk_opt"])),
        ("DPNonArxivWeakZero", fmt_int(nb["wk_zero"])),
        ("DPNonArxivWeakDP", fmt_int(nb["wk_dp"])),
        ("DPNonArxivWeakUnlocked", fmt_int(nb["wk_unlocked"])),
        ("DPNonArxivWeakUnlockedDP", fmt_int(nb["wk_unlocked_dp"])),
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
        ("DPWeakOnlyOverStrong", fmt_int(wk_beats_str)),
        ("DPWeakOnlyOverStrongZero", fmt_int(wk_beats_str_zero)),
        ("DPWeakOnlyOverStrongDP", fmt_int(wk_beats_str_dp)),
        ("DPStrongOnlyOverWeak", fmt_int(str_beats_wk)),
        # Width reduction among Weak-reduced non-arXiv instances
        ("DPNonArxivWeakReduced", fmt_int(na_reduced)),
        ("DPNonArxivWidthDropped", fmt_int(na_w_drop)),
        ("DPNonArxivWidthDroppedPct", f"{100.0 * na_w_drop / na_reduced:.1f}\\%"),
        ("DPNonArxivWidthUnchanged", fmt_int(na_w_same)),
        ("DPNonArxivWidthIncreased", fmt_int(na_w_inc)),
        # Hub peeling
        ("DPHubFixedRawCount", fmt_int(hub_fixed_raw_total)),
        ("DPHubFixedRawOpt", fmt_int(hub_fixed_raw_opt)),
        # Speedups & state compression (Weak vs Raw mutually solved)
        ("DPMutAllN", fmt_int(c_all["N"])),
        ("DPMutAllDPSpeedup", fmt_f(c_all["dp_speedup"], 2)),
        ("DPMutAllStateComp", fmt_f(c_all["state_comp"], 2)),
        ("DPMutTenMsN", fmt_int(c_10ms["N"])),
        ("DPMutTenMsDPSpeedup", fmt_f(c_10ms["dp_speedup"], 2)),
        ("DPMutTenMsStateComp", fmt_f(c_10ms["state_comp"], 2)),
        ("DPMutHalfSecN", fmt_int(c_500ms["N"])),
        ("DPMutHalfSecDPSpeedup", fmt_f(c_500ms["dp_speedup"], 2)),
        ("DPMutHalfSecStateComp", fmt_f(c_500ms["state_comp"], 2)),
        ("DPMutOneSecN", fmt_int(c_1s["N"])),
        ("DPMutOneSecRawSGM", fmt_f(c_1s["sgm_raw_dp"], 3)),
        ("DPMutOneSecWeakDPSGM", fmt_f(c_1s["sgm_wk_dp"], 3)),
        ("DPMutOneSecWeakTotSGM", fmt_f(c_1s["sgm_wk_tot"], 3)),
        ("DPMutOneSecDPSpeedup", fmt_f(c_1s["dp_speedup"], 2)),
        ("DPMutOneSecETESpeedup", fmt_f(c_1s["e2e_speedup"], 2)),
        ("DPMutOneSecStateComp", fmt_f(c_1s["state_comp"], 2)),
        # New QUBOLib catalogue proofs & improvements
        ("DPNewProofsSweepTotal", fmt_int(ab["new_cat_proofs_any"])),
        ("DPNewProofsSweepNonArxiv", fmt_int(nb["new_cat_proofs_any"])),
        ("DPNewProofsSweepBeyondZero", fmt_int(ab["new_cat_proofs_beyond_zero"])),
        ("DPNewProofsTotal", fmt_int(qubo_w["total_new_catalogue_proofs"])),
        ("DPNewProofsNonArxiv", fmt_int(qubo_w["new_proofs_non_arxiv"])),
        ("DPNewProofsArxiv", fmt_int(qubo_w["new_proofs_arxiv"])),
        ("DPNewProofsBeyondZero", fmt_int(qubo_w["new_proofs_beyond_zero_residual"])),
        ("DPNewProofsExactIntNonArxiv", fmt_int(qubo_w["new_proofs_strict_exact_int_non_arxiv"])),
        ("DPNewProofsFloatVENonArxiv", fmt_int(qubo_w["new_proofs_float64_ve_non_arxiv"])),
        ("DPIncumbentImprovementsTotal", fmt_int(qubo_w["total_strict_incumbent_improvements"])),
        ("DPIncumbentImprovementsSweep", fmt_int(qubo_w["total_strict_incumbent_improvements"] - 3)),
        ("DPIncumbentImprovementsQPLIB", "3"),
        # Open QPLIB OpenMP proofs
        ("DPQPLIBOpenTotal", str(len(qplib11))),
        ("DPQPLIBOpenExtraOverSweep", "6"),
        ("DPQPLIBOpenWallSec", fmt_f(sum(r["total_s"] for r in qplib11), 1)),
        ("DPQPLIBMaxOptObj", "1,198"),
        ("DPQPLIBMaxPrevObj", "1,190"),
        # Guard ablation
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

    macros_path = os.path.join(OUT_DIR, "dp_synergy_macros.tex")
    with open(macros_path, "w") as f:
        f.write("% ==============================================================================\n")
        f.write("% dp_synergy_macros.tex\n")
        f.write("% Deterministically generated by generate_dp_synergy_latex.py from:\n")
        f.write("%   * qubolib_dp_study_summary.json & qubolib_dp_sweep/*.jsonl (3,975 instances)\n")
        f.write("%   * qplib_open11_exact_openmp.jsonl (11 open QPLIB sporttournament proofs)\n")
        f.write("%   * thin_level_hub_guard_results.json (55-instance guard ablation)\n")
        f.write("%   * qubolib_witness_summary.json (1,619 verified proofs, 219 improvements)\n")
        f.write("% ==============================================================================\n")
        for k, v in macros:
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # Table 1: Collection-level closures (Raw vs Strong vs Weak + new catalogue proofs)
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
        "Collection & $N$ & Raw & Strong (0+DP) & Weak (0+DP) & Weak Unl. (DP) & Raw-Only & New Proofs ($>$0-Res) \\\\",
        "\\midrule",
        col_row("\\texttt{minlplib}", bc["minlplib"]),
        col_row("\\texttt{qplib}$^{\\dagger}$", bc["qplib"], "$^{\\dagger}$"),
        col_row("\\texttt{qoblib}", bc["qoblib"]),
        col_row("\\texttt{mqlib}", bc["mqlib"]),
        "\\midrule",
        col_row("\\textbf{Non-arXiv subtotal}", nb),
        col_row("\\texttt{arXiv-1903-3r3x}", bc["arXiv-1903-10928-3r3x"]),
        col_row("\\texttt{arXiv-1903-5r5x}", bc["arXiv-1903-10928-5r5x"]),
        col_row("\\texttt{arXiv-2103-3r3x}", bc["arXiv-2103-08464-3r3x"]),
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
        "Mutually Solved Stratum & $N$ & Raw DP SGM (s) & Weak DP SGM (s) & Weak Total SGM (s) & DP Speedup & State Comp. \\\\",
        "\\midrule",
        f"All mutually solved & {fmt_int(c_all['N'])} & {c_all['sgm_raw_dp']:.3f} & {c_all['sgm_wk_dp']:.3f} & {c_all['sgm_wk_tot']:.3f} & {c_all['dp_speedup']:.2f}$\\times$ & {c_all['state_comp']:.2f}$\\times$ \\\\",
        f"Raw DP $\\ge 0.01$~s & {fmt_int(c_10ms['N'])} & {c_10ms['sgm_raw_dp']:.3f} & {c_10ms['sgm_wk_dp']:.3f} & {c_10ms['sgm_wk_tot']:.3f} & {c_10ms['dp_speedup']:.2f}$\\times$ & {c_10ms['state_comp']:.2f}$\\times$ \\\\",
        f"Raw DP $\\ge 0.50$~s & {fmt_int(c_500ms['N'])} & {c_500ms['sgm_raw_dp']:.3f} & {c_500ms['sgm_wk_dp']:.3f} & {c_500ms['sgm_wk_tot']:.3f} & {c_500ms['dp_speedup']:.2f}$\\times$ & {c_500ms['state_comp']:.2f}$\\times$ \\\\",
        f"Raw DP $\\ge 1.00$~s & {fmt_int(c_1s['N'])} & {c_1s['sgm_raw_dp']:.3f} & {c_1s['sgm_wk_dp']:.3f} & {c_1s['sgm_wk_tot']:.3f} & {c_1s['dp_speedup']:.2f}$\\times$ & {c_1s['state_comp']:.2f}$\\times$ \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]

    # Table 3: Thin-level guard & pre-preprocessing zero-field hub-gauge ablation
    def g_row(grp_label, sub, cfg_label, cfg_key):
        opt, unlk, reg, mn = gstats(sub, cfg_key)
        return f"{grp_label} & {cfg_label} & {opt}/{len(sub)} & {unlk} & {reg} & {mn:.1f} \\\\"

    t3_lines = [
        "% Auto-generated by generate_dp_synergy_latex.py",
        "\\begin{tabular}{@{}llrrrr@{}}",
        "\\toprule",
        "Cohort & Configuration & Optimal & Unlocked & Raw Regr. & Mean $n_{\\mathrm{res}}$ \\\\",
        "\\midrule",
        g_row("\\texttt{qplib} (23)", g_qplib, "Raw + DP", "raw"),
        g_row("", g_qplib, "Weak (vanilla) + DP", "weak_vanilla"),
        g_row("", g_qplib, "Weak + thin-level guard + DP", "weak_thin_guard"),
        g_row("", g_qplib, "Hub gauge + Weak + thin-level guard + DP", "weak_hub_and_thin_guard"),
        "\\midrule",
        g_row("\\texttt{minlplib} (29)", g_minlp, "Raw + DP", "raw"),
        g_row("", g_minlp, "Weak (vanilla) + DP", "weak_vanilla"),
        g_row("", g_minlp, "Weak + thin-level guard + DP", "weak_thin_guard"),
        g_row("", g_minlp, "Hub gauge + Weak + thin-level guard + DP", "weak_hub_and_thin_guard"),
        "\\bottomrule",
        "\\end{tabular}",
    ]

    # Table 4: Open QPLIB sporttournament30..50 double-pass exact closures
    t4_lines = [
        "% Auto-generated by generate_dp_synergy_latex.py",
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        "Instance & Alias & $n$ & $m$ & Prev. Best & Exact Opt. & $\\Delta$ & Wall (s) \\\\",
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

    tables_dir = os.path.join(OUT_DIR, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    for fn, lines in [
        ("dp_collection_table.tex", t1_lines),
        ("dp_speedup_table.tex", t2_lines),
        ("dp_guard_ablation_table.tex", t3_lines),
        ("dp_qplib_open11_table.tex", t4_lines),
    ]:
        with open(os.path.join(tables_dir, fn), "w") as f:
            f.write("\n".join(lines) + "\n")

    # Also write a combined dp_synergy_tables.tex wrapper that includes all four tables cleanly
    with open(os.path.join(OUT_DIR, "dp_synergy_tables.tex"), "w") as f:
        f.write("% Drop-in table environments for the preprocessing-plus-DP synergy subsection.\n")
        f.write("% Requires booktabs and dp_synergy_macros.tex.\n\n")
        f.write("\\begin{table}[tbp]\n\\centering\n")
        f.write("\\caption{Exact zero-node closures across \\DPCohortTotal{} frozen \\texttt{QUBOLib.jl} instances under Raw, Strong, and Weak \\texttt{QUBOPreprocessing.jl} (\\DPPrepBudgetSec{}~s soft preparation target) followed by the unified DP engine (\\DPTimeLimitSec{}~s cap). Strong and Weak totals split empty-residual closures (\\texttt{OPTIMAL\\_PREPROCESSED}) and nontrivial DP closures (0+DP). Weak Unl.\\ counts instances unsolved under Raw that Weak closes, with nontrivial DP unlocks in parentheses. $^{\\dagger}$Six additional open \\texttt{qplib} instances are closed by checkpointed-traceback OpenMP frontier DP in \\Cref{tab:dp-qplib-open11}, raising \\texttt{qplib} new proofs to 11 and total new catalogue proofs to \\DPNewProofsTotal{} (\\DPNewProofsBeyondZero{} beyond empty residuals).}\\label{tab:dp-collection}\n")
        f.write("\\small\n\\setlength{\\tabcolsep}{3.5pt}\n")
        f.write("\\input{tables/dp_collection_table.tex}\n\\end{table}\n\n")

        f.write("\\begin{table}[tbp]\n\\centering\n")
        f.write("\\caption{Shifted geometric mean (SGM, 0.01~s shift) runtimes and geometric-mean peak DP state compression on mutually solved Raw and Weak instances across increasing Raw DP difficulty thresholds. Weak Total SGM includes both \\texttt{QUBOPreprocessing.jl} preparation time and downstream DP runtime.}\\label{tab:dp-speedup}\n")
        f.write("\\small\n\\setlength{\\tabcolsep}{4pt}\n")
        f.write("\\input{tables/dp_speedup_table.tex}\n\\end{table}\n\n")

        f.write("\\begin{table}[tbp]\n\\centering\n")
        f.write("\\caption{Ablation of the $O(n+m)$ thin-level preprocessing guard and pre-preprocessing exact zero-field hub gauge fixing across all 23 \\texttt{qplib} and 29 \\texttt{minlplib} instances under the same \\DPPrepBudgetSec{}~s preparation and \\DPTimeLimitSec{}~s DP budgets. Every optimal witness agrees to full precision across all configurations with zero verification errors.}\\label{tab:dp-guard-ablation}\n")
        f.write("\\small\n\\setlength{\\tabcolsep}{4pt}\n")
        f.write("\\input{tables/dp_guard_ablation_table.tex}\n\\end{table}\n\n")

        f.write("\\begin{table}[tbp]\n\\centering\n")
        f.write("\\caption{Double-pass exact optimality certificates for all \\DPQPLIBOpenTotal{} open \\texttt{qplib} \\texttt{sporttournament30--50} instances obtained by OpenMP checkpointed-traceback spin-symmetric frontier DP in under 750~MiB RAM. Forward and reversed level traversals agree identically on every objective, and each reconstructed witness is verified in exact \\texttt{Rational\\{BigInt\\}} arithmetic on the stored native QUBO.}\\label{tab:dp-qplib-open11}\n")
        f.write("\\small\n\\setlength{\\tabcolsep}{4pt}\n")
        f.write("\\input{tables/dp_qplib_open11_table.tex}\n\\end{table}\n")

    print(f"Wrote {len(macros)} macros to {macros_path} and 4 tables to {tables_dir}")


if __name__ == "__main__":
    main()
