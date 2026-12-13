# QUBO Dynamic Programming, Preprocessing Synergy, and QOBLIB/QPLIB Exact Certificates

This repository contains the C++20, Python, and Julia implementations, verified solution witnesses, technical report, LaTeX paper-integration modules, and prepared QOBLIB submission scripts developed by the SECQUOIA group at Purdue University for exact and pruned QUBO dynamic programming (DP), preprocessing-plus-DP synergy with `QUBOPreprocessing.jl`, and exact closures on QOBLIB, QPLIB, and `QUBOLib.jl`.

## Summary of Verified Results

- **QOBLIB `06-portfolio`:** Proves global optimality on all 64/64 `a010_*_b004` QUBOs in 1.97 s total via exact twin-count layered DP with an $O(20|S|)$ $L_1$ distance transform (closing 38 open instances relative to the archived 1-hour Gurobi baseline `20250819_MIP_Schicker`) and certifies global optimality on 24/64 `a050_*_b020` QUBOs via exact twin-symmetry spectral-shift outer-approximation MILP with HiGHS 1.14.0 (closing all 8 open `l1e-05` instances with a certification margin of at least 0.858 units above the next integer objective), while strictly tightening the optimality bound over the archived 1-hour Gurobi baseline on all 48/48 open `a050_*_b020` instances. Combined, this closes 46 instances left open by `20250819_MIP_Schicker` (reducing open instances from 86 to 40) and proves 66 instances currently labeled `best known` in `06-portfolio/solutions/`.
- **QOBLIB `07-independentset`:** Proves exact optimality on 30/50 instances via pruned bitset suffix-merging DP (state-merged search with clique-cover bounding, not tree-based branch-and-bound; verified against raw DIMACS `.gph` graphs and `check_stableset`) and computes exact `int64`-certified master LP upper bounds across 11 open instances (`results/mis_open11_certified_lp.json`).
- **QPLIB `sporttournament30–50`:** Proves exact optimality on all 11/11 QPLIB maximization instances uncertified in `QUBOLib.jl` `v0.2.4-data+8` in 332.0 s combined solver wall time (analytical DP table peak 704 MiB, under 750 MiB) across 12 OpenMP threads using checkpointed-traceback spin-symmetric frontier DP, cross-checked by matching forward and reversed passes and verified in exact `Rational{BigInt}` arithmetic. Improves stored `QUBOLib.jl` `v0.2.4-data+8` values on `QPLIB_3650` (920 to 922), `QPLIB_3693` (1,148 to 1,154), and `QPLIB_3850` (1,190 to 1,198); live `qplib.zib.de` (accessed 2026-12-10) already lists updated values for all three (`922`, `1,154`, and `1,198`).
- **QUBOLib + QOBLIB Raw vs. Strong vs. Weak DP Study (3,975 instances, 11,925 runs):** Evaluates `QUBOPreprocessing.jl` v0.2.0 (`schedule_budgeted!`, 5.0 s soft target, `integerize_scale=false`) paired with a unified exact/pruned DP engine (6.0 s internal solver limit). Across the 3,095 non-planted instances, Weak + DP returns optimal statuses on 1,115 instances versus 903 for Raw (net +212: 222 gained, with 156 at zero variables and 66 via residual DP, minus 10 lost) and 1,079 for Strong (net +36). Across the four nested cumulative subsets of jointly solved instances from the full 3,975-instance cohort (which includes 874 solved planted `arXiv` controls), only the Raw DP $\ge 1.00$ s subset ($N = 11$, 6 reduced to zero variables under Weak) achieves a lower shifted geometric mean combined preparation-plus-DP time (2.085 s to 0.700 s, 2.98x ratio; 21.41x DP-only ratio), whereas faster subsets are slower end to end. Combined with the 6 additional OpenMP QPLIB runs, the campaign returns 1,619 optimal statuses on `QUBOLib.jl` entries lacking a stored optimality flag (`Solutions.optimal = 1` / `SolutionRecords.proven_optimal = 1` in `index.db`): 1,613 from the sweep (280 overlapping the parent census of `qubo-preprocessing-benchmarks`, including 4 planted controls; 870 remaining planted `arXiv` controls; and 463 additional non-planted entries, comprising 398 retained from Raw and 65 from Weak, split into 341 exact scaled-integer statuses [340 integer-objective DP solves and 1 zero-variable Weak reduction] and 122 binary64 VE statuses, including 3 rounded exports) plus 6 OpenMP QPLIB runs (1,478 exact-integer proofs total: 604 non-planted + 874 planted; plus 141 continuous-weight non-planted statuses: 135 binary64 VE and 6 rounded empty-residual). Across the 280 census-overlap entries, all 261 exact-residual integer-classified witnesses (148 DP solves and 113 empty-residual reductions) and all 6 rounded empty-residual witnesses match the parent census identically, whereas among the remaining 13 overlapping Raw binary64 VE witnesses, 5 match identically and 8 return strictly suboptimal assignments (relative gaps $5.6 \times 10^{-19}$ to $5.2 \times 10^{-16}$), so binary64 VE statuses are treated as numerical solutions, not as exact proofs; unlike replay-certified empty-residual proofs, optimality statuses on nonzero preprocessed residuals do not run independent reduction-chain replay and trust both residual export and the DP solver. The witness archive also records 219 independently verified strict incumbent improvements over stored `QUBOLib.jl` values under the $10^{-5}\max(1,|v|)$ threshold (104 exact-integer proofs and 115 continuous-weight verified incumbents) with 0 primal verification errors. Raw per-instance sweep records are archived in `results/qubolib_dp_sweep_raw.jsonl.gz` alongside `results/qubolib_dp_sweep_cohort_ids.tsv`.
- **Targeted Preprocessing Guards (55-instance single-process ablation):** An $O(n + |E|)$ thin-level graph detector disables elimination, pair-relation, star-triangle, and block reductions on all 15 detected `QPLIB` graphs (leaving their variable counts unchanged) and eliminates all 8/8 single-process Weak losses on `QPLIB` (raising solves from 3/23 to 11/23; single-process Raw solves 10/23 because `QPLIB_3838` finishes in 4.90 s without six-shard contention). Applying exact zero-field hub gauge fixing before preprocessing raises `MINLPLib` solves from 11/29 to 13/29. Under the Section 6.1 fixed-cutoff protocol, neither guard triggers on the 3 `MQLib` losses (2 fill-in cases and 1 pruned-search state-cap case), which remain unsolved under Weak (all 3 close under Weak in the Section 6.3 auto-budget sweep below).
- **Companion Auto-Budget Sweep (PR #7 engine, 3,975 instances, 11,925 runs):** Re-running the full cohort under the same 6-shard harness (`1,024 MiB/worker`, 5.0 s prep target, 6.0 s cooperative DP target) with PR #7's budget-derived limits (`ve_max_w = 25`, `dense_max_eff_w = 25`, unbounded `pruned_max_fw` with `WideKey` above 126 bits, `max_states = 5,368,709`, base `wmb_wb = 10` bumped to `12` in Stage 4 for `fw >= 24`) reports 6,119 time or memory exits versus 6,206 unsolved runs in the original archive, raises non-planted closures to 930 Raw (+27), 1,100 Strong (+21), and 1,136 Weak (+21) with 880/880 planted `arXiv` controls solved, reduces Weak Raw-only losses from 10 to 7 (closing all 3 Section 6.1 `MQLib` losses and `QPLIB_3745`, with 1 new `MQLib` width-boundary loss on `g001753.txt`), shows an aggregate end-to-end Weak speedup on its own cohort with Raw DP $\ge 0.50$ s (2.14x across $N = 60$; 3.36x across $N = 34$ at $\ge 1.00$ s), and yields 1,635 unflagged `QUBOLib.jl` sweep statuses (+22; canonical split: 1,490 exact-integer, 139 binary64 VE, 6 rounded empty-residual) and 221 strict incumbent improvements among optimal-status results (+5, 0 lost) with 0 cross-sweep discrepancies (`results/qubolib_dp_sweep_autobudget_raw.jsonl.gz`, `results/qubolib_dp_study_autobudget_summary.json`, `results/qubolib_dp_autobudget_metrics.json`; see `REPORT.md` Section 6.3).

See [REPORT.md](REPORT.md) for the full technical report, exact formulations, hardware/software specifications, hyperparameters, trusted-code boundaries, and audit summary.

## Repository Layout

- `REPORT.md`: Complete technical report suitable as a reference for QOBLIB and QUBOLib submissions.
- `Makefile`: Builds all C++20 solvers into `build/`.
- `src/cpp/`: Standalone C++20 exact and pruned DP engines (`qubo_dp_unified.cpp`, `solve_thin_level_openmp.cpp`, `solve_portfolio_dp.cpp`, `bitset_dp_mis.cpp`, `twdp_oracle.cpp`, `wmb_qubo.cpp`, `exact_dp.cpp`, `anytime_frontier_dp_128.cpp`).
- `src/python/`: Exact spectral OA-MILP solvers (`portfolio_a050_exact_oa.py`, `sweep_a050_all48.py`, `certify_a050_8.py`), treewidth-DP column generation (`cg_tw_dp_mis_v2.py`), memory-bounded sweep launcher (`launch_qubolib_dp_sweep.py`), analysis, and standalone witness verifiers (`verify_witnesses.py`).
- `src/julia/`: `QUBOPreprocessing.jl` + DP benchmark worker (`run_qubolib_dp_worker.jl`), QPLIB double-pass driver (`run_qplib_thin_level_openmp.jl`), and thin-level + hub-gauge ablation (`test_thin_level_and_hub_guard.jl`).
- `src/patches/`: Prototype WMB-MM pruning patch for `discopt-dev` (`discopt_boolean_levels_wmb_prune.patch`, targeting base commit `594f7935e85dcebd5b03cb6d29e9d524c7730833`).
- `results/`: Frozen JSON, JSONL, census deduplication (`dp_synergy_census_dedup.json`), and compressed raw sweep archives (`qubolib_dp_sweep_raw.jsonl.gz`, `qubolib_dp_sweep_cohort_ids.tsv`, and companion PR #7 auto-budget files `qubolib_dp_sweep_autobudget_raw.jsonl.gz`, `qubolib_dp_study_autobudget_summary.json`, and `qubolib_dp_autobudget_metrics.json`), computed metrics, and certificates.
- `witnesses/`: Solution witnesses for QOBLIB (`06-portfolio` and `07-independentset`), QPLIB (`sporttournament30–50`, uncertified in `QUBOLib.jl` `v0.2.4-data+8`), and QUBOLib (1,619 solver-reported optimal statuses broken down by exact-integer vs. continuous-weight tier and 219 verified strict incumbent improvements; see `REPORT.md` Section 6.1 for census overlap and binary64 scope).
- `pyproject.toml` and `Project.toml`: Python and Julia dependency manifests.

### Auxiliary & Prototype Artifacts

The repository intentionally retains several standalone solver prototypes and baseline benchmark logs referenced during development and companion comparisons:
- `src/cpp/exact_dp.cpp`, `src/cpp/wmb_qubo.cpp`, `src/cpp/anytime_frontier_dp_128.cpp`: Standalone CLI reference implementations of variable elimination, exact `int128`-scaled WMB moment matching, and 128-bit pruned anytime frontier DP (built by `make all` into `build/`).
- `src/python/portfolio_a050_exact_oa.py`: Single-instance spectral-shift OA-MILP prototype for `06-portfolio` `a050` instances (precursor to `sweep_a050_all48.py` and `certify_a050_8.py`).
- `results/bench_real_discopt_results.json` and `results/bench_real_scip_results.json`: Exploratory benchmark logs comparing `discopt` (patched at commit `594f7935e85dcebd5b03cb6d29e9d524c7730833`) and SCIP on thin-level QUBOs; retained for provenance rather than wired into `paper-integration/`.
- `paper-integration/`: Standalone deterministic LaTeX generator (`generate_dp_synergy_latex.py`), macros (`dp_synergy_macros.tex`), booktabs tabular bodies and hand-edited wrappers (`tables/*.tex`), verified BibTeX additions (`dp_synergy_refs.bib`), drop-in main subsection (`dp_synergy_subsection.tex`), supplementary material section (`dp_synergy_supplement.tex`), and bridge guide (`BRIDGE_EDITS.md`) for `qubo-preprocessing-benchmarks`.
- `qoblib-submission/`: Prepared (unposted) QOBLIB submission generator, `PR_DESCRIPTION.md` (runbook + checklist), standalone `PR_BODY.md` (clean public PR body), validator logs (`validation_log.txt`), and patch (`qoblib_submission.patch.gz`) against upstream `ZIB-AOPT/QOBLIB`.

## Quick Start

### 1. Build C++20 Solvers

```bash
make -j4 all
```

### 2. Check the retained witnesses

```bash
python3 src/python/verify_witnesses.py --qoblib-dir /path/to/QOBLIB
# Optional: also re-evaluate all 11 QPLIB and 1,619 QUBOLib primal objectives directly from QUBOLib archive.h5
# (requires h5py: pip install '.[h5]' or uv run --with h5py)
python3 src/python/verify_witnesses.py --qoblib-dir /path/to/QOBLIB --h5-path /path/to/QUBOLib/archive.h5
```

The default checks cover archive consistency and the supplied QOBLIB models. Pass `--h5-path` to evaluate the native QPLIB and QUBOLib objectives. The 1,619 historical statuses include 141 numerical results. See [the verification limits and rerun history](REPORT.md#6-preprocessing-synergy-with-qubopreprocessingjl-3975-instances-and-constructive-guards).

New runs write study summaries, guard ablations, portfolio certificates, QPLIB results, MIS summaries and regenerated witnesses under `build/`. Filtered MIS runs use a separate subset file. Use a new sweep directory when the cohort, worker, binary or resource settings change. The launcher pins each worker to one thread and records the cohort, HDF5 content digest, Julia executable and configuration. Older manifests may lack these fields. Use `--force-resume` only if combining runs is intentional. The launcher retains the previous configuration.

For the test suite install `python3 -m pip install '.[test]'` and run `python3 -m unittest discover -s tests` after the build. Run `julia --project=. -e 'using Pkg; Pkg.instantiate()'` before `julia --project=. tests/test_run_qubolib_dp_worker.jl`.

### 3. Regenerate LaTeX Macros and Tables from Frozen Results

```bash
python3 paper-integration/generate_dp_synergy_latex.py
```

### 4. Solve a QOBLIB `06-portfolio` `a010` QUBO and Dump a Verified `.sol` File

```bash
xz -dc /path/to/QOBLIB/06-portfolio/models/unconstrained_quadratic_optimization/qs_files/a010_t10_orig_b004/uqo_a010_t10_orig_b004_l1e-4.qs.xz > /tmp/inst.qs
./build/solve_portfolio_dp /tmp/inst.qs /tmp/inst_solution.sol
```

## Requirements

- C++20 compiler with OpenMP support (`g++ 13.3.0` tested).
- Python 3.10+ (`3.13` tested) with dependencies declared in `pyproject.toml` (`numpy`, `scipy`, `highspy`; optional `h5py` for `--h5-path` HDF5 verification).
- Julia 1.10 (`1.10.11` tested) with dependencies declared in `Project.toml` (`QUBOPreprocessing.jl` v0.2.0, `QUBOLib.jl` v0.2.6 / `v0.2.4-data+8`, `QUBOTools.jl` v0.16.4, `HDF5.jl`, `JSON.jl`).
