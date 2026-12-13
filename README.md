# QUBO Dynamic Programming, Preprocessing Synergy, and QOBLIB/QPLIB Exact Certificates

This repository contains the C++20, Python, and Julia implementations, verified solution witnesses, technical report, LaTeX paper-integration modules, and prepared QOBLIB submission scripts developed by the SECQUOIA group at Purdue University for exact and pruned QUBO dynamic programming (DP), preprocessing-plus-DP synergy with `QUBOPreprocessing.jl`, and exact closures on QOBLIB, QPLIB, and `QUBOLib.jl`.

## Summary of Verified Results

- **QOBLIB `06-portfolio`:** Proves global optimality on all 64/64 `a010_*_b004` QUBOs in 1.97 s total via exact twin-count layered DP with an $O(20|S|)$ $L_1$ distance transform (closing 38 open instances relative to the archived 1-hour Gurobi baseline `20250819_MIP_Schicker`) and certifies global optimality on 24/64 `a050_*_b020` QUBOs via exact twin-symmetry spectral-shift outer-approximation MILP with HiGHS 1.14.0 (closing all 8 open `l1e-05` instances with a certification margin of at least 0.858 units above the next integer objective), while strictly tightening the optimality bound over the archived 1-hour Gurobi baseline on all 48/48 open `a050_*_b020` instances. Combined, this closes 46 instances left open by `20250819_MIP_Schicker` (reducing open instances from 86 to 40) and proves 66 instances currently labeled `best known` in `06-portfolio/solutions/`.
- **QOBLIB `07-independentset`:** Proves exact optimality on 30/50 instances via pruned bitset suffix-merging DP (state-merged search with clique-cover bounding, not tree-based branch-and-bound; verified against raw DIMACS `.gph` graphs and `check_stableset`) and computes exact `int64`-certified master LP upper bounds across 11 open instances (`results/mis_open11_certified_lp.json`).
- **QPLIB open `sporttournament30–50`:** Proves exact optimality on all 11/11 open QPLIB maximization instances in 332.0 s total wall time and under 750 MiB RAM across 12 OpenMP threads using checkpointed-traceback spin-symmetric frontier DP, with independent forward and reversed double-pass certification and exact `Rational{BigInt}` native verification. Improves stored `QUBOLib.jl` best-known values on `QPLIB_3650` (920 to 922), `QPLIB_3693` (1,148 to 1,154), and `QPLIB_3850` (1,190 to 1,198).
- **QUBOLib + QOBLIB Raw vs. Strong vs. Weak DP Study (3,975 instances, 11,925 runs):** Evaluates the interaction between `QUBOPreprocessing.jl` v0.2.0 (`schedule_budgeted!`, 5.0 s soft target, `integerize_scale=false`) and exact/pruned DP (6.0 s cap). Across the 3,095 non-arXiv instances, Weak + DP closes 1,115 instances (net +212 over Raw's 903, comprising 222 unlocks, 66 via nontrivial width reduction into DP, minus 10 Raw-only regressions, and net +36 over Strong's 1,079). Across the full 3,975-instance cohort, mutually solved instances with Raw DP runtime of at least 1.00 s ($N = 11$) achieve a 21.41x shifted geometric mean DP speedup, a 2.98x end-to-end speedup, and an 810.65x geometric-mean peak state compression (whereas end-to-end runtime is slower on faster strata). Combined with the 6 additional OpenMP QPLIB proofs, the campaign supplies 1,619 solver-reported optimal statuses on previously unproven `QUBOLib.jl` `index.db` entries (1,478 exact-integer proofs: 604 non-arXiv + 874 `arXiv`; plus 141 continuous-weight non-arXiv statuses: 135 binary64 VE and 6 rounded empty-residual; 1,339 beyond empty residuals) and 219 independently verified strict incumbent improvements (104 exact-integer proofs and 115 continuous-weight verified incumbents) with 0 primal verification errors. Raw per-instance sweep records are archived in `results/qubolib_dp_sweep_raw.jsonl.gz` alongside `results/qubolib_dp_sweep_cohort_ids.tsv`.
- **Constructive Preprocessing Guards (55-instance single-process ablation):** An $O(n + |E|)$ thin-level graph guard eliminates all 8/8 vanilla Weak regressions on `QPLIB` (raising closures from 3/23 to 11/23 with 0 regressions; single-process Raw closes 10/23 because `QPLIB_3838` finishes in 4.90 s without six-shard contention), and pre-preprocessing exact zero-field hub gauge fixing raises `MINLPLib` closures from 11/29 to 13/29, while 3 `MQLib` fill-in regressions remain open.

See [REPORT.md](REPORT.md) for the full technical report, exact formulations, hardware/software specifications, hyperparameters, trusted-code boundaries, and audit summary.

## Repository Layout

- `REPORT.md`: Complete technical report suitable as a reference for QOBLIB and QUBOLib submissions.
- `Makefile`: Builds all C++20 solvers into `build/`.
- `src/cpp/`: Standalone C++20 exact and pruned DP engines (`qubo_dp_unified.cpp`, `solve_thin_level_openmp.cpp`, `solve_portfolio_dp.cpp`, `bitset_dp_mis.cpp`, `twdp_oracle.cpp`, `wmb_qubo.cpp`, `exact_dp.cpp`, `anytime_frontier_dp_128.cpp`).
- `src/python/`: Exact spectral OA-MILP solvers (`portfolio_a050_exact_oa.py`, `sweep_a050_all48.py`, `certify_a050_8.py`), treewidth-DP column generation (`cg_tw_dp_mis_v2.py`), memory-bounded sweep launcher (`launch_qubolib_dp_sweep.py`), analysis, and standalone witness verifiers (`verify_witnesses.py`).
- `src/julia/`: `QUBOPreprocessing.jl` + DP benchmark worker (`run_qubolib_dp_worker.jl`), QPLIB double-pass driver (`run_qplib_thin_level_openmp.jl`), and thin-level + hub-gauge ablation (`test_thin_level_and_hub_guard.jl`).
- `src/patches/`: Prototype WMB-MM pruning patch for `discopt-dev` (`discopt_boolean_levels_wmb_prune.patch`, targeting base commit `594f7935e85dcebd5b03cb6d29e9d524c7730833`).
- `results/`: Frozen JSON, JSONL, and compressed raw sweep archives (`qubolib_dp_sweep_raw.jsonl.gz`, `qubolib_dp_sweep_cohort_ids.tsv`), computed metrics, and certificates.
- `witnesses/`: Verified solution witnesses for QOBLIB (`06-portfolio` and `07-independentset`), open QPLIB (`sporttournament30–50`), and QUBOLib (1,619 solver-reported optimal witnesses broken down by exact-integer vs. continuous-weight tier, and 219 verified strict incumbent improvements).
- `pyproject.toml` and `Project.toml`: Python and Julia dependency manifests.

### Auxiliary & Prototype Artifacts

The repository intentionally retains several standalone solver prototypes and baseline benchmark logs referenced during development and companion comparisons:
- `src/cpp/exact_dp.cpp`, `src/cpp/wmb_qubo.cpp`, `src/cpp/anytime_frontier_dp_128.cpp`: Standalone CLI reference implementations of variable elimination, exact `int128`-scaled WMB moment matching, and 128-bit pruned anytime frontier DP (built by `make all` into `build/`).
- `src/python/portfolio_a050_exact_oa.py`: Single-instance spectral-shift OA-MILP prototype for `06-portfolio` `a050` instances (precursor to `sweep_a050_all48.py` and `certify_a050_8.py`).
- `results/bench_real_discopt_results.json` and `results/bench_real_scip_results.json`: Exploratory benchmark logs comparing `discopt` (patched at commit `594f7935e85dcebd5b03cb6d29e9d524c7730833`) and SCIP on thin-level QUBOs; retained for provenance rather than wired into `paper-integration/`.
- `paper-integration/`: Standalone deterministic LaTeX generator (`generate_dp_synergy_latex.py`), macros (`dp_synergy_macros.tex`), booktabs tables (`dp_synergy_tables.tex`, `tables/*.tex`), drop-in subsection (`dp_synergy_subsection.tex`), and bridge guide (`BRIDGE_EDITS.md`) for `qubo-preprocessing-benchmarks`.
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
