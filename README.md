# QUBO Dynamic Programming, Preprocessing Synergy, and QOBLIB/QPLIB Exact Certificates

This repository contains the C++20, Python, and Julia implementations, verified solution witnesses, technical report, LaTeX paper-integration modules, and prepared QOBLIB submission scripts developed by the SECQUOIA group at Purdue University for exact and pruned QUBO dynamic programming (DP), preprocessing-plus-DP synergy with `QUBOPreprocessing.jl`, and exact closures on QOBLIB, QPLIB, and QUBOLib.

## Summary of Verified Results

- **QOBLIB `06-portfolio`:** Proves global optimality on all 64/64 `a010_*_b004` QUBOs in 1.96 s total via exact twin-count layered DP with an $O(20|S|)$ $L_1$ distance transform (closing 38 open instances) and proves global optimality on 24/64 `a050_*_b020` QUBOs via exact twin-symmetry spectral-shift outer-approximation MILP with HiGHS (closing all 8 open $\lambda = 10^{-5}$ instances with at least 0.75-unit margin above the next integer objective), while tightening the optimality bound over the 1-hour Gurobi baseline on all 48/48 open `a050_*_b020` instances. Combined, this closes 46 open QOBLIB `06-portfolio` instances (86 open reduced to 40).
- **QOBLIB `07-independentset`:** Proves exact optimality on 30/50 instances via pruned bitset suffix-merging DP (with exact `.sol` witnesses verified against raw DIMACS `.gph` graphs and `check_stableset`) and computes certified treewidth-DP column-generation master LP upper bounds on 11 open instances.
- **QPLIB open `sporttournament30..50`:** Proves exact optimality on all 11/11 open QPLIB instances in 332.0 s total wall time and under 750 MiB RAM using OpenMP checkpointed-traceback spin-symmetric frontier DP, with independent forward and reversed double-pass certification and exact `Rational{BigInt}` native verification. Improves stored `QUBOLib.jl` best-known values on `QPLIB_3650` (920 to 922), `QPLIB_3693` (1,148 to 1,154), and `QPLIB_3850` (1,190 to 1,198).
- **QUBOLib + QOBLIB Raw vs. Strong vs. Weak DP Study (3,975 instances, 11,925 runs):** Demonstrates strong synergy between `QUBOPreprocessing.jl` v0.2.0 (`schedule_budgeted!`, 5.0 s soft target) and exact/pruned DP. Across 3,095 non-arXiv instances, Weak + DP closes 1,115 instances (+222 unlocked over Raw, including 66 via nontrivial width reduction into DP, and +36 net over Strong), compresses peak DP tables by up to 810.65x (21.41x DP speedup, 2.98x end-to-end speedup on instances with Raw DP runtime at least 1.0 s), and yields 1,619 new stored-QUBO optimality proofs (1,339 beyond empty-residual closures) plus 219 strict incumbent improvements with zero verification errors.
- **Constructive Preprocessing Guards:** An $O(n+m)$ thin-level graph guard eliminates all 8/8 vanilla Weak regressions on QPLIB (raising closures from 3/23 to 11/23 with 0 regressions), and pre-preprocessing exact zero-field hub gauge fixing raises MINLPLib closures from 11/29 to 13/29 (collapsing both 2,032-variable `chimera_mis` instances to 0 residual variables and unlocking both `chimera_k64ising` instances).

See [REPORT.md](REPORT.md) for the full technical report, exact formulations, hardware/software environment, hyperparameters, and audit summary.

## Repository Layout

- `REPORT.md`: Complete technical report suitable as a reference for QOBLIB and QUBOLib submissions.
- `Makefile`: Builds all C++20 solvers into `build/`.
- `src/cpp/`: Standalone C++20 exact and pruned DP engines (`qubo_dp_unified.cpp`, `solve_thin_level_openmp.cpp`, `solve_portfolio_dp.cpp`, `bitset_dp_mis.cpp`, `twdp_oracle.cpp`, `wmb_qubo.cpp`, `exact_dp.cpp`, `anytime_frontier_dp_128.cpp`).
- `src/python/`: Exact spectral OA-MILP solvers (`portfolio_a050_exact_oa.py`, `sweep_a050_all48.py`, `certify_a050_8.py`), treewidth-DP column generation (`cg_tw_dp_mis_v2.py`), memory-bounded sweep launcher (`launch_qubolib_dp_sweep.py`), analysis, and standalone witness verifiers (`verify_witnesses.py`).
- `src/julia/`: `QUBOPreprocessing.jl` + DP benchmark worker (`run_qubolib_dp_worker.jl`), QPLIB double-pass driver (`run_qplib_thin_level_openmp.jl`), and thin-level + hub-gauge ablation (`test_thin_level_and_hub_guard.jl`).
- `src/patches/`: Prototype WMB-MM pruning patch for `discopt-dev` (`discopt_boolean_levels_wmb_prune.patch`).
- `results/`: Frozen JSON and JSONL benchmark summaries and certificates.
- `witnesses/`: Verified solution witnesses for QOBLIB (`06-portfolio` and `07-independentset`), open QPLIB (`sporttournament30..50`), and QUBOLib (1,619 new proofs and 219 incumbent improvements).
- `paper-integration/`: Deterministically generated LaTeX macros (`dp_synergy_macros.tex`), booktabs tables (`dp_synergy_tables.tex`), and drop-in subsection (`dp_synergy_subsection.tex`) for `qubo-preprocessing-benchmarks`.
- `qoblib-submission/`: Prepared (unposted) QOBLIB submission generator, `PR_DESCRIPTION.md`, validator logs, and patch file against upstream `ZIB-AOPT/QOBLIB`.

## Quick Start

### 1. Build C++20 Solvers

```bash
make -j4 all
```

### 2. Independently Verify All Retained Witnesses

```bash
python3 src/python/verify_witnesses.py --qoblib-dir /path/to/QOBLIB
```

### 3. Solve a QOBLIB `06-portfolio` `a010` QUBO and Dump a Verified `.sol` File

```bash
xz -dc /path/to/QOBLIB/06-portfolio/models/unconstrained_quadratic_optimization/qs_files/a010_t10_orig_b004/uqo_a010_t10_orig_b004_l0.0001.qs.xz > /tmp/inst.qs
./build/solve_portfolio_dp /tmp/inst.qs /tmp/inst_solution.sol
```

## Requirements

- C++20 compiler with OpenMP support (`g++ 13.3.0` tested).
- Python 3.13 with `numpy`, `scipy`, and `highspy` (`HiGHS 1.14.0` tested).
- Julia 1.10 (`1.10.11` tested) with `QUBOPreprocessing.jl` v0.2.0, `QUBOLib.jl` v0.2.6, `QUBOTools.jl` v0.16.4, `HDF5.jl`, and `JSON.jl`.
