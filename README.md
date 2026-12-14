# QUBO Dynamic Programming, Preprocessing Synergy, and QOBLIB/QPLIB Exact Certificates

This repository contains the C++20, Python, and Julia implementations, verified solution witnesses, technical report, LaTeX paper-integration modules, and prepared QOBLIB submission packages developed by the SECQUOIA group at Purdue University for exact and pruned QUBO dynamic programming (DP), preprocessing-plus-DP synergy with `QUBOPreprocessing.jl` (`v0.2.3`), and exact closures on QOBLIB, QPLIB, and `QUBOLib.jl`.

## Summary of Verified Results

- **QOBLIB `06-portfolio` — Shipped `.qs.xz` QUBOs (PR 1, 128 instances, fresh Dantzig `AMD EPYC 7643` + HiGHS `1.16.1` run):** Proves global optimality on all 64/64 `a010_*_b004` QUBOs in 2.84 s combined (mean 0.044 s) via exact twin-count layered DP with an $O(20|S|)$ $L_1$ distance transform (closing 38 open instances relative to the archived 1-hour Gurobi baseline `20250819_MIP_Schicker`) and certifies global optimality on 24/64 `a050_*_b020` QUBOs via exact twin-symmetry spectral-shift outer-approximation MILP with HiGHS `1.16.1`, strict `VALID_MIP_DUAL_STATUSES` verification, and exact `Decimal` downward flooring (`bound_is_floored = True`; closing all 8 open `l1e-5` instances in 3.98–80.30 s each with a conservatively floored certification margin of at least `0.8508` units above $\text{UB}^* - 1$), while strictly tightening the optimality bound over the archived 1-hour Gurobi baseline on all 48/48 open `a050_*_b020` instances. Combined, this closes 46 instances left open by `20250819_MIP_Schicker` (reducing open instances from 86 to 40) and proves 66 instances currently labeled `best known` in `06-portfolio/solutions/`.
- **QOBLIB `06-portfolio` — Extended CSV Sizes `a003`–`a005`, `a200`, `a400` (PR 2, 224 instances, fresh Dantzig run):** Reads `stock_prices.txt[.gz]` and `covariance_matrices.txt[.gz]` directly using exact Zimpl round-half-away-from-zero arithmetic (`src/python/portfolio_csv_solver.py`). Proves global optimality on `96/96` `a003`/`a004`/`a005` instances in `0.19 s` combined DP time via exact net-position twin-count layered DP, certifies `16/64` `a200` instances (`8/8` $\lambda = 0$ and `8/8` $\lambda = 10^{-6}$ with minimum floored margin `0.8576`) and `8/64` `a400` instances (`8/8` $\lambda = 0$) via 6x-sparser explicit-$v_t$ net-position spectral-shift OA-MILP with HiGHS `1.16.1`, and supplies finite conservatively floored dual lower bounds across all `224/224` instances (`120/224` proved optimal, `224/224` verified by Rust `check_portfolio` and `qoblib-check-submission`). Together, PR 1 and PR 2 cover all `352` canonical `06-portfolio` instances across all 7 asset sizes (`a003`–`a400`).
- **QOBLIB `07-independentset` (PR 1):** Proves exact optimality on 30/50 instances in 14.76 s combined on Dantzig via pruned bitset suffix-merging DP (state-merged search with clique-cover bounding, not tree-based branch-and-bound; verified against raw DIMACS `.gph` graphs and `check_stableset`) and computes exact `int64`-certified master LP upper bounds across 11 open instances (`results/mis_open11_certified_lp.json`).
- **QPLIB `sporttournament30–50`:** Proves exact optimality on all 11/11 QPLIB maximization instances uncertified in `QUBOLib.jl` `v0.2.4-data+8` in 332.0 s combined solver wall time (analytical DP table peak 704 MiB, under 750 MiB) across 12 OpenMP threads using checkpointed-traceback spin-symmetric frontier DP, cross-checked by matching forward and reversed passes and verified in exact `Rational{BigInt}` arithmetic. Improves stored `QUBOLib.jl` `v0.2.4-data+8` values on `QPLIB_3650` (920 to 922), `QPLIB_3693` (1,148 to 1,154), and `QPLIB_3850` (1,190 to 1,198); live `qplib.zib.de` already lists updated values for all three (`922`, `1,154`, and `1,198`).
- **QUBOLib + QOBLIB Raw vs. Strong vs. Weak DP Study (`QUBOPreprocessing.jl` `v0.2.3`, 3,975 instances, 11,925 runs on Dantzig):** Evaluates released `QUBOPreprocessing.jl` `v0.2.3` (`schedule_budgeted!`, 5.0 s soft target, `integerize_scale=false`, Julia `1.10.12`) paired with the four-stage C++20 DP engine (6.0 s internal solver limit). Across the 3,095 non-planted instances, Weak + DP returns optimal statuses on `1,110` instances versus `883` for Raw (net `+227`: `236` gained, with `167` at zero variables and `69` via residual DP [`68` VE + `1` pruned], minus `9` lost) and `1,073` for Strong (net `+37`). Across the four nested cumulative subsets of jointly solved instances from the full 3,975-instance cohort (which includes `874` solved planted `arXiv` controls), combined preparation-plus-DP shifted geometric mean time crosses over to an end-to-end speedup at Raw DP $\ge 0.50$ s (`2.04x` across $N = 29$: `0.861 s` to `0.422 s`) and reaches `3.18x` at Raw DP $\ge 1.00$ s ($N = 3$: `2.861 s` to `0.900 s`, 1 reduced to zero variables). Combined with the 6 additional OpenMP QPLIB runs, the campaign returns `1,610` optimal statuses on `QUBOLib.jl` entries lacking a stored optimality flag (`1,604` from the sweep + `6` OpenMP QPLIB runs: `1,470` exact-integer proofs [`596` non-planted + `874` planted], `134` binary64 VE [`131` exact-residual + `3` rounded-residual], and `6` rounded empty-residual). Against the `v0.2.3` parent census of `qubo-preprocessing-benchmarks` (`282` overlap entries: `278` non-planted + `4` planted), all `263` exact-residual integer-classified witnesses (`139` DP + `124` empty-residual) and all `6` rounded empty-residual witnesses match identically, whereas `8` of `13` overlapping Raw binary64 VE witnesses return strictly suboptimal assignments (relative gaps $5.6 \times 10^{-19}$ to $5.2 \times 10^{-16}$), so binary64 VE statuses are treated as numerical solutions rather than exact proofs. The witness archive also records `220` independently verified strict incumbent improvements over stored `QUBOLib.jl` values (`106` exact-integer proofs and `114` continuous-weight verified incumbents) with `0` primal verification errors. Raw per-instance sweep records are archived in `results/qubolib_dp_sweep_raw.jsonl.gz` alongside `results/qubolib_dp_sweep_cohort_ids.tsv`.
- **Targeted Preprocessing Guards (`v0.2.3`, 55-instance single-process ablation):** An $O(n + |E|)$ thin-level graph detector disables elimination, pair-relation, star-triangle, and block reductions on all `15` detected `QPLIB` graphs and eliminates all `6/6` single-process Weak losses on `QPLIB` (raising solves from `4/23` to `10/23`, vs. `9/23` Raw). Applying exact zero-field hub gauge fixing before preprocessing raises `MINLPLib` solves from `11/29` to `13/29`. Neither guard triggers on the `3` `MQLib` ablation cases (`0/3` under Weak).
- **Companion Auto-Budget Sweep (`HEAD` PR #7 engine + `QUBOPreprocessing.jl` `v0.2.3`, 3,975 instances, 11,925 runs on Dantzig):** Re-running the full cohort across `16` pinned single-threaded workers (`1,024 MiB/worker`, `0` watchdog pauses, 5.0 s prep target, 6.0 s cooperative DP target) with `HEAD`'s budget-derived limits (`ve_max_w = 25`, `dense_max_eff_w = 25`, unbounded `pruned_max_fw` with `WideKey` above 126 bits, `max_states = 5,368,709`, `wmb_wb = 10` bumped to `12` for `fw >= 24`) eliminates all `SKIPPED_WIDTH` and `BOUND_ONLY` exits (`0` / `0`), cleanly separates `NUMERICAL` continuous-weight completions (`153` Raw, `174` Strong, `174` Weak) from strict exact-integer `OPTIMAL*` proofs, solves all `880/880` planted `arXiv` controls across all three modes, raises combined (`OPTIMAL* + NUMERICAL`) non-planted completions to `931` Raw, `1,105` Strong, and `1,140` Weak (`+217 / -8`, with strict exact-integer proofs at `778` Raw, `931` Strong, and `966` Weak), reaches end-to-end Weak speedups of `4.69x` at Raw DP $\ge 0.50$ s ($N = 46$) and `5.61x` at $\ge 1.00$ s ($N = 24$) on strict proofs, and matches Section 6.1 bit-identically across all `15,183` exact-integer overlap pairs (`0` mismatches; `results/qubolib_dp_sweep_autobudget_raw.jsonl.gz`, `results/qubolib_dp_study_autobudget_summary.json`, `results/qubolib_dp_autobudget_metrics.json`; see `REPORT.md` Section 6.3).

See [REPORT.md](REPORT.md) for the full technical report, exact formulations, hardware/software specifications, hyperparameters, trusted-code boundaries, and audit summary.

## Repository Layout

- `REPORT.md`: Complete technical report suitable as a reference for QOBLIB and QUBOLib submissions.
- `Makefile`: Builds all C++20 solvers into `build/`.
- `src/cpp/`: Standalone C++20 exact and pruned DP engines (`qubo_dp_unified.cpp`, `solve_thin_level_openmp.cpp`, `solve_portfolio_dp.cpp`, `bitset_dp_mis.cpp`, `twdp_oracle.cpp`, `wmb_qubo.cpp`, `exact_dp.cpp`, `anytime_frontier_dp_128.cpp`).
- `src/python/`: Exact spectral OA-MILP solvers (`portfolio_a050_common.py`, `portfolio_a050_exact_oa.py`, `sweep_a050_all48.py`, `certify_a050_8.py`, `run_dantzig_a050_all64.py`), direct-CSV extended portfolio solver (`portfolio_csv_solver.py`, `run_portfolio_all_sizes.py`), treewidth-DP column generation (`cg_tw_dp_mis_v2.py`), memory-bounded sweep launcher (`launch_qubolib_dp_sweep.py`), analysis, and standalone witness verifiers (`verify_witnesses.py`).
- `src/julia/`: `QUBOPreprocessing.jl` + DP benchmark worker (`run_qubolib_dp_worker.jl`), QPLIB double-pass driver (`run_qplib_thin_level_openmp.jl`), and thin-level + hub-gauge ablation (`test_thin_level_and_hub_guard.jl`).
- `src/patches/`: Prototype WMB-MM pruning patch for `discopt-dev` (`discopt_boolean_levels_wmb_prune.patch`, targeting base commit `594f7935e85dcebd5b03cb6d29e9d524c7730833`).
- `results/`: Frozen JSON, JSONL, `v0.2.3` census deduplication (`dp_synergy_census_dedup.json`), compressed raw sweep archives (`qubolib_dp_sweep_raw.jsonl.gz`, `qubolib_dp_sweep_cohort_ids.tsv`, and companion `HEAD` + `v0.2.3` auto-budget files `qubolib_dp_sweep_autobudget_raw.jsonl.gz`, `qubolib_dp_study_autobudget_summary.json`, and `qubolib_dp_autobudget_metrics.json`), extended portfolio results (`portfolio_all_sizes_224.json`), computed metrics, and `a050` certificates.
- `witnesses/`: Solution witnesses for QOBLIB PR 1 (`witnesses/qoblib/`: `128` `06-portfolio` + `30` `07-independentset`), QOBLIB PR 2 (`witnesses/qoblib_extended/06-portfolio/`: `224` canonical `.sol` files for `a003`–`a005`, `a200`, `a400`), QPLIB (`sporttournament30–50`), and QUBOLib (`1,610` solver-reported optimal statuses broken down by exact-integer vs. continuous-weight tier and `220` verified strict incumbent improvements; see `REPORT.md` Section 6.1).
- `pyproject.toml` and `Project.toml`: Python and Julia dependency manifests (`QUBOPreprocessing = "0.2.3"`).

### Auxiliary & Prototype Artifacts

The repository intentionally retains several standalone solver prototypes and baseline benchmark logs referenced during development and companion comparisons:
- `src/cpp/exact_dp.cpp`, `src/cpp/wmb_qubo.cpp`, `src/cpp/anytime_frontier_dp_128.cpp`: Standalone CLI reference implementations of variable elimination, exact `int128`-scaled WMB moment matching, and 128-bit pruned anytime frontier DP (built by `make all` into `build/`).
- `src/python/portfolio_a050_exact_oa.py`: Single-instance spectral-shift OA-MILP prototype for `06-portfolio` `a050` instances (precursor to `sweep_a050_all48.py` and `certify_a050_8.py`).
- `results/bench_real_discopt_results.json` and `results/bench_real_scip_results.json`: Exploratory benchmark logs comparing `discopt` (patched at commit `594f7935e85dcebd5b03cb6d29e9d524c7730833`) and SCIP on thin-level QUBOs; retained for provenance rather than wired into `paper-integration/`.
- `paper-integration/`: Standalone deterministic LaTeX generator (`generate_dp_synergy_latex.py`), macros (`dp_synergy_macros.tex`), booktabs tabular bodies and hand-edited wrappers (`tables/*.tex`), verified BibTeX additions (`dp_synergy_refs.bib`), drop-in main subsection (`dp_synergy_subsection.tex`), supplementary material section (`dp_synergy_supplement.tex`), and bridge guide (`BRIDGE_EDITS.md`) for `qubo-preprocessing-benchmarks`.
- `qoblib-submission/`: Prepared (unposted) QOBLIB submission generators (`generate_qoblib_submission.py` for PR 1 and `generate_qoblib_extended_submission.py` for PR 2), runbooks (`PR_DESCRIPTION.md`, `PR_EXTENDED_DESCRIPTION.md`), standalone public PR bodies (`PR_BODY.md`, `PR_EXTENDED_BODY.md`), validator logs (`validation_log.txt`, `validation_extended_log.txt`), and patches (`qoblib_submission.patch.gz`, `qoblib_extended_submission.patch.gz`) against upstream `ZIB-AOPT/QOBLIB`.

## Quick Start

### 1. Build C++20 Solvers

```bash
make -j4 all
```

### 2. Check the retained witnesses

```bash
python3 src/python/verify_witnesses.py --qoblib-dir /path/to/QOBLIB
# Optional: also re-evaluate all 11 QPLIB and 1,610 QUBOLib primal objectives directly from QUBOLib archive.h5
# (requires h5py: pip install '.[h5]' or uv run --with h5py)
python3 src/python/verify_witnesses.py --qoblib-dir /path/to/QOBLIB --h5-path /path/to/QUBOLib/archive.h5
```

The default checks cover archive consistency and the supplied QOBLIB models. Pass `--h5-path` to evaluate the native QPLIB and QUBOLib objectives. The 1,610 fixed-cutoff statuses include 140 continuous-weight/rounded numerical results. See [the verification limits and rerun history](REPORT.md#6-preprocessing-synergy-with-qubopreprocessingjl-3975-instances-and-constructive-guards).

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

- C++20 compiler with OpenMP support (`g++ 11.5.0` on Oracle Linux 9.9 / `g++ 13.3.0` on Ubuntu tested).
- Python 3.10+ (`3.12.16` and `3.13` tested) with dependencies declared in `pyproject.toml` (`numpy`, `scipy`, `highspy` / HiGHS `1.16.1`; optional `h5py` for `--h5-path` HDF5 verification).
- Julia 1.10 (`1.10.12` tested) with dependencies declared in `Project.toml` (`QUBOPreprocessing.jl` `v0.2.3`, `QUBOLib.jl` `v0.2.6` / `v0.2.4-data+8`, `QUBOTools.jl` `v0.16.4`, `HDF5.jl`, `JSON.jl`).
