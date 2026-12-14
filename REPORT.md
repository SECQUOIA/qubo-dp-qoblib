# Exact and Pruned Dynamic Programming for QUBO: QOBLIB Certificates, QPLIB `sporttournament` Proofs, and Synergy with `QUBOPreprocessing.jl`

**Authors:** David E. Bernal Neira, Sergey Gusev (SECQUOIA, Purdue University)
**Date:** 2026-12-06 (updated 2026-12-14 for Dantzig reruns and `QUBOPreprocessing.jl` v0.2.3)
**Repository:** `SECQUOIA/qubo-dp-qoblib`

## 1. Overview

This report documents the algorithms, formulations, hyperparameters, computing environment, and independent verification audits behind our exact dynamic programming (DP), outer-approximation mixed-integer linear programming (OA-MILP), and preprocessing-plus-DP campaign across QOBLIB, QPLIB, and `QUBOLib.jl`.

Across these benchmarks, we establish six bounded, verified outcomes:

1. **QOBLIB `06-portfolio` — Shipped `.qs.xz` QUBOs (PR 1, 128 instances):** Freshly executed on Purdue's Dantzig server (`AMD EPYC 7643`, HiGHS `1.16.1`), we prove global optimality on all `64/64` `a010_*_b004` unconstrained quadratic optimization (UQO) instances in `2.84 s` total (closing `38` instances that timed out at 1 hour in the archived Gurobi 12.0.1 baseline `20250819_MIP_Schicker`) and certify global optimality on `24/64` `a050_*_b020` instances (`16` `l0`/`l1e-6` instances in `1.24–6.62 s` each, plus all `8` open `l1e-5` instances in `3.98–80.30 s` each with strict `VALID_MIP_DUAL_STATUSES` checks, `bound_is_floored = True`, and a conservatively floored HiGHS dual-bound certification margin of at least `0.8508` units above $\text{UB}^* - 1$), while strictly tightening the optimality lower bound over the archived 1-hour Gurobi baseline on all `48/48` open `a050_*_b020` instances. Combined, this closes `46` instances left open by `20250819_MIP_Schicker` (reducing open instances from `86` to `40`) and proves `66` instances currently labeled `best known` in `06-portfolio/solutions/` (`22` of our `88` proved instances were already marked `optimal`).
2. **QOBLIB `06-portfolio` — Extended CSV Sizes `a003`–`a005`, `a200`, `a400` (PR 2, 224 instances):** Reading `stock_prices.txt[.gz]` and `covariance_matrices.txt[.gz]` directly using exact Zimpl round-half-away-from-zero integer arithmetic (`src/python/portfolio_csv_solver.py`), we prove global optimality on `96/96` `a003`/`a004`/`a005` instances in `0.19 s` combined DP time via exact net-position twin-count layered DP, certify `16/64` `a200` instances (`8/8` $\lambda = 0$ and `8/8` $\lambda = 10^{-6}$, minimum floored margin `0.8576`) and `8/64` `a400` instances (`8/8` $\lambda = 0$) via 6x-sparser explicit-$v_t$ net-position spectral-shift OA-MILP with HiGHS `1.16.1`, and supply finite conservatively floored dual lower bounds across all `224/224` instances (`120/224` proved optimal, `224/224` verified by `check_portfolio` and `qoblib-check-submission`). Together, PR 1 and PR 2 cover all `352` canonical `06-portfolio` instances across all 7 asset sizes (`a003`–`a400`).
3. **QOBLIB `07-independentset` (50 instances):** We prove exact optimality on `30/50` instances in `14.76 s` combined on Dantzig via pruned bitset suffix-merging DP (state-merged search with clique-cover bounding, not tree-based branch-and-bound; all `30` match the `optimal` values previously closed by `20250715_MIP_Schicker`) and retain exact `int64`-certified master linear programming (LP) upper bounds across `11` open instances (and `6` hard closed instances), strictly tightening the archived 2-hour Gurobi dual bound on `frb100-40`, `keller6`, `C4000-5`, and `sorrell7`.
4. **QPLIB `sporttournament30–50` uncertified in `QUBOLib.jl` `v0.2.4-data+8` (11 instances):** We prove exact optimality on all `11/11` QPLIB maximization instances lacking a proof flag in `QUBOLib.jl` `v0.2.4-data+8` (spanning `QPLIB_3506` to `QPLIB_3877`) in `332.0 s` combined solver wall time (analytical DP table memory peak `704 MiB`, under `750 MiB`) across `12` OpenMP threads via checkpointed-traceback spin-symmetric frontier DP, cross-checked by matching forward and reversed passes. Reconstructed witnesses improve the stored `QUBOLib.jl` `v0.2.4-data+8` values on `QPLIB_3650` (`920` to `922`), `QPLIB_3693` (`1,148` to `1,154`), and `QPLIB_3850` (`1,190` to `1,198`); live `qplib.zib.de` already lists updated values for all three (`922`, `1,154`, and `1,198`).
5. **QUBOLib + QOBLIB Preprocessing Synergy (`QUBOPreprocessing.jl` `v0.2.3`, 3,975 instances, 11,925 runs on Dantzig):** We evaluate Raw, Strong, and Weak released `QUBOPreprocessing.jl` `v0.2.3` (`schedule_budgeted!`, 5.0 s soft target, `integerize_scale=false`, Julia `1.10.12`) paired with the four-stage C++20 DP engine (6.0 s internal solver limit). Across the `3,095` non-planted instances, Weak + DP returns optimal statuses on `1,110` instances versus `883` for Raw (net `+227`: `236` gained, with `167` at zero variables and `69` via residual DP [`68` VE + `1` pruned], minus `9` lost) and `1,073` for Strong (net `+37`). Across the four nested cumulative subsets of jointly solved instances from the full `3,975`-instance cohort (`3,095` non-planted plus `880` planted `arXiv` controls, `874` solved), Weak combined preparation-plus-DP shifted geometric mean time crosses over to an end-to-end speedup at Raw DP $\ge 0.50$ s (`2.04x` across $N = 29$: `0.861 s` to `0.422 s`) and reaches `3.18x` at Raw DP $\ge 1.00$ s ($N = 3$: `2.861 s` to `0.900 s`, `1` reduced to zero variables). Combined with the `6` additional OpenMP QPLIB runs, the campaign supplies `1,610` optimal statuses for `QUBOLib.jl` entries lacking a stored optimality flag (`1,604` from the sweep + `6` OpenMP QPLIB runs: `1,470` exact-integer proofs [`596` non-planted + `874` planted], `134` binary64 VE [`131` exact-residual + `3` rounded-residual], and `6` rounded empty-residual) and `220` independently verified strict incumbent improvements (`106` exact-integer proofs and `114` continuous-weight verified incumbents).
6. **Targeted Preprocessing Guards (`v0.2.3`, 55-instance single-process ablation):** We test an $O(n + |E|)$ thin-level graph detector that disables elimination, pair-relation, star-triangle, and block reductions on all `15` detected `QPLIB` graphs (leaving their variable counts unchanged) and eliminates all `6/6` single-process Weak losses on `QPLIB` (raising solves from `4/23` to `10/23` with `0` losses, vs. `9/23` Raw). Applying exact zero-field hub gauge fixing before preprocessing raises `MINLPLib` solves from `11/29` to `13/29`. Neither guard triggers on the `3` `MQLib` ablation models (`0/3` under Weak).

## 2. Computing Environment and Software Versions

All updated QOBLIB (`06-portfolio` PR 1 & PR 2, `07-independentset`) and `QUBOPreprocessing.jl` `v0.2.3` DP-synergy runs (Sections 3, 4.1, and 6) were executed on Purdue's Dantzig compute server:

- **Primary Compute Server (Dantzig — Sections 3, 4.1, 6.1–6.3):**
  - **CPU:** AMD EPYC 7643 (48 physical cores, 96 logical threads, x86_64).
  - **Memory:** 994 GiB RAM.
  - **Operating System:** Oracle Linux 9.9 x86_64.
  - **C++ Toolchain:** `g++ 11.5.0`, compiled with `-O3 -std=c++20 -march=native` (plus `-fopenmp` for `solve_thin_level_openmp.cpp`).
  - **Python Environment:** Python 3.12.16, `numpy 2.5.5`, `scipy 1.18.1`, and `highspy 1.16.1` (HiGHS 1.16.1), with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.
  - **Julia Environment:** Julia 1.10.12, released `QUBOPreprocessing.jl` `v0.2.3` (General registry commit `0dc4cd22` / tree `6d4b5b81`), `QUBOLib.jl` `v0.2.6` (frozen data release `v0.2.4-data+8`, artifact tree `db23630c10bf992c60033093eb46067fad78ccaa`, `archive.h5` SHA-256 `12259ea198562e6117cd9bf8d3d05e3686b902b5b8f2905b37ad762e409bea3a`), `QUBOTools.jl` `v0.16.4`, `HDF5.jl`, and `JSON.jl`.
- **Retained Workstation Reference Runs (Sections 4.2 and 5):** The exact `int64`-certified MIS master LP bounds (`results/mis_open11_certified_lp.json`) and double-pass OpenMP QPLIB `sporttournament30–50` proofs (`witnesses/qplib_open11/`) are deterministic exact-integer mathematical certificates retained from our Intel Xeon w5-2565X workstation (18 physical cores, 39 GiB RAM, Ubuntu Linux, `g++ 13.3.0`, Python 3.13.5, HiGHS 1.14.0), independently re-verified in exact `Rational` arithmetic against `archive.h5`.
- **QOBLIB Validators:** Official Rust checkers `06-portfolio/check` (`check_portfolio`) and `07-independentset/check` (`check_stableset`), together with `qoblib-check-submission`, `qoblib-check-bkv`, and `misc` unit tests (206 tests) from upstream `ZIB-AOPT/QOBLIB` commit `55384509a6`.
- **Archived Baselines:** All Gurobi 12.0.1 runtimes and dual bounds cited for QOBLIB `06-portfolio` (`20250819_MIP_Schicker`) and `07-independentset` (`20250715_MIP_Schicker`) come from archived QOBLIB submissions executed on separate Zuse Institute Berlin Intel Xeon Gold 6338 hardware; cross-hardware wall-clock ratios are therefore nominal comparisons.

## 3. QOBLIB `06-portfolio`: Twin-Count Layered DP and Spectral-Shift OA-MILP

### 3.1 Structural Decomposition Verified Directly on Raw `.qs.xz` QUBOs

Each QOBLIB `06-portfolio` UQO instance (`a010_*_b004` with $A = 10$ assets and $n \in \{710, 1{,}065\}$ variables, and `a050_*_b020` with $A = 50$ assets and $n \in \{3{,}110, 4{,}665\}$ variables) partitions into $T \in \{10, 15\}$ time-period blocks, each governed by intra-period quadratic penalties of magnitude $P = 10^7$ and coupled across consecutive periods only by rebalancing edges.
Within each period $t \in \{0, \dots, T-1\}$, each asset $a \in \{0, \dots, A-1\}$ and direction $\tau \in \{+1, -1\}$ (indexed as twin group $g = 2a$ for long $\tau = +1$ and $g = 2a + 1$ for short $\tau = -1$, giving $G = 2A$ groups) has three identical unit copies $m \in \{0, 1, 2\}$, while binary slack registers encode the cash balance $y_t \in [0, y_{\max}]$ ($y_{\max} = 15$, target $C = 10$) and budget slack $s_{2,t} \in [0, 127]$ (budget $B \in \{4, 20\}$).
Both the C++ `a010` solver and the Python `a050` scripts (`parse_and_verify_a050_qubo`) verify directly from the raw `.qs.xz` integer coefficients at runtime that subtracting the exact intra-period quadratic penalty
$$F_{\text{pen}}(x) = P \sum_{t=0}^{T-1} \left[\left(\sum_{a,m,\tau} \tau x_{a,m,\tau,t} + y_t - C\right)^2 + \left(\sum_{a,m,\tau} x_{a,m,\tau,t} + s_{2,t} - B\right)^2\right]$$
leaves a non-penalty objective $F_{\text{nonpen}}(x)$ whose intra-period part is invariant under permuting the three copy slots $m \in \{0, 1, 2\}$ within every $(a, \tau, t)$ group, independent of $s_{2,t}$, and linear in $y_t$, and whose inter-period part couples consecutive periods $(t, t+1)$ only through non-positive same-slot rebalancing terms $q_{t,g} x_{t,g,m} x_{t+1,g,m}$ where every off-diagonal polynomial coefficient $q_{t,g} = 2 Q_{t,g} \le 0$ is an even integer (so $-q_{t,g}/2 \in \mathbb{Z}_{\ge 0}$).

On the feasible subspace ($F_{\text{pen}}(x) = 0$), filling the canonical prefix of copies $m < k_{t,g}$ for each occupancy count $k_{t,g} \in \{0, 1, 2, 3\}$ achieves $\sum_{m=0}^2 x_{t,g,m} x_{t+1,g,m} = \min(k_{t,g}, k_{t+1,g})$ simultaneously across all $(t, g)$ and therefore minimizes inter-period rebalancing cost for fixed counts $k_t \in \{0, 1, 2, 3\}^{2A}$, yielding the exact equivalent integer count model:
$$\min_{k} \;\; c_0 + \sum_{t=0}^{T-1} \left( c_t^\top k_t + \tfrac{1}{2} k_t^\top M_t k_t \right) + \sum_{t=0}^{T-2} \sum_{g=0}^{2A-1} \left(-\tfrac{1}{2} q_{t,g}\right) |k_{t+1,g} - k_{t,g}|$$
subject to $\sum_g k_{t,g} \le B$ and $C - y_{\max} \le \sum_{a=0}^{A-1} (k_{t,2a} - k_{t,2a+1}) \le C$ for every period $t$.

To exclude any constraint-violating binary vector in $\{0, 1\}^n$ (which incurs $F_{\text{pen}}(x) \ge P = 10^7$ because all constraint expressions are integer-valued), we compute a binary64 spectral lower bound on $F_{\text{nonpen}}(x)$ by rewriting each period's non-penalty block objective $\frac{1}{2} x_t^\top Q_t^{\text{np}} x_t + (\ell_t^{\text{np}})^\top x_t$ on $\{0, 1\}^{n_{\text{blk}}}$ as $x_t^\top H_t x_t + (\ell_t^{\text{np}} - d_t)^\top x_t$, where $H_t = \frac{1}{2} Q_t^{\text{np}} + \operatorname{diag}(d_t)$ places each twin self-coupling $\frac{1}{2} q_{t,g}^{\text{self}}$ on the diagonal to complete each $3 \times 3$ copy block to a rank-1 positive-semidefinite risk block (and sets $d_{t,i} = 0$ on slack bits):
$$\text{LB}_{\text{nonpen}} = c_0^{\text{np}} + \sum_{t=0}^{T-2} \sum_{g=0}^{2A-1} \sum_{m=0}^{2} \min(0, q_{t,g}) + \sum_{t=0}^{T-1} \left[ n_{\text{blk}} \min\!\big(0, \lambda_{\min}(H_t)\big) + \sum_{i=1}^{n_{\text{blk}}} \min\!\big(0, \ell_{t,i}^{\text{np}} - d_{t,i}\big) \right],$$
where $n_{\text{blk}} = 6A + 11$ is the per-period block size and $c_0^{\text{np}} = \text{offset} - T P (C^2 + B^2)$.
Across all 128 instances (`witnesses/qoblib/qoblib_witness_manifest.json`), $\text{LB}_{\text{infeas}} = \text{LB}_{\text{nonpen}} + P$ exceeds the feasible incumbent $\text{UB}^*$ by $9.09 \times 10^6$ to $9.70 \times 10^6$ on `a010` and by $6.88 \times 10^6$ to $8.89 \times 10^6$ on `a050` ($\ge 7,706,150.2$ on all 24 proved `a050` instances), exceeding binary64 eigenvalue error tolerances by more than twelve orders of magnitude and excluding every infeasible bitstring in $\{0, 1\}^n$.

### 3.2 Exact Twin-Count Layered DP for `a010_*_b004` (`solve_portfolio_dp.cpp`)

For $A = 10$ ($G = 20$ twin groups), $k_{t,g} \in \{0, 1, 2, 3\}$, and $B = 4$, the cash constraint $-5 \le \sum_{a=0}^9 (k_{t,2a} - k_{t,2a+1}) \le 10$ is redundant because $|\sum_{a=0}^9 (k_{t,2a} - k_{t,2a+1})| \le \sum_{g=0}^{19} k_{t,g} \le 4$.
Consequently, the exact feasible per-period state space $S = \{k \in \{0, 1, 2, 3\}^{20} : \sum_g k_g \le 4\}$ is downward-closed ($k, k' \in S \implies \min(k, k') \in S$) and has cardinality $|S| = 10{,}606$, with each state packed into a 40-bit `uint64_t`.
Because every pair $(k, k') \in S^2$ factors through $u^* = \min(k, k') \in S$ with $|k'_g - k_g| = (k_g - u^*_g) + (k'_g - u^*_g)$ and $w_{t,g} = -q_{t,g}/2 \in \mathbb{Z}_{\ge 0}$, running a full decreasing pass ($3 \to 2 \to 1 \to 0$) across all 20 coordinates followed by a full increasing pass ($0 \to 1 \to 2 \to 3$) across all 20 coordinates computes the exact minimum over all $|S|^2 \approx 1.12 \times 10^8$ transitions in $O(20 |S|)$ operations per period in exact 64-bit / 128-bit integer arithmetic.

- **Hyperparameters:** None (exact zero-approximation solver).
- **Results (Dantzig):** Proves global optimality on **64/64** `a010_*_b004` instances in **2.84 s** total wall time (mean `0.044 s`, range `0.025–0.062 s`), closing all **38** instances left open by the archived 1-hour Gurobi 12.0.1 baseline (`20250819_MIP_Schicker`). Every reconstructed binary vector is independently verified in exact integer arithmetic against the raw `.qs.xz` QUBO and verified bit-for-bit in exact rational arithmetic by `check_portfolio`.

### 3.3 Exact Twin-Symmetry Spectral-Shift OA-MILP for `a050_*_b020` (`portfolio_a050_common.py`, `certify_a050_8.py`, `sweep_a050_all48.py`, `run_dantzig_a050_all64.py`)

All 64 `a050_*_b020` instances were freshly executed on Dantzig (`src/python/run_dantzig_a050_all64.py`, Python `3.12.16`, HiGHS `1.16.1`) with the current hardened model-verification, `VALID_MIP_DUAL_STATUSES` status enforcement, and exact `Decimal` downward-flooring (`bound_is_floored = True`) pipeline.

For $A = 50$ ($G = 100$ twin groups) and $B = 20$, the discrete state space is too large for explicit DP enumeration.
Because Zimpl rounds individual QUBO coefficients to integers, a period twin Hessian $M_t \in \mathbb{R}^{100 \times 100}$ can have a small negative or near-zero minimum eigenvalue $\lambda_{\min}(M_t) < 10^{-3}$.
Whenever $\lambda_{\min}(M_t) < 10^{-3}$, we apply $\delta_t = \max(0, -\lambda_{\min}(M_t)) + 10^{-3}$ (and $\delta_t = 0$ otherwise). This makes $\tilde{M}_t = M_t + \delta_t I$ strictly positive definite, while the quadratic diagonal compensation $-\frac{1}{2} \delta_t k_{t,g}^2$ is linearized exactly on $k_{t,g} \in \{0, 1, 2, 3\}$ using unary threshold binaries $b_{t,g,1} \ge b_{t,g,2} \ge b_{t,g,3} \in \{0, 1\}$ with $k_{t,g} = b_{t,g,1} + b_{t,g,2} + b_{t,g,3}$ and $k_{t,g}^2 = b_{t,g,1} + 3 b_{t,g,2} + 5 b_{t,g,3}$.
Introducing epigraph variables $\theta_t \ge \frac{1}{2} k_t^\top \tilde{M}_t k_t$ yields an exact convex mixed-integer quadratic program (MIQP) solved in two phases with HiGHS `1.16.1`:

1. **Phase 1 (Kelley LP Outer Approximation):** Runs up to 80 (strict certifier) or 150 (open-bound sweep) LP rounds, adding supporting hyperplanes at both the current LP iterate and a smoothed iterate ($0.7 k_{\text{smooth}} + 0.3 k_{\text{cur}}$) whenever epigraph violation exceeds 0.05–0.10.
2. **Phase 2 (Iterative OA-MILP):** Integrality is enforced on $k$ when $\delta_t = 0$ and on the unary binaries $b$ when $\delta_t > 0$ (which implies $k \in \mathbb{Z}$). HiGHS runs with 4 threads per worker: `mip_abs_gap = 0.15` for strict optimality certification (requiring conservatively floored margin $\ge 0.75$ above $\text{UB}^* - 1$ on `results/a050_easy16_certs.json`, `results/a050_8_strict_certs.json`, and `l=5e-5` under a `180 s` cap), and progressive gap harvesting (`mip_abs_gap = 0.95`, `90 s` cap) for the 32 open $\lambda \ge 10^{-4}$ instances archived in `results/a050_open40_with_k.json`. At every integer incumbent, exact supporting cuts are added and the raw `.qs.xz` objective is evaluated in exact integer arithmetic.

- **Results (Dantzig, HiGHS `1.16.1`):**
  - **16/16** `l0` and `l1e-6` instances are certified optimal in `1.24–6.62 s` each (minimum conservatively floored margin `0.9616`).
  - **8/8** open `l1e-5` instances are certified optimal in `3.98–80.30 s` per instance, each with a conservatively floored HiGHS dual lower bound exceeding $\text{UB}^* - 1$ by at least `0.8508` units (for example, `a050_t10_orig_b020_l1e-5` is certified at `-478,956` with conservatively floored $\text{LB} = -478{,}956.01$ in `5.42 s`, compared with the archived 1-hour Gurobi $\text{LB} = -486{,}617.2$).
  - **48/48** open `a050_*_b020` instances strictly improve the optimality lower bound over the archived 1-hour Gurobi 12.0.1 baseline (the 8 closed `l1e-5` instances in `3.98–80.30 s` and the 40 remaining open $\lambda \ge 5 \times 10^{-5}$ instances in `90.8–182.5 s` per instance; for example, `a050_t15_s00_b020_l1e-2` tightens the dual bound from `-1,411,947.89` to `-247,871.98` in `92.08 s`). On the 40 remaining open instances, all 40 OA-MILP primals remain strictly worse than archived QOBLIB BKVs (`0.0134%` to `97.7046%` primal gap; `8` remain at the all-cash `-1,000`/`-1,500` portfolio) and are submitted as valid dual-bound-focused feasible solutions alongside strictly tighter conservatively floored dual lower bounds.
  - **Verification scope:** All **128/128** canonical `.sol` files pass QOBLIB's `check_portfolio` Rust checker, `qoblib-check-submission --strict-problem-match`, and `qoblib-check-bkv` with `0` errors. Optimality certification on the 24 solved `a050` instances relies on HiGHS `1.16.1` floating-point MILP dual bounds and binary64 spectral shifts (minimum conservatively floored margin `0.8508`, floored spectral infeasibility-exclusion gaps $\ge 7,706,150.2$) without an independently replayable exact rational dual certificate.

### 3.4 Extended Direct-CSV Net-Position OA-MILP and Twin-DP for `a003`–`a005`, `a200`, `a400` (`portfolio_csv_solver.py`, `run_portfolio_all_sizes.py`, PR 2)

Beyond the 128 `a010`/`a050` instances with pre-built `.qs.xz` QUBOs, `06-portfolio` defines 224 canonical `(instance, budget, lambda)` pairs across `a003` (`32`), `a004` (`32`), `a005` (`32`), `a200` (`64`, `b050`), and `a400` (`64`, `b100`) that ship only raw `stock_prices.txt[.gz]` and `covariance_matrices.txt[.gz]` tables.
`src/python/portfolio_csv_solver.py` parses these tables directly using exact Zimpl round-half-away-from-zero integer arithmetic (`Decimal(..., ROUND_HALF_UP)`), eliminating `.qs.xz` serialization overhead and collapsing the $6A$ long/short copy variables into net integer positions $v_{t,a} \in \{-3, \dots, +3\}$ (reducing OA-MILP formulation density by ~6x on `a200`/`a400`), paired with `VALID_MIP_DUAL_STATUSES` verification, `bound_is_floored = True`, strict `0.75` certification margins, and single-asset 1D-DP primal coordinate polishing.

- **Results (Dantzig, 4 workers × 4 HiGHS `1.16.1` threads, `results/portfolio_all_sizes_224.json`, `witnesses/qoblib_extended/06-portfolio/`):**
  - **`a003`/`a004`/`a005` (`96/96` proved optimal):** Exact net-position twin-count layered DP ($|S| = 84$, `487`, and `991`) proves all `96` instances in `0.19 s` combined DP time (`0.28 s` wall).
  - **`a200` (`b050`, `16/64` certified optimal; `64/64` finite floored dual bounds):** Certifies all `8/8` $\lambda = 0$ instances (`1.07–2.63 s` each) and all `8/8` $\lambda = 10^{-6}$ instances (`2.73–69.13 s` each, minimum floored margin `0.8576`), with `l=1e-5` optimality gaps `0.0345%`–`0.2635%`.
  - **`a400` (`b100`, `8/64` certified optimal; `64/64` finite floored dual bounds):** Certifies all `8/8` $\lambda = 0$ instances (`2.14–4.80 s` each), with `l=1e-6` optimality gaps `0.0023%`–`0.1928%` (`po_a400_t10_s00_b100_l1e-6` reaches `0.0023%`).
  - **Aggregate & Verification:** `120/224` proved optimal, `224/224` finite conservatively floored dual lower bounds (`5` open `l=1e-2` runs remain at the all-cash `-1,000`/`-1,500` incumbent under the `35 s` high-$\lambda$ cap). All `224/224` canonical `.sol` files pass `check_portfolio`, `qoblib-check-submission --strict-problem-match`, and `qoblib-check-bkv` (`qoblib-submission/validation_extended_log.txt`).

## 4. QOBLIB `07-independentset`: Pruned Bitset Suffix-Merging DP and Certified Master LP

### 4.1 Exact Bitset Suffix-Merging DP (`bitset_dp_mis.cpp`)

For graphs with $n \le 256$, `bitset_dp_mis.cpp` orders vertices by reverse degeneracy (`order = deg`) and tracks exact DP states by the canonical 256-bit mask $U_i$ of unblocked suffix vertices remaining at stage $i$, merging any distinct prefix assignments that leave the same unblocked suffix $U_i$.
Each candidate state is pruned whenever its prefix cardinality plus a fast 64-bit wordwise greedy clique-cover upper bound $\text{CC}(U_i) \ge \alpha(G[U_i])$ does not strictly exceed the incumbent (warm-started by 400 randomized greedy restarts with fixed seed 42; state cap `max_states = 2,000,000`).

- **Results (Dantzig):** Proves exact global optimality on **30/50** QOBLIB `07-independentset` instances in **14.76 s** combined via pruned bitset suffix-merging DP without triggering the `max_states` truncation cap (all 30 match the `optimal` values previously closed by `20250715_MIP_Schicker`). On dense small-$\alpha$ graphs such as `brock200-1..4`, bitset DP finishes in `0.015–0.038 s` (compared with `5.55–7.57 s` in the archived Gurobi submission run on separate hardware). On sparse large-$\alpha$ instances such as `es60fst02` ($\alpha = 88$, `11.03 s` vs. `0.04 s`) and `sloane_1zc_128` ($\alpha = 18$, `1.15 s` vs. `0.22 s`), bitset DP is slower than the archived baseline. All 30 `.sol` files pass `check_stableset` and `qoblib-check-submission` with `0` errors.

### 4.2 Certified Master LP with Clique, Odd-Cycle, and Treewidth-DP Pricing (`cg_tw_dp_mis_v2.py`, `twdp_oracle.cpp`)

Across 11 large open `07-independentset` graphs (and 6 hard closed reference graphs, archived in `results/mis_open11_certified_lp.json`), we run a two-phase master LP separating maximal cliques and violated odd cycles in Phase 1 and bounded-treewidth partial subgraphs (partial $W$-trees with $W \in \{8, 10\}$ in `cg_tw_dp_mis_v2.py`; Phase 2 skipped on `C4000-5`) via exact VE pricing (`libtwdp.so`) in Phase 2, followed by exact `int64` dual scaling ($D = 100{,}000$) to produce a certified integer upper bound on $\alpha(G)$.
On the medium-sized closed core `C125-9` ($n = 125$), Phase-2 treewidth-DP cuts strictly tighten the LP beyond cliques and odd cycles (`43.06` to `41.97` to `41.54`, giving exact `int64` bound `41`).
On the 11 open instances ($n = 500$ to $4{,}000$), Phase-1 clique and odd-cycle separation produces all of the certified bound tightening, strictly beating the archived 2-hour Gurobi 12.0.1 dual bound on `frb100-40`, `keller6`, `C4000-5`, and `sorrell7` and matching the literature optimum on `frb53-24-1`, `frb59-26-2`, and `frb100-40`:

| Open Instance | $n$ | Best Known | Fortet LP | Archived 2-hr Gurobi UB | Phase 1 (Clq $\to$ +Odd) | Phase 2 (+TW-DP) | Exact `int64` UB | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frb53-24-1` | 1,272 | 52 | 636.0 | 53 | 53.00 $\to$ 53.00 | 53.00 | 53 | 2.92 |
| `frb59-26-2` | 1,534 | 58 | 767.0 | 59 | 59.00 $\to$ 59.00 | 59.00 | 59 | 3.64 |
| `frb100-40` | 4,000 | 94 | 2,000.0 | 328 | 100.00 $\to$ 100.00 | 100.00 | 100 | 12.8 |
| `keller6` | 3,361 | 59 | 1,680.5 | 243 | 63.00 $\to$ 63.00 | 63.00 | 63 | 36.8 |
| `C4000-5` | 4,000 | 18 | 2,000.0 | 4,000 | 403.78 $\to$ 403.78 | 403.78 | 403 | 37.5 |
| `sorrell7` | 2,048 | 198 | 1,024.0 | 268 | 237.40 $\to$ 237.40 | 237.40 | 237 | 24.0 |
| `socfb-trinity100` | 2,613 | 499 | 1,306.5 | 541 | 547.19 $\to$ 545.08 | 545.08 | 545 | 18.2 |
| `hamming10-4` | 1,024 | 40 | 512.0 | 47 | 51.20 $\to$ 51.20 | 51.20 | 51 | 21.7 |
| `C500-9` | 500 | 57 | 250.0 | 94 | 122.96 $\to$ 122.96 | 122.96 | 122 | 35.1 |
| `R_500_005_1` | 500 | 91 | 250.0 | 128 | 159.33 $\to$ 159.33 | 159.33 | 159 | 21.0 |
| `R_1000_005_1` | 1,000 | 117 | 500.0 | 252 | 280.12 $\to$ 280.12 | 280.12 | 280 | 30.8 |

## 5. QPLIB `sporttournament30–50` (Uncertified in `QUBOLib.jl` `v0.2.4-data+8`): Checkpointed-Traceback OpenMP Frontier DP

All 11 QPLIB maximization instances uncertified in `QUBOLib.jl` `v0.2.4-data+8` (`sporttournament30` through `sporttournament50`, spanning `QPLIB_3506` to `QPLIB_3877`, $n \in [435, 1{,}225]$) have bipartite thin-level interaction graphs with vanishing spin-domain linear fields ($h_i = 0$ for every vertex).
`solve_thin_level_openmp.cpp` exploits the exact integer spin energy $4f(x) = K + \sum_{u < v} q_{uv} s_u s_v$ (with $s_i = 2x_i - 1 \in \{-1, +1\}$), fixes one anchor spin on each frontier by global spin-flip symmetry to reduce active frontier width by one ($w \mapsto w - 1$) and halve the DP state-table size ($2^w \mapsto 2^{w-1}$), parallelizes level transitions across 12 OpenMP threads, and recovers the exact primal vector using two-level checkpointed traceback (writing frontier checkpoints to disk every $B$ stages with $B = \max(8, \min(64, \lfloor 450\text{ MiB} / 2^{w-1} \rfloor))$).
At the largest active frontier width ($w = 26$ on `QPLIB_3850`, $2^{25} = 33{,}554{,}432$ states), the two `int32_t` frontier arrays occupy 256 MiB and one `uint8_t` traceback block ($B = 14$ stages) occupies 448 MiB, keeping peak DP table memory at 704 MiB (under 750 MiB RAM).
Each instance is independently solved twice using forward and reversed thin-level traversals (`run_qplib_thin_level_openmp.jl`), and the reconstructed bitstring is verified in exact `Rational{BigInt}` arithmetic on the untouched native QPLIB model.

| Instance | Alias | $n$ | $|E|$ | Prev. Best | Exact Opt. | $\Delta$ | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `QPLIB_3738` | `sporttournament30` | 435 | 840 | 422 | 422 | 0 | 0.10 |
| `QPLIB_3506` | `sporttournament32` | 496 | 960 | 478 | 478 | 0 | 0.19 |
| `QPLIB_3832` | `sporttournament34` | 561 | 1,088 | 554 | 554 | 0 | 0.36 |
| `QPLIB_3877` | `sporttournament36` | 630 | 1,224 | 602 | 602 | 0 | 0.79 |
| `QPLIB_3706` | `sporttournament38` | 703 | 1,368 | 682 | 682 | 0 | 1.72 |
| `QPLIB_3838` | `sporttournament40` | 780 | 1,520 | 746 | 746 | 0 | 3.57 |
| `QPLIB_3822` | `sporttournament42` | 861 | 1,680 | 850 | 850 | 0 | 8.23 |
| `QPLIB_3650` | `sporttournament44` | 946 | 1,848 | 920 | 922 | +2 | 17.70 |
| `QPLIB_3642` | `sporttournament46` | 1,035 | 2,024 | 1,034 | 1,034 | 0 | 36.75 |
| `QPLIB_3693` | `sporttournament48` | 1,128 | 2,208 | 1,148 | 1,154 | +6 | 82.12 |
| `QPLIB_3850` | `sporttournament50` | 1,225 | 2,400 | 1,190 | 1,198 | +8 | 180.44 |

Total combined forward-pass, reversed-pass, and traceback wall time across all 11 double-pass certified proofs is **332.0 s**, with **0** forward-vs-reversed discrepancies and **0** `Rational{BigInt}` verification errors.

## 6. Preprocessing Synergy with `QUBOPreprocessing.jl` (3,975 Instances) and Constructive Guards

### 6.1 Experimental Protocol and Results (`QUBOPreprocessing.jl` `v0.2.3`, Fixed-Cutoff Sweep on Dantzig)

We evaluate all 3,975 frozen `QUBOLib.jl` v0.2.6 (`v0.2.4-data+8`) cohort instances (all 29 `MINLPLib`, all 23 `QPLIB`, all 433 `QOBLIB`, 2,610 sparse or structured `MQLib`, and 880 `arXiv` XORSAT instances) in one uniform Dantzig sweep (`16` single-threaded workers pinned one-to-one onto distinct physical cores) across three modes: Raw, Strong, and Weak (`schedule_budgeted!` in released `QUBOPreprocessing.jl` `v0.2.3`, General tree `6d4b5b81`, 5.0 s soft preparation target, `integerize_scale=false`, exported via `materialize(ws; rounding=:nearest)`).
The worker computes the exact LCM denominator scale $S$ of all rational coefficients before dispatch (accepting 64-bit scaled integers when $S \le 10^{11}$ and $\max|Sc| \le 10^{11}$, and falling back to IEEE 754 binary64 variable elimination otherwise; every retained integer-mode DP run uses $S = 1$).

The fixed-cutoff four-stage C++20 DP engine (6.0 s internal cooperative timer, ~256 MiB table cap) executes:
(1) zero-field hub gauge fixing ($|V_c| \ge 10$, exact zero Ising field $2L_i + \sum_{j \ne i} \tilde{Q}_{ij} = 0$, $d_{\max} \ge \max(8, 2\bar{d})$), followed by isolated-vertex fixing and component sorting;
(2) width screening across thin-level, min-fill, reverse min-fill, and reverse Cuthill-McKee orderings up to cohort max $n = 38{,}418$;
(3) min-fill variable elimination (VE, width cap $w \le 22$ and $3.2 \times 10^7$ cumulative table-entry cap) and spin-symmetric dense frontier DP (FDP, scaled-integer models only, effective width $\le 21$, 256 MiB cap);
and (4) scaled-integer backward min-sum mini-bucket elimination with min-marginal cost shifting (`MBE-MM`, $W_b = 10$, raised to $W_b = 12$ for frontier width $\ge 24$, frontier width cap `48`, $|V_c| \le 2{,}500$) pruned sparse FDP with a `500,000`-state per-layer cap.
Every returned primal vector is reconstructed into the original variable space and evaluated in exact `Rational{BigInt}` arithmetic on the stored native QUBO inside the worker, recording `0` primal verification errors, `0` cross-mode exact mismatches, and `0` conflicts with stored `QUBOLib.jl` `proven_optimal = 1` records.

- **Closures (`3,095` non-planted instances):** Raw closes **883** (`843` VE, `28` dense FDP, `12` pruned sparse FDP; `732` exact-integer + `151` binary64 VE). Strong closes **1,073** (`574` at 0 variables + `499` via DP [`487` VE, `6` dense FDP, `6` pruned FDP]; net `+190` over Raw, with `9` Raw-only losses). Weak closes **1,110** (`621` at 0 variables + `489` via DP [`477` VE, `6` dense FDP, `6` pruned FDP]; net `+227` over Raw, comprising `236` gains [`167` at 0 variables + `69` via residual DP: `68` VE and `1` pruned] minus `9` Raw-only losses, and net `+37` over Strong). Across the full `3,975`-instance cohort, Weak closes `37` instances that Strong leaves unsolved (`32` at 0 variables and `5` via DP), while Strong closes `0` instances that Weak misses.
- **Width Reduction, Speedups, and End-to-End Overhead:** Among the `1,869` non-planted instances where Weak reduces variable count, the recorded solver elimination-width field `mf_w` strictly decreases on `1,226` (`65.6%`), remains unchanged on `485`, and increases on `158`. Across the full `3,975`-instance cohort (`1,748` jointly solved = `874` non-planted + `874` planted), four nested cumulative subsets achieve shifted geometric mean (0.01 s shift) DP speedups of `2.55x` overall ($N = 1{,}748$, `12.2x` peak-state ratio), `4.31x` for Raw DP $\ge 0.01$ s ($N = 304$, `72.4x`), `12.99x` for Raw DP $\ge 0.50$ s ($N = 29$, `628.0x`), and `7.99x` for Raw DP $\ge 1.00$ s ($N = 3$, `128.0x`). Including preprocessing overhead, Weak combined prep+DP shifted geometric mean time is slower on the fast subsets (`0.029` vs. `0.005 s` for $N = 1{,}748$; `0.361` vs. `0.056 s` for $N = 304$), crosses over to an end-to-end speedup at Raw DP $\ge 0.50$ s (`0.422` vs. `0.861 s`, **2.04x** across $N = 29$, `12` zero-variable residuals), and reaches **3.18x** at Raw DP $\ge 1.00$ s (`0.900` vs. `2.861 s` across $N = 3$, `1` zero-variable residual).
- **Certification Scope and Catalog Impact:** Combined with the `6` additional OpenMP QPLIB runs, the campaign returns optimal statuses on **1,610** `QUBOLib.jl` (`v0.2.4-data+8`) entries lacking a stored optimality flag: `1,604` from the sweep plus `6` OpenMP QPLIB runs (`1,470` exact-integer proofs total: `596` non-planted + `874` planted; plus `140` continuous-weight/rounded non-planted statuses: `134` binary64 VE [`131` exact-residual + `3` rounded-residual] and `6` rounded empty-residual). Within the `1,604` sweep entries, `282` overlap the `v0.2.3` replay-certified census of `qubo-preprocessing-benchmarks` (`278` non-planted and `4` planted) and `870` are remaining planted `arXiv` controls, leaving **452** additional non-planted sweep entries (`384` retained from Raw and `68` from Weak): `331` exact scaled-integer statuses (`330` integer-objective DP solves + `1` zero-variable Weak reduction) and `121` binary64/rounded statuses (including `3` rounded VE exports). The witness archive also records **220** strict incumbent improvements over stored `QUBOLib.jl` values (`91` `SteinLib`, `74` `ImageSegmentation`, `40` `Rudy`, `10` `BiqMac`, `3` `QPLIB`, `1` `G-set`, and `1` `Literature`; `106` exact-integer proofs and `114` continuous-weight verified incumbents). In the `282`-instance census overlap, all `263` exact-residual integer-classified witnesses (`139` DP + `124` empty-residual) and all `6` rounded empty-residual witnesses match identically, whereas `8` of `13` overlapping Raw binary64 VE witnesses return strictly suboptimal assignments (relative gaps $5.6 \times 10^{-19}$ to $5.2 \times 10^{-16}$). Binary64 VE statuses are therefore treated as numerical solutions without a certified error bound, not as exact proofs; among the `134` retained binary64 VE witnesses, `57` have another mode in the same sweep achieving a strictly better rational objective. Unlike replay-certified empty-residual proofs, optimality statuses on nonzero preprocessed residuals do not execute independent reduction-chain replay and trust both residual export and the DP solver.

### 6.2 Thin-Level Guard and Zero-Field Hub Gauge Before Preprocessing (`v0.2.3`, `test_thin_level_and_hub_guard.jl`)

Diagnostic inspection of the `9` non-planted Raw-only losses in the `v0.2.3` sweep showed that `6` of `9` occur on `QPLIB` `sporttournament30–38` thin-level graphs (`QPLIB_3506`, `3705`, `3706`, `3738`, `3832`, `3877`), where vanilla Weak eliminates degree-2 boundary vertices, adding fill edges between their neighbors that raise graph degeneracy from `2` to `4` and double active frontier width while leaving min-fill width unchanged.
We evaluate two constructive guards in single-process runs on Dantzig (`QUBOPreprocessing.jl` `v0.2.3`, 5.0 s preparation target, 6.0 s DP cap) across all `23` `QPLIB` instances, all `29` `MINLPLib` instances, and `3` `MQLib` ablation instances (`55` instances total, `0` verification errors):

| Cohort | Configuration | Optimal | Gained | Raw Losses | Mean $n_{\text{res}}$ |
|---|---|---:|---:|---:|---:|
| `QPLIB` (23) | Raw + DP | 9/23 | 0 | 0 | 533.6 |
| `QPLIB` (23) | Weak (vanilla) + DP | 4/23 | 1 | 6 | 490.0 |
| `QPLIB` (23) | Weak + thin-level guard + DP | 10/23 | 1 | 0 | 513.4 |
| `QPLIB` (23) | Hub gauge + Weak + thin-level guard + DP | 10/23 | 1 | 0 | 513.4 |
| `MINLPLib` (29) | Raw + DP | 9/29 | 0 | 0 | 916.3 |
| `MINLPLib` (29) | Weak (vanilla) + DP | 11/29 | 2 | 0 | 589.6 |
| `MINLPLib` (29) | Weak + thin-level guard + DP | 11/29 | 2 | 0 | 593.3 |
| `MINLPLib` (29) | Hub gauge + Weak + thin-level guard + DP | 13/29 | 4 | 0 | 556.1 |
| `MQLib` ablation (3) | Raw + DP | 2/3 | 0 | 0 | 11,159.3 |
| `MQLib` ablation (3) | Weak (vanilla) + DP | 0/3 | 0 | 2 | 4,561.7 |
| `MQLib` ablation (3) | Weak + thin-level guard + DP | 0/3 | 0 | 2 | 4,555.3 |
| `MQLib` ablation (3) | Hub gauge + Weak + thin-level guard + DP | 0/3 | 0 | 2 | 4,555.3 |

The $O(n + |E|)$ thin-level guard restricts all `15` detected `QPLIB` thin-level graphs to zero-fill variable-fixing passes (weak unary dominance and roof duality with `contract_scc=false`), eliminating all `6/6` vanilla Weak losses on `QPLIB`.
Applying exact zero-field hub gauge fixing ahead of `QUBOPreprocessing.jl` activates on `14` `MINLPLib` Chimera encodings, collapses both 2,032-variable `chimera_mis` instances to 0 residual variables in under `0.3 s`, and unlocks `chimera_k64ising-01.pip` ($n = 1{,}192$) and `chimera_k64ising-02.pip` ($n = 1{,}225$) from intractable residuals (widths `44` and `42` under vanilla Weak) to `15`-variable width-`8` residuals solved by exact VE.
On the `MQLib` losses (`imgseg_26031`, `imgseg_33066`, and `gka.3b` in the 16-worker sweep / `g002963` in the 3-instance ablation), neither guard triggers because fill-in increases `imgseg` min-fill width from `22` to `23–24` past the fixed VE cap while `gka.3b` (`n = 40 \to 32`) hits the `6.0 s` pruned-DP timer.

### 6.3 Budget-Driven Auto-Limit Companion Sweep (`HEAD` PR #7 Engine + `QUBOPreprocessing.jl` `v0.2.3` on Dantzig)

To evaluate the current `HEAD` budget-driven resource-management engine (PR #7, plus strict `NUMERICAL` status separation for non-exact continuous-weight runs) under the exact same `QUBOPreprocessing.jl` `v0.2.3` environment without altering the canonical Section 6.1 fixed-cutoff baseline or synced paper tables, we ran a fresh companion sweep over all `3,975` instances (`11,925` runs) on Dantzig across `16` pinned single-threaded workers (`1,024 MiB/worker`, `0` watchdog pauses, `5.0 s` prep target, `6.0 s` cooperative DP target, full SHA-256 binary/worker/manifest/HDF5 provenance recorded in `results/qubolib_dp_autobudget_metrics.json`).
Passing `--mem-limit-mib 1024 --ve-max-w 0 --pruned-max-fw 0 --wmb-wb 0 --max-states 0` sends `PROBLEM_BUDGET` and lets `qubo_dp_unified` derive `derived_ve_max_w = 25`, `derived_dense_max_eff_w = 25`, unbounded `pruned_max_fw` (switching to `WideKey` dynamic bitsets above 126 frontier variables), `derived_max_states = 5,368,709`, and `derived_wmb_wb = 10` (bumped to `12` in Stage 4 for `fw >= 24`).

Because `HEAD` cleanly separates continuous-weight / rounded completions into status `NUMERICAL` (`501` runs: `153` Raw, `174` Strong, `174` Weak) rather than reporting them as `OPTIMAL*`, the table below reports **both** strict exact-integer `OPTIMAL*` proofs and combined `OPTIMAL* + NUMERICAL` completions alongside Section 6.1:

| Metric | Sec. 6.1 Fixed-Cutoff (`v0.2.3`) | Auto-Budget Strict `OPTIMAL*` (`HEAD` + `v0.2.3`) | Auto-Budget Combined `OPTIMAL* + NUMERICAL` |
|---|---:|---:|---:|
| Non-planted (`3,095`): Raw | 883 (`732` exact + `151` b64) | 778 | 931 (`+48` vs 6.1) |
| Non-planted (`3,095`): Strong (`0 + DP`) | 1,073 (`574 + 499`) | 931 (`531 + 400`) | 1,105 (`+32` vs 6.1) |
| Non-planted (`3,095`): Weak (`0 + DP`) | 1,110 (`621 + 489`) | 966 (`576 + 390`) | 1,140 (`+30` vs 6.1) |
| Non-planted (`3,095`): Weak Raw-only losses | 9 | 8 | 8 (`-1` vs 6.1) |
| Planted `arXiv` (`880`): Raw / Strong / Weak | 874 / 874 / 874 | 880 / 880 / 880 | 880 / 880 / 880 (`+6`) |
| Full cohort (`3,975`): Raw / Strong / Weak | 1,757 / 1,947 / 1,984 | 1,658 / 1,811 / 1,846 | 1,811 / 1,985 / 2,020 |
| Unflagged `QUBOLib.jl` sweep (`+6` OpenMP QPLIB) | 1,604 (`1,610`; `1,470` exact) | 1,495 exact (`1,501` total exact) | 1,639 (`1,645`, `+35` vs 6.1) |
| Recorded `SKIPPED_WIDTH` / `BOUND_ONLY` (of 11,925) | 5,690 / 0 | 0 / 0 | 0 / 0 |
| Recorded `TIME_LIMIT` / `MEM_LIMIT` (of 11,925) | 246 / 301 | 2,274 / 3,835 | 2,274 / 3,835 |
| End-to-end Weak SGM speedup (Raw DP $\ge 0.50$ s) | 2.04x ($N = 29$) | **4.69x** ($N = 46$) | — |
| End-to-end Weak SGM speedup (Raw DP $\ge 1.00$ s) | 3.18x ($N = 3$) | **5.61x** ($N = 24$) | — |

Audit checks on the Dantzig `HEAD` + `v0.2.3` auto-budget sweep record `0` worker errors, `0` primal verification failures, `0` exact or rounded cross-mode mismatches, `0` conflicts with stored `QUBOLib.jl` `proven_optimal = 1` records, and **0** discrepancies across all **15,183** exact-integer cross-sweep overlap pairs against Section 6.1 (bit-identical in `Rational{BigInt}`).
Raising the memory-derived VE ceiling to `25` solves all `6` remaining planted `arXiv` controls (`880/880` across all three modes), closes both `ImageSegmentation` Section 6.1 losses (`imgseg_26031` and `imgseg_33066`) and `gka.3b` under Weak, adds `2` new exact-integer strict incumbent improvements (`SteinLib/g002181.txt` and `SteinLib/g003061.txt`, bringing strict exact-integer sweep improvements to `104`, or `107` with the `3` OpenMP QPLIB proofs), and exercises arbitrary-width `WideKey` (`fw > 126`) on `219` Raw, `162` Strong, and `162` Weak runs (solving `1` Raw `WideKey` instance to exact optimality) and disk-checkpointed dense FDP on `11` Raw runs with `0` out-of-memory failures.
The `8` remaining Weak Raw-only losses in the auto-budget sweep are the `6` unguarded `QPLIB` thin-level models plus `gka.3c.txt` and `OR-Library/g001753.txt`.

## 7. Witness Verification and Reproducibility

All canonical witness sets in `witnesses/` are checked by `src/python/verify_witnesses.py` (which re-evaluates raw QOBLIB models when `--qoblib-dir` is supplied, re-evaluates all `11` QPLIB and `1,610` QUBOLib primal objectives in exact `Fraction` arithmetic against `archive.h5` when `--h5-path` is supplied, and verifies manifest flags, file integrity, witness lengths, and archive counts) and the official QOBLIB Rust checkers (`qoblib-submission/validation_log.txt` and `qoblib-submission/validation_extended_log.txt`):

- `witnesses/qoblib/06-portfolio/`: `128` verified `.sol` files and manifest (`128/128` passed `check_portfolio` and `qoblib-check-submission`, PR 1).
- `witnesses/qoblib_extended/06-portfolio/`: `224` verified canonical `.sol` files for `a003`–`a005`, `a200`, `a400` (`224/224` passed `check_portfolio` and `qoblib-check-submission`, PR 2).
- `witnesses/qoblib/07-independentset/`: `30` verified `.sol` files and manifest (`30/30` passed `check_stableset` and `qoblib-check-submission`, PR 1).
- `witnesses/qplib_open11/`: `11` double-pass verified `.sol` files and manifest.
- `witnesses/qubolib/`: `qubolib_1610_new_proofs.jsonl.gz` (all `1,610` full binary witnesses from `v0.2.3` fixed-cutoff + OpenMP QPLIB) and `qubolib_220_incumbent_improvements.csv`.
- `results/mis_open11_certified_lp.json`: Frozen table of the `11` open and `6` hard closed `07-independentset` Certified Master LP bounds.

Separately from `verify_witnesses.py`, the companion `HEAD` + `v0.2.3` auto-budget archive (`results/qubolib_dp_sweep_autobudget_raw.jsonl.gz`), summary (`results/qubolib_dp_study_autobudget_summary.json`), and frozen A/B metrics (`results/qubolib_dp_autobudget_metrics.json`, Section 6.3) have every returned primal witness verified inside `run_qubolib_dp_worker.jl` in exact `Rational{BigInt}` arithmetic on `archive.h5` and are checked for archive completeness, summary consistency, and `15,183`-pair cross-sweep parity against Section 6.1 by `tests/test_issue5_portability_and_verifier.py`.

## 8. Conclusions and Limitations

Across QOBLIB, QPLIB, and `QUBOLib.jl`, exploiting explicit problem structure (twin-count symmetry, exact unary quadratic shifts, net-position compaction, spin-reversal gauge invariance, and thin-level decompositions) enables exact DP and convexified OA-MILP solvers to close benchmarks that remain open under 1-hour general-purpose MIP baselines, while `QUBOPreprocessing.jl` `v0.2.3` substantially expands the reach of general treewidth-based DP.
Four concrete limitations bound these results and motivate future work:

1. **Width-aware reduction rules:** Under the Section 6.1 fixed-cutoff protocol (`ve_max_w = 22`, `pruned_max_fw = 48`), three `MQLib` losses remain unresolved under our current guards (`imgseg_26031`, `imgseg_33066`, and `gka.3b`). While raising the memory-derived VE ceiling to `25` in the Section 6.3 auto-budget sweep closes all three under Weak, two boundary losses remain (`gka.3c.txt` and `OR-Library/g001753.txt`). Avoiding fill-in losses across arbitrary solver caps requires width-aware acceptance rules that reject reductions pushing heuristic width across active limits.
2. **Independent exact replay for nonzero reduction chains:** While every returned primal witness and all `220` strict incumbent improvements are verified in exact `Rational{BigInt}` arithmetic on the stored native QUBO, certifying optimality of nonzero preprocessed residuals at the same assurance level as empty-residual proofs requires replaying the full nonzero reduction chain and integrating exact-rational verification on continuous-weight instances.
3. **Primal search on high-$\lambda$ `a050`, `a200`, and `a400` portfolio instances:** On the `40` remaining open `a050_*_b020` instances and the `5` open `l=1e-2` `a200`/`a400` instances remaining at all-cash under short caps, OA-MILP substantially tightens dual bounds yet benefits from coupling a dedicated twin-count primal heuristic or longer branch-and-cut budgets.
4. **Targeted treewidth-DP pricing inside maximum independent set (MIS) branch-and-bound:** On large open `07-independentset` graphs ($n = 500$ to $4{,}000$), maximal cliques and odd cycles dominate at the root LP, whereas bounded-treewidth pricing improves bounds on smaller dense cores (`C125-9`), pointing to selective deployment at deeper branch-and-bound nodes where fractional support shrinks below roughly 150 vertices.

## 9. References and Forthcoming Manuscripts

1. T. Koch et al., *Quantum Optimization Benchmarking Library (QOBLIB)*, Zuse Institute Berlin, 2025. Repository: `https://github.com/ZIB-AOPT/QOBLIB`.
2. `QUBOLib.jl` v0.2.6 (`v0.2.4-data+8`) and `QUBOPreprocessing.jl` v0.2.3, JuliaQUBO ecosystem (`https://github.com/JuliaQUBO`).
3. **Forthcoming (QUBO Preprocessing):** D. E. Bernal Neira and S. Gusev, *"Certified Polynomial-Time Preprocessing and Coercive-Field Reductions for Binary Quadratic Optimization"*, manuscript in preparation (Purdue University / SECQUOIA). Integrates the preprocessing-plus-DP synergy study and thin-level / zero-field hub-gauge ablation summarized in Section 6.
4. **Forthcoming (Agent Swarms for MINLP Solvers):** S. Gusev and D. E. Bernal Neira, *"Automated research on the mathematics and algorithms of MINLP solvers with agent swarms"*, manuscript in preparation (Purdue University / SECQUOIA). Develops the agent-swarm MINLP solver research workflow and accompanying supplement containing the thin-level Boolean optimization and exact frontier DP framework (`SCIP` and `Discopt`) extended in this report.
