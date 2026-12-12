# Exact and Pruned Dynamic Programming for QUBO: QOBLIB Certificates, QPLIB `sporttournament` Proofs, and Synergy with `QUBOPreprocessing.jl`

**Authors:** David E. Bernal Neira, Sergey Gusev (SECQUOIA, Purdue University)
**Date:** 2026-12-06 (updated 2026-12-12)
**Repository:** `SECQUOIA/qubo-dp-qoblib`

## 1. Overview

This report documents the algorithms, formulations, hyperparameters, computing environment, and independent verification audits behind our exact dynamic programming (DP), outer-approximation mixed-integer linear programming (OA-MILP), and preprocessing-plus-DP campaign across QOBLIB, QPLIB, and `QUBOLib.jl`.

Across these benchmarks, we establish five bounded, verified outcomes:

1. **QOBLIB `06-portfolio` (128 instances):** We prove global optimality on all 64 of 64 `a010_*_b004` unconstrained quadratic optimization (UQO) instances in 1.97 s total (closing 38 instances that timed out at 1 hour in the archived Gurobi 12.0.1 baseline `20250819_MIP_Schicker`) and certify global optimality on 24 of 64 `a050_*_b020` instances (16 `l0`/`l1e-06` instances in 0.63–5.52 s each, plus all 8 open `l1e-05` instances in 4.93–88.12 s each with a HiGHS dual-bound certification margin of at least 0.858 units above the next integer objective), while strictly tightening the optimality lower bound over the archived 1-hour Gurobi baseline on all 48 of 48 open `a050_*_b020` instances. Combined, this closes 46 instances left open by `20250819_MIP_Schicker` (reducing open instances from 86 to 40) and proves 66 instances currently labeled `best known` in `06-portfolio/solutions/` (22 of our 88 proved instances were already marked `optimal`).
2. **QOBLIB `07-independentset` (50 instances):** We prove exact optimality on 30 of 50 instances via pruned bitset suffix-merging DP (state-merged search with clique-cover bounding rather than tree-based branch-and-bound; all 30 were previously closed by the archived Gurobi binary linear programming [BLP] baseline) and compute exact `int64`-certified master linear programming (LP) upper bounds across 11 open instances (and 6 hard closed instances), strictly tightening the archived 2-hour Gurobi dual bound on `frb100-40`, `keller6`, `C4000-5`, and `sorrell7`.
3. **QPLIB `sporttournament30–50` uncertified in `QUBOLib.jl` `v0.2.4-data+8` (11 instances):** We prove exact optimality on all 11 of 11 QPLIB maximization instances lacking a proof flag in `QUBOLib.jl` `v0.2.4-data+8` (spanning `QPLIB_3506` to `QPLIB_3877`) in 332.0 s combined solver wall time (analytical DP table memory peak 704 MiB, under 750 MiB) across 12 OpenMP threads via checkpointed-traceback spin-symmetric frontier DP, cross-checked by matching forward and reversed passes. Reconstructed witnesses improve the stored `QUBOLib.jl` `v0.2.4-data+8` values on `QPLIB_3650` (920 to 922), `QPLIB_3693` (1,148 to 1,154), and `QPLIB_3850` (1,190 to 1,198); live `qplib.zib.de` (accessed 2026-12-10) already lists updated values for all three (`922`, `1,154`, and `1,198`).
4. **QUBOLib + QOBLIB Preprocessing Synergy (3,975 instances, 11,925 runs):** We evaluate Raw, Strong, and Weak `QUBOPreprocessing.jl` v0.2.0 (`schedule_budgeted!`, 5.0 s soft target, `integerize_scale=false`) paired with a unified exact and pruned DP engine (6.0 s internal solver limit). Across the 3,095 non-planted instances, Weak + DP returns optimal statuses on 1,115 instances versus 903 for Raw (net +212: 222 gained, with 156 at zero variables and 66 via residual DP, minus 10 lost) and 1,079 for Strong (net +36). Across the four nested cumulative subsets of jointly solved instances from the full 3,975-instance cohort (3,095 non-planted plus 880 planted `arXiv` controls), only the Raw DP $\ge 1.00$ s subset ($N = 11$, 6 reduced to zero variables under Weak) achieves a lower shifted geometric mean combined preparation-plus-DP time (2.085 s to 0.700 s, 2.98x ratio; 21.41x DP-only ratio), whereas faster subsets are slower end to end. Combined with the 6 additional OpenMP QPLIB runs, the campaign supplies 1,619 optimal statuses for `QUBOLib.jl` entries lacking a stored optimality flag (`Solutions.optimal = 1` / `SolutionRecords.proven_optimal = 1` in `index.db`): 1,613 from the sweep (280 overlapping the parent census of `qubo-preprocessing-benchmarks`, including 4 planted controls; 870 remaining planted `arXiv` controls; and 463 additional non-planted entries, comprising 341 exact scaled-integer statuses and 122 binary64 VE statuses, including 3 rounded exports) plus 6 OpenMP QPLIB runs (1,478 exact-integer proofs total: 604 non-planted + 874 planted; plus 141 continuous-weight non-planted statuses: 135 binary64 VE and 6 rounded empty-residual). It also records 219 independently verified strict incumbent improvements over stored `QUBOLib.jl` values under the $10^{-5}\max(1,|v|)$ threshold.
5. **Targeted Preprocessing Guards (55-instance single-process ablation):** We test an $O(n + |E|)$ thin-level graph detector that disables elimination, pair-relation, star-triangle, and block reductions on all 15 detected `QPLIB` graphs (leaving their variable counts unchanged) and eliminates all 8 of 8 single-process Weak losses on `QPLIB` (raising solves from 3 of 23 to 11 of 23 with 0 losses). Applying exact zero-field hub gauge fixing before preprocessing raises `MINLPLib` solves from 11 of 29 to 13 of 29. Neither guard triggers on the 3 `MQLib` losses (2 fill-in cases and 1 pruned-search state-cap case), which remain unsolved under Weak.

## 2. Computing Environment and Software Versions

All timings and verification runs were executed on a single workstation with fixed software versions:

- **CPU:** Intel(R) Xeon(R) w5-2565X (18 physical cores, 36 logical threads, x86_64 AVX-512).
- **Memory:** 39 GiB RAM.
- **Operating System:** Ubuntu Linux x86_64.
- **C++ Toolchain:** `g++ 13.3.0`, compiled with `-O3 -std=c++20 -march=native` (plus `-fopenmp` for `solve_thin_level_openmp.cpp`).
- **Python Environment:** Python 3.13.5, `numpy`, `scipy`, and `highspy` (HiGHS 1.14.0), with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.
- **Julia Environment:** Julia 1.10.11 (`+1.10`), `QUBOPreprocessing.jl` v0.2.0 (tree hash `5fffe1ae`), `QUBOLib.jl` v0.2.6 (frozen data release `v0.2.4-data+8`, artifact tree `db23630c10bf992c60033093eb46067fad78ccaa`), `QUBOTools.jl` v0.16.4, `HDF5.jl`, and `JSON.jl`.
- **QOBLIB Validators:** Official Rust checkers `06-portfolio/check` (`check_portfolio`) and `07-independentset/check` (`check_stableset`), together with the CI tool `qoblib-check-submission` from upstream `ZIB-AOPT/QOBLIB` commit `55384509a6`.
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
Across all 128 instances (`witnesses/qoblib/qoblib_witness_manifest.json`), $\text{LB}_{\text{infeas}} = \text{LB}_{\text{nonpen}} + P$ exceeds the feasible incumbent $\text{UB}^*$ by $9.09 \times 10^6$ to $9.70 \times 10^6$ on `a010` and by $6.88 \times 10^6$ to $8.89 \times 10^6$ on `a050`, exceeding binary64 eigenvalue error tolerances by more than twelve orders of magnitude and excluding every infeasible bitstring in $\{0, 1\}^n$.

### 3.2 Exact Twin-Count Layered DP for `a010_*_b004` (`solve_portfolio_dp.cpp`)

For $A = 10$ ($G = 20$ twin groups), $k_{t,g} \in \{0, 1, 2, 3\}$, and $B = 4$, the cash constraint $-5 \le \sum_{a=0}^9 (k_{t,2a} - k_{t,2a+1}) \le 10$ is redundant because $|\sum_{a=0}^9 (k_{t,2a} - k_{t,2a+1})| \le \sum_{g=0}^{19} k_{t,g} \le 4$.
Consequently, the exact feasible per-period state space $S = \{k \in \{0, 1, 2, 3\}^{20} : \sum_g k_g \le 4\}$ is downward-closed ($k, k' \in S \implies \min(k, k') \in S$) and has cardinality $|S| = 10{,}606$, with each state packed into a 40-bit `uint64_t`.
Because every pair $(k, k') \in S^2$ factors through $u^* = \min(k, k') \in S$ with $|k'_g - k_g| = (k_g - u^*_g) + (k'_g - u^*_g)$ and $w_{t,g} = -q_{t,g}/2 \in \mathbb{Z}_{\ge 0}$, running a full decreasing pass ($3 \to 2 \to 1 \to 0$) across all 20 coordinates followed by a full increasing pass ($0 \to 1 \to 2 \to 3$) across all 20 coordinates computes the exact minimum over all $|S|^2 \approx 1.12 \times 10^8$ transitions in $O(20 |S|)$ operations per period in exact 64-bit / 128-bit integer arithmetic.

- **Hyperparameters:** None (exact zero-approximation solver).
- **Results:** Proves global optimality on **64/64** `a010_*_b004` instances in **1.97 s** total wall time (mean 0.031 s, range 0.017–0.043 s), closing all **38** instances left open by the archived 1-hour Gurobi 12.0.1 baseline (`20250819_MIP_Schicker`). Every reconstructed binary vector is independently verified in exact integer arithmetic against the raw `.qs.xz` QUBO and verified bit-for-bit in exact rational arithmetic by `check_portfolio`.

### 3.3 Exact Twin-Symmetry Spectral-Shift OA-MILP for `a050_*_b020` (`certify_a050_8.py`, `sweep_a050_all48.py`)

For $A = 50$ ($G = 100$ twin groups) and $B = 20$, the discrete state space is too large for explicit DP enumeration.
Because Zimpl rounds individual QUBO coefficients to integers, a period twin Hessian $M_t \in \mathbb{R}^{100 \times 100}$ can have a small negative minimum eigenvalue $\lambda_{\min}(M_t) < 0$.
Setting $\delta_t = \max(0, -\lambda_{\min}(M_t) + 10^{-3})$ makes $\tilde{M}_t = M_t + \delta_t I$ strictly positive definite, while the quadratic diagonal compensation $-\frac{1}{2} \delta_t k_{t,g}^2$ is linearized exactly on $k_{t,g} \in \{0, 1, 2, 3\}$ using unary threshold binaries $b_{t,g,1} \ge b_{t,g,2} \ge b_{t,g,3} \in \{0, 1\}$ with $k_{t,g} = b_{t,g,1} + b_{t,g,2} + b_{t,g,3}$ and $k_{t,g}^2 = b_{t,g,1} + 3 b_{t,g,2} + 5 b_{t,g,3}$.
Introducing epigraph variables $\theta_t \ge \frac{1}{2} k_t^\top \tilde{M}_t k_t$ yields an exact convex mixed-integer quadratic program (MIQP) solved in two phases with HiGHS 1.14.0:

1. **Phase 1 (Kelley LP Outer Approximation):** Runs up to 80 (strict certifier) or 150 (open-bound sweep) LP rounds, adding supporting hyperplanes at both the current LP iterate and a smoothed iterate ($0.7 k_{\text{smooth}} + 0.3 k_{\text{cur}}$) whenever epigraph violation exceeds 0.05–0.10.
2. **Phase 2 (Iterative OA-MILP):** Integrality is enforced on $k$ when $\delta_t = 0$ and on the unary binaries $b$ when $\delta_t > 0$ (which implies $k \in \mathbb{Z}$). HiGHS runs with 3–4 threads per worker, `mip_abs_gap = 0.15` (in `certify_a050_8.py` for strict optimality certification with at least 0.75-unit margin above $\text{UB}^* - 1$) or progressive gap harvesting (`mip_rel_gap` in `{0.002, 0.001, 0.0005, 0.0}`, `mip_abs_gap = 0.95`, 25–35 s time limit on open $\lambda \ge 5 \times 10^{-5}$ instances, initialized with the feasible all-cash portfolio $k = 0$ in `sweep_a050_all48.py`). At every integer incumbent, exact supporting cuts are added and the raw `.qs.xz` objective is evaluated in exact integer arithmetic.

- **Results:**
  - **16/16** `l0` and `l1e-06` instances are certified optimal in 0.63–5.52 s each.
  - **8/8** open `l1e-05` instances are certified optimal in 4.93–88.12 s per instance, each with a HiGHS floating-point dual lower bound exceeding $\text{UB}^* - 1$ by at least 0.858 units (range 0.8583–1.0000; for example, `a050_t10_orig_b020_l1e-05` is certified at $-478{,}956$ with $\text{LB} = -478{,}956.0143$ in 5.96 s, compared with the archived 1-hour Gurobi $\text{LB} = -486{,}617.2$).
  - **48/48** open `a050_*_b020` instances strictly improve the optimality lower bound over the archived 1-hour Gurobi 12.0.1 baseline (the 8 closed `l1e-05` instances in 4.93–88.12 s and the 40 remaining open $\lambda \ge 5 \times 10^{-5}$ instances in 25.8–36.7 s per instance; for example, `a050_t15_s00_b020_l0.01` tightens the dual bound from $-1{,}411{,}947.89$ to $-258{,}278.39$ in 27.1 s). On the 40 remaining open instances, the short OA-MILP sweep contributes tighter dual bounds and retains the initialized all-cash primal solution ($k = 0$, objective $-1{,}000$ or $-1{,}500$) on high-$\lambda$ cases.
  - **Verification scope:** All **128/128** canonical `.sol` files pass QOBLIB's `check_portfolio` Rust checker (confirming primal feasibility and bit-identical exact rational objective) and `qoblib-check-submission` with 0 errors. Optimality certification on the 24 solved `a050` instances relies on HiGHS 1.14.0 floating-point MILP dual bounds and binary64 spectral shifts (with at least 0.858-unit integer rounding margin).

## 4. QOBLIB `07-independentset`: Pruned Bitset Suffix-Merging DP and Certified Master LP

### 4.1 Exact Bitset Suffix-Merging DP (`bitset_dp_mis.cpp`)

For graphs with $n \le 256$, `bitset_dp_mis.cpp` orders vertices by reverse degeneracy (`order = deg`) and tracks exact DP states by the canonical 256-bit mask $U_i$ of unblocked suffix vertices remaining at stage $i$, merging any distinct prefix assignments that leave the same unblocked suffix $U_i$.
Each candidate state is pruned whenever its prefix cardinality plus a fast 64-bit wordwise greedy clique-cover upper bound $\text{CC}(U_i) \ge \alpha(G[U_i])$ does not strictly exceed the incumbent (warm-started by 400 randomized greedy restarts with fixed seed 42; state cap `max_states = 2,000,000`).

- **Results:** Proves exact global optimality on **30/50** QOBLIB `07-independentset` instances via pruned bitset suffix-merging DP without triggering the `max_states` truncation cap (all 30 were previously closed by the archived Gurobi BLP baseline `20250715_MIP_Schicker`). On dense small-$\alpha$ graphs such as `brock200-1..4`, bitset DP finishes in 0.009–0.025 s (compared with 5.55–7.57 s in the archived Gurobi submission run on separate hardware, or 235x–706x nominal wall-clock ratios). On sparse large-$\alpha$ instances such as `es60fst02` ($\alpha = 88$, 6.80 s vs. 0.04 s) and `sloane_1zc_128` ($\alpha = 18$, 0.74 s vs. 0.22 s), bitset DP is slower than the archived baseline. All 30 `.sol` files pass `check_stableset` and `qoblib-check-submission` with 0 errors.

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

### 6.1 Experimental Protocol and Results (`launch_qubolib_dp_sweep.py`, `run_qubolib_dp_worker.jl`, `qubo_dp_unified.cpp`)

We evaluate 3,975 frozen `QUBOLib.jl` v0.2.6 (`v0.2.4-data+8`) instances (all 29 `MINLPLib`, all 23 `QPLIB`, all 433 `QOBLIB`, 2,610 sparse or structured `MQLib`, and 880 `arXiv` XORSAT instances) across three modes: Raw, Strong, and Weak (`schedule_budgeted!` in `QUBOPreprocessing.jl` v0.2.0, 5.0 s soft preparation target, `integerize_scale=false`, exported via `materialize(ws; rounding=:nearest)`).
Before component dispatch, the Julia wrapper selects one arithmetic mode for the entire model: it computes the exact least common multiple $S$ of the rational coefficient denominators and uses 64-bit scaled integers whenever $S \le 10^{11}$ and every scaled coefficient satisfies $|Sc| \le 10^{11}$ (in the archived sweep, every integer-mode DP run has $S = 1$), and IEEE 754 binary64 otherwise.
Each raw or reduced residual enters the same 4-stage C++20 DP engine (`qubo_dp_unified`, 6.0 s internal wall-clock limit starting after input parsing):
(1) exact zero-field hub gauge fixing ($|V_c| \ge 10$, exact zero Ising field verified across every vertex $i \in V_c$ as $2L_i + \sum_{j \ne i} \tilde{Q}_{ij} = 0$ via exact integer arithmetic or error-free compensated summation on binary64 inputs, and $d_{\max} \ge \max(8, 2\bar{d})$), followed by isolated-vertex fixing and component sorting;
(2) width screening across thin-level, min-fill, reverse min-fill, and reverse Cuthill-McKee ($|V_c| \le 4{,}000$) orderings up to cohort max $n = 38{,}418$;
(3) min-fill variable elimination (VE, width cap $w \le 22$ and $3.2 \times 10^7$ cumulative table-entry cap in the chosen arithmetic mode) and spin-symmetric dense frontier DP (FDP, scaled-integer models only, effective width $\le 21$, 256 MiB cap);
and (4) scaled-integer backward min-sum mini-bucket elimination with min-marginal cost shifting (`MBE-MM`, width bound $W_b = 10$, raised to $W_b = 12$ for frontier width $\ge 24$, frontier width cap 48, $|V_c| \le 2{,}500$) pruned sparse FDP with a 500,000-state per-layer cap.
All 11,925 runs execute across 6 parallel single-threaded Julia shards (`JULIA_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `--heap-size-hint=800M`, single-instance lock, explicit GC + `malloc_trim`, and live `/proc/meminfo` throttling below 7 GiB available RAM).
Every returned primal vector is reconstructed into the original variable space and evaluated in exact `Rational{BigInt}` arithmetic on the stored native QUBO inside the worker.
Consistency audits record `0` discrepancies above the applicable tolerances ($10^{-5}\max(1,|v|)$ for lifted-versus-reported values and non-strict cross-mode comparisons, $10^{-6}\max(1,|v|)$ for strict exact-integer cross-mode comparisons, and $10^{-4}\max(1,|v|)$ for stored `QUBOLib.jl` `proven_optimal = 1` records).

- **Closures (3,095 non-planted instances):** Raw closes **903** (`839` VE, `20` dense FDP, `44` pruned sparse FDP). Strong closes **1,079** (`569` at 0 variables + `510` via DP; net +176 over Raw, comprising 186 gains, 61 via DP, minus 10 Raw-only losses). Weak closes **1,115** (`615` at 0 variables + `500` via DP; net +212 over Raw, comprising 222 gains, 66 via DP, minus 10 Raw-only losses, and net +36 over Strong). Across the full 3,975-instance cohort, Weak closes 38 instances that Strong leaves unsolved (33 at 0 variables and 5 via DP), whereas Strong closes 2 instances (`BiqMac/g000924.txt` and `Rudy/g002734.txt`) where Weak hits its 5.0 s soft preparation target (5.17 s and 5.00 s vs. 4.20 s and 1.58 s under Strong).
- **Width Reduction, Speedups, and End-to-End Overhead:** Among the 1,868 non-planted instances where Weak reduces variable count, the recorded solver elimination-width field `mf_w` (which includes censored `>=53` aborts and `dg > 50` degeneracy fallbacks) strictly decreases on 1,206 (64.6%), remains unchanged on 503, and increases on 159. Across the full 3,975-instance cohort (including `arXiv` controls and Weak empty-residual closures floored to 1 state), four nested cumulative subsets of jointly solved instances achieve shifted geometric mean (0.01 s shift) DP speedups of 2.36x overall ($N = 1{,}767$, 11.5x peak-state ratio), 3.92x for Raw DP $\ge 0.01$ s ($N = 314$, 53.7x), 8.27x for Raw DP $\ge 0.50$ s ($N = 23$, 59.0x), and 21.41x for Raw DP $\ge 1.00$ s ($N = 11$, 6 of which close at zero residual variables, 810.7x peak-state ratio). Including preprocessing overhead, Weak combined prep+DP shifted geometric mean runtime is slower than Raw DP on the first three subsets (`0.039` vs. `0.005 s` for $N = 1{,}767$; `0.494` vs. `0.060 s` for $N = 314$; `1.222` vs. `1.168 s` for $N = 23$) and faster only on the $N = 11$ subset (`0.700` vs. `2.085 s`, **2.98x**).
- **Certification Scope and Catalog Impact:** Combined with the 6 additional OpenMP QPLIB runs, the campaign returns optimal statuses on **1,619** `QUBOLib.jl` (`v0.2.4-data+8`) entries lacking a stored optimality flag (`Solutions.optimal = 1` / `SolutionRecords.proven_optimal = 1` in `index.db`): `1,613` from the sweep plus `6` OpenMP QPLIB runs (`1,478` exact-integer proofs total: `604` non-planted + `874` planted; plus `141` continuous-weight non-planted statuses: `135` binary64 VE and `6` rounded empty-residual). Within the `1,613` sweep entries, `280` overlap the replay-certified census of `qubo-preprocessing-benchmarks` (`276` non-planted and `4` planted `arXiv` controls) and `870` are remaining planted `arXiv` controls. That leaves **463** additional non-planted sweep entries (`398` retained from Raw and `65` from Weak; `469` including the `6` OpenMP QPLIB runs): `341` exact scaled-integer statuses (`340` integer-objective DP solves and `1` zero-variable Weak reduction `g002967.txt`) and `122` binary64 VE statuses (including `3` rounded exports). The witness archive also records **219** strict incumbent improvements over stored `QUBOLib.jl` values under the $10^{-5}\max(1,|v|)$ threshold (`90` `SteinLib`, `74` `ImageSegmentation`, `40` `Rudy`, `10` `BiqMac`, `3` `QPLIB`, `1` `G-set`, and `1` `Literature`; `104` exact-integer proofs and `115` continuous-weight verified incumbents). Every returned primal assignment is evaluated in exact `Rational{BigInt}` arithmetic on the stored native QUBO. In the 280-instance census overlap, all `261` exact-residual integer-classified witnesses (`148` DP solves and `113` empty-residual reductions) and all `6` rounded empty-residual witnesses match the replay-certified optimum identically; among the remaining `13` overlapping Raw binary64 VE witnesses, `5` match identically and `8` return strictly suboptimal assignments (relative gaps of $5.6 \times 10^{-19}$ to $5.2 \times 10^{-16}$). Binary64 VE statuses are therefore treated as numerical solutions without a certified error bound rather than exact proofs. Unlike replay-certified empty-residual proofs, optimality statuses on preprocessed residuals do not execute independent reduction-chain replay and trust both residual export (`materialize(ws; rounding=:nearest)`) and the DP solver.

### 6.2 Thin-Level Guard and Zero-Field Hub Gauge Before Preprocessing (`test_thin_level_and_hub_guard.jl`)

Diagnostic inspection of the 10 non-planted Raw-only losses in the 6-shard sweep showed that 7 of 10 occur on `QPLIB` `sporttournament26–38` thin-level graphs, where vanilla Weak eliminates degree-2 boundary vertices, adding fill edges between their neighbors that raise graph degeneracy from 2 to 4 and double active frontier width while leaving min-fill width unchanged.
We evaluate two constructive guards in single-process runs (5.0 s preparation target, 6.0 s DP cap) across all 23 `QPLIB` instances, all 29 `MINLPLib` instances, and the 3 remaining `MQLib` Raw-only losses (55 instances total, 0 verification errors).
Under single-process execution without 6-shard contention, `QPLIB_3838` (`sporttournament40`, 4.90 s) also finishes within 6.0 s under Raw, raising Raw `QPLIB` closures from 9/23 to 10/23 and vanilla Weak losses from 7 to 8.
In the table below, Mean $n_{\text{res}}$ is the arithmetic mean residual variable count entering DP:

| Cohort | Configuration | Optimal | Gained | Raw Losses | Mean $n_{\text{res}}$ |
|---|---|---:|---:|---:|---:|
| `QPLIB` (23) | Raw + DP | 10/23 | 0 | 0 | 533.6 |
| `QPLIB` (23) | Weak (vanilla) + DP | 3/23 | 1 | 8 | 490.0 |
| `QPLIB` (23) | Weak + thin-level guard + DP | 11/23 | 1 | 0 | 513.4 |
| `QPLIB` (23) | Hub gauge + Weak + thin-level guard + DP | 11/23 | 1 | 0 | 513.4 |
| `MINLPLib` (29) | Raw + DP | 9/29 | 0 | 0 | 916.3 |
| `MINLPLib` (29) | Weak (vanilla) + DP | 11/29 | 2 | 0 | 589.6 |
| `MINLPLib` (29) | Weak + thin-level guard + DP | 11/29 | 2 | 0 | 593.3 |
| `MINLPLib` (29) | Hub gauge + Weak + thin-level guard + DP | 13/29 | 4 | 0 | 556.1 |
| `MQLib` Raw-only (3) | Raw + DP | 3/3 | 0 | 0 | 11,159.3 |
| `MQLib` Raw-only (3) | Weak (vanilla) + DP | 0/3 | 0 | 3 | 4,622.7 |
| `MQLib` Raw-only (3) | Weak + thin-level guard + DP | 0/3 | 0 | 3 | 4,581.3 |
| `MQLib` Raw-only (3) | Hub gauge + Weak + thin-level guard + DP | 0/3 | 0 | 3 | 4,626.0 |

The $O(n + |E|)$ thin-level guard restricts detected thin-level graphs to zero-fill variable-fixing passes (weak unary dominance and roof duality with `contract_scc=false`), eliminating all 8 of 8 vanilla Weak losses on `QPLIB`.
Applying exact zero-field hub gauge fixing ahead of `QUBOPreprocessing.jl` collapses both 2,032-variable `chimera_mis` instances to 0 residual variables in under 0.3 s and unlocks `chimera_k64ising-01.pip` ($n = 1{,}192$) and `chimera_k64ising-02.pip` ($n = 1{,}225$) from intractable residuals (widths 44 and 42 under vanilla Weak) to 15-variable width-8 residuals solved by exact VE.
On the 3 remaining `MQLib` Raw-only losses (`imgseg_26031`, `imgseg_33066`, and `g002963`), neither guard triggers: local fill-in still increases min-fill width from 22 to 23 or 24 on the two `ImageSegmentation` models (whose Weak frontier widths of 2,965 and 550 also exceed the Stage 4 cap of 48), and `g002963` reaches the pruned-search limit despite keeping `mf_w = 23` and narrowing frontier width from 34 to 31.

## 7. Witness Verification and Reproducibility

All witness sets in `witnesses/` are checked by `src/python/verify_witnesses.py` (which re-evaluates raw QOBLIB models when `--qoblib-dir` is supplied, re-evaluates all 11 QPLIB and 1,619 QUBOLib primal objectives in exact `Fraction` arithmetic against `archive.h5` when `--h5-path` is supplied, and verifies manifest flags, file integrity, witness lengths, and archive counts) and the official QOBLIB Rust checkers (`qoblib-submission/validation_log.txt`):

- `witnesses/qoblib/06-portfolio/`: 128 verified `.sol` files and manifest (`128/128` passed `check_portfolio` and `qoblib-check-submission`).
- `witnesses/qoblib/07-independentset/`: 30 verified `.sol` files and manifest (`30/30` passed `check_stableset` and `qoblib-check-submission`).
- `witnesses/qplib_open11/`: 11 double-pass verified `.sol` files and manifest.
- `witnesses/qubolib/`: `qubolib_1619_new_proofs.jsonl.gz` (all 1,619 full binary witnesses) and `qubolib_219_incumbent_improvements.csv`.
- `results/mis_open11_certified_lp.json`: Frozen table of the 11 open and 6 hard closed `07-independentset` Certified Master LP bounds.

## 8. Conclusions and Limitations

Across QOBLIB, QPLIB, and `QUBOLib.jl`, exploiting explicit problem structure (twin-count symmetry, exact unary quadratic shifts, spin-reversal gauge invariance, and thin-level decompositions) enables exact DP and convexified OA-MILP solvers to close benchmarks that remain open under 1-hour general-purpose MIP baselines, while `QUBOPreprocessing.jl` substantially expands the reach of general treewidth-based DP.
Four concrete limitations bound these results and motivate future work:

1. **Width-aware reduction rules:** Three `MQLib` losses remain unresolved under our current guards: two `ImageSegmentation` graphs where elimination fill-in increases minimum fill-in width past the solver cap (`22` to `23` and `24`), and one `OR-Library` model (`g002963`) that hits the pruned-search state cap despite unchanged elimination width (`23`) and narrower frontier (`34` to `31`). Avoiding the fill-in losses requires width-aware acceptance rules that reject reductions pushing heuristic width across solver limits.
2. **Independent exact replay for nonzero reduction chains:** While every returned primal witness and all 219 strict incumbent improvements are verified in exact `Rational{BigInt}` arithmetic on the stored native QUBO, certifying optimality of nonzero preprocessed residuals at the same assurance level as empty-residual proofs requires replaying the full nonzero reduction chain and integrating exact-rational verification on continuous-weight instances.
3. **Primal search on high-$\lambda$ `a050` portfolio instances:** On the 40 remaining open `a050_*_b020` instances, short OA-MILP runs substantially tighten dual bounds over 1-hour Gurobi, yet leave high-$\lambda$ primal incumbents at the all-cash fallback; coupling a dedicated twin-count primal heuristic with longer OA-MILP or branch-and-cut runs is a natural next step.
4. **Targeted treewidth-DP pricing inside maximum independent set (MIS) branch-and-bound:** On large open `07-independentset` graphs ($n = 500$ to $4{,}000$), maximal cliques and odd cycles dominate at the root LP, whereas bounded-treewidth pricing improves bounds on smaller dense cores (`C125-9`), pointing to selective deployment at deeper branch-and-bound nodes where fractional support shrinks below roughly 150 vertices.

## 9. References and Forthcoming Manuscripts

1. T. Koch et al., *Quantum Optimization Benchmarking Library (QOBLIB)*, Zuse Institute Berlin, 2025. Repository: `https://github.com/ZIB-AOPT/QOBLIB`.
2. `QUBOLib.jl` v0.2.6 (`v0.2.4-data+8`) and `QUBOPreprocessing.jl` v0.2.0, JuliaQUBO ecosystem (`https://github.com/JuliaQUBO`).
3. **Forthcoming (QUBO Preprocessing):** D. E. Bernal Neira and S. Gusev, *"Certified Polynomial-Time Preprocessing and Coercive-Field Reductions for Binary Quadratic Optimization"*, manuscript in preparation (`[PLACEHOLDER: arXiv / DOI link upon submission]`). Integrates the preprocessing-plus-DP synergy study and thin-level / zero-field hub-gauge ablation summarized in Section 6.
4. **Forthcoming (Agent Swarms for MINLP Solvers):** S. Gusev and D. E. Bernal Neira, *"Automated research on the mathematics and algorithms of MINLP solvers with agent swarms"*, manuscript in preparation, December 2026 (`[PLACEHOLDER: arXiv / DOI link upon submission]`). Develops the agent-swarm MINLP solver research workflow and accompanying supplement containing the thin-level Boolean optimization and exact frontier DP framework (`SCIP` and `Discopt`) extended in this report.
