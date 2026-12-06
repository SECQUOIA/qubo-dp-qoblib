# Exact and Pruned Dynamic Programming for QUBO: QOBLIB Certificates, Open QPLIB Closures, and Synergy with `QUBOPreprocessing.jl`

**Author:** David E. Bernal Neira (SECQUOIA, Purdue University)
**Date:** 2026-12-06
**Repository:** `SECQUOIA/qubo-dp-qoblib`

## 1. Overview

This report documents the algorithms, formulations, hyperparameters, computing environment, and independent verification audits behind our exact dynamic programming (DP), outer-approximation mixed-integer linear programming (OA-MILP), and preprocessing-plus-DP campaign across QOBLIB, QPLIB, and `QUBOLib.jl`.

Across these benchmarks, the campaign establishes the following verified outcomes:

1. **QOBLIB `06-portfolio` (128 instances):** Proves global optimality on all 64/64 `a010_*_b004` QUBOs in 1.97 s total (closing 38 instances that timed out at 1 hour in the Gurobi 12.0.1 MIP baseline) and proves global optimality on 24/64 `a050_*_b020` QUBOs (closing all 8 open $\lambda = 10^{-5}$ instances with at least 0.75-unit certification margin above the next integer objective), while strictly tightening the optimality lower bound over the 1-hour Gurobi baseline on all 48/48 open `a050_*_b020` instances. Combined, this closes 46 instances left open by the 1-hour Gurobi baseline (reducing open instances from 86 to 40) and proves 66 instances currently marked `best known` in `06-portfolio/solutions/`.
2. **QOBLIB `07-independentset` (50 instances):** Proves exact optimality on 30/50 instances at zero branch-and-bound nodes via pruned bitset suffix-merging DP and computes certified treewidth-DP column-generation master LP upper bounds on 11 open instances.
3. **Open QPLIB `sporttournament30..50` (11 instances):** Proves exact optimality on all 11/11 open QPLIB instances in 332.0 s combined wall time and under 750 MiB RAM via OpenMP checkpointed-traceback spin-symmetric frontier DP with independent forward and reversed double-pass certification. Strictly improves the stored `QUBOLib.jl` best-known objective on `QPLIB_3650` (920 to 922), `QPLIB_3693` (1,148 to 1,154), and `QPLIB_3850` (1,190 to 1,198).
4. **QUBOLib + QOBLIB Preprocessing Synergy (3,975 instances, 11,925 runs):** Evaluates Raw, Strong, and Weak `QUBOPreprocessing.jl` v0.2.0 (`schedule_budgeted!`, 5.0 s soft target) paired with a unified exact and pruned DP engine (6.0 s cap). Across 3,095 non-arXiv instances, Weak + DP closes 1,115 instances (+222 unlocked over Raw, including 66 via nontrivial width reduction into DP, and +36 net over Strong), compresses peak DP tables by up to 810.65x (21.41x DP speedup and 2.98x end-to-end speedup for Raw DP runtime at least 1.0 s), and yields 1,619 stored-QUBO optimality proofs for previously unproven `QUBOLib.jl` records (1,339 beyond empty-residual closures) plus 219 strict incumbent improvements.
5. **Constructive Preprocessing Guards (55-instance ablation):** An $O(n+m)$ thin-level graph guard eliminates all 8/8 vanilla Weak regressions on `qplib` (raising closures from 3/23 to 11/23 with 0 regressions), and pre-preprocessing exact zero-field hub gauge fixing raises `minlplib` closures from 11/29 to 13/29.

## 2. Computing Environment and Software Versions

All timings and verification runs were executed on a single workstation with fixed software versions:

- **CPU:** Intel(R) Xeon(R) w5-2565X (18 physical cores, 36 logical threads, x86_64 AVX-512).
- **Memory:** 39 GiB RAM.
- **Operating System:** Ubuntu Linux x86_64.
- **C++ Toolchain:** `g++ 13.3.0`, compiled with `-O3 -std=c++20 -march=native` (plus `-fopenmp` for `solve_thin_level_openmp.cpp`).
- **Python Environment:** Python 3.13.5, `numpy`, `scipy`, `highspy` (HiGHS 1.14.0), `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`.
- **Julia Environment:** Julia 1.10.11 (`+1.10`), `QUBOPreprocessing.jl` v0.2.0 (tree hash `5fffe1ae`), `QUBOLib.jl` v0.2.6 (`v0.2.4-data+8` / `v0.2.6-data+9` archive), `QUBOTools.jl` v0.16.4, `HDF5.jl`, `JSON.jl`.
- **QOBLIB Validators:** Official Rust checkers `06-portfolio/check` (`check_portfolio`) and `07-independentset/check` (`check_stableset`) and CI tool `qoblib-check-submission` from upstream `ZIB-AOPT/QOBLIB` commit `55384509a6`.

## 3. QOBLIB `06-portfolio`: Twin-Count Layered DP and Spectral-Shift OA-MILP

### 3.1 Structural Decomposition Verified Directly on Raw `.qs.xz` QUBOs

Each QOBLIB `06-portfolio` UQO instance (`a010_*_b004` with $n \in \{710, 1{,}065\}$ variables and `a050_*_b020` with $n \in \{3{,}110, 4{,}665\}$ variables) partitions into $T \in \{10, 15\}$ time-period blocks connected by quadratic penalty edges of magnitude $P = 10^7$.
Within each period $t \in \{0, \dots, T-1\}$, each asset $a \in \{0, \dots, A-1\}$ and direction $\tau \in \{+1, -1\}$ has three identical unit copies $m \in \{0, 1, 2\}$, while binary slack registers encode the cash balance $y_t \in [0, 15]$ (with $C = 10$) and budget slack $s_{2,t} \in [0, 127]$ (with $B \in \{4, 20\}$).
Every solver verifies directly from the raw `.qs.xz` coefficients that subtracting the exact quadratic penalty
$$F_{\text{pen}}(x) = P \sum_{t=0}^{T-1} \left[\left(\sum_{a,m,\tau} \tau x_{a,m,\tau,t} + y_t - C\right)^2 + \left(\sum_{a,m,\tau} x_{a,m,\tau,t} + s_{2,t} - B\right)^2\right]$$
leaves a non-penalty objective $F_{\text{nonpen}}(x)$ that is invariant under permuting the three copy slots $m \in \{0, 1, 2\}$ within every $(a, \tau, t)$ group, independent of $s_{2,t}$, linear in $y_t$, and coupled across consecutive periods $(t, t+1)$ only by non-positive same-slot rebalancing terms $q_{t,g} \le 0$.

On the feasible subspace ($F_{\text{pen}}(x) = 0$), filling the canonical prefix of copies $m < k_{t,g}$ for each occupancy count $k_{t,g} \in \{0, 1, 2, 3\}$ minimizes inter-period rebalancing cost for fixed counts $k_t \in \{0, 1, 2, 3\}^{2A}$, yielding the exact equivalent integer count model:
$$\min_{k} \;\; c_0 + \sum_{t=0}^{T-1} \left( c_t^\top k_t + \tfrac{1}{2} k_t^\top M_t k_t \right) + \sum_{t=0}^{T-2} \sum_{g=0}^{2A-1} \left(-\tfrac{1}{2} q_{t,g}\right) |k_{t+1,g} - k_{t,g}|$$
subject to $\sum_g k_{t,g} \le B$ and $C - y_{\max} \le \sum_a (k_{t,2a} - k_{t,2a+1}) \le C$ for every period $t$.

To prove global optimality over the unconstrained hypercube $\{0, 1\}^n$ (excluding any constraint-violating binary vector), we compute an exact spectral lower bound on $F_{\text{nonpen}}(x)$ by bounding each period's non-penalty Hessian using its minimum eigenvalue $\lambda_{\min}(H_t)$ plus the sum of negative linear and cross-period terms.
On all 128 instances (`a010` and `a050`), this global infeasibility-exclusion bound satisfies $\text{LB}_{\text{infeas}} = \text{LB}_{\text{nonpen}} + P > \text{UB}^* + 5 \times 10^6$, proving that no infeasible bitstring in $\{0, 1\}^n$ can match or beat the feasible optimum.

### 3.2 Exact Twin-Count Layered DP for `a010_*_b004` (`solve_portfolio_dp.cpp`)

For $A = 10$ ($G = 20$ twin groups), $\text{ub} = 3$, and $B = 4$, the exact feasible per-period count space has cardinality $|S| = 10{,}606$ states, each packed into a 40-bit `uint64_t`.
The DP transition between periods $t$ and $t+1$ has additive separable $L_1$ edge costs $w_{t,g} |k_{t+1,g} - k_{t,g}|$ with $w_{t,g} = -q_{t,g}/2 \ge 0$.
Evaluating the transition via a two-pass coordinate-wise $L_1$ distance transform (decreasing pass $3 \to 2 \to 1 \to 0$ followed by increasing pass $0 \to 1 \to 2 \to 3$ along each coordinate $g$) computes the exact minimum over all $|S|^2 \approx 1.12 \times 10^8$ transitions in $O(20 |S|)$ operations per period in exact 64-bit / 128-bit integer arithmetic.

- **Hyperparameters:** None (exact zero-approximation solver).
- **Results:** Proves global optimality on **64/64** `a010_*_b004` instances in **1.97 s** total wall time (mean 0.031 s per instance), closing all **38** instances left open by the 1-hour Gurobi 12.0.1 MIP baseline (`20250819_MIP_Schicker`). Every reconstructed binary vector is independently verified in exact integer arithmetic against the raw `.qs.xz` QUBO and verified bit-for-bit in exact rational arithmetic by `check_portfolio`.

### 3.3 Exact Twin-Symmetry Spectral-Shift OA-MILP for `a050_*_b020` (`certify_a050_8.py`, `sweep_a050_all48.py`)

For $A = 50$ ($G = 100$ twin groups) and $B = 20$, the discrete state space is too large for explicit DP enumeration.
Because Zimpl rounds individual QUBO coefficients to integers, a period twin Hessian $M_t \in \mathbb{R}^{100 \times 100}$ can have a slight negative minimum eigenvalue $\lambda_{\min}(M_t) < 0$.
Setting $\delta_t = \max(0, -\lambda_{\min}(M_t) + 10^{-3})$ makes $\tilde{M}_t = M_t + \delta_t I$ strictly positive definite, while the quadratic diagonal compensation $-\frac{1}{2} \delta_t k_{t,g}^2$ is linearized identically on $k_{t,g} \in \{0, 1, 2, 3\}$ using unary threshold binaries $b_{t,g,1} \ge b_{t,g,2} \ge b_{t,g,3} \in \{0, 1\}$ with $k_{t,g} = b_{t,g,1} + b_{t,g,2} + b_{t,g,3}$ and $k_{t,g}^2 = b_{t,g,1} + 3 b_{t,g,2} + 5 b_{t,g,3}$.
Introducing epigraph variables $\theta_t \ge \frac{1}{2} k_t^\top \tilde{M}_t k_t$ yields an exact convex MIQP solved in two phases with HiGHS 1.14.0:

1. **Phase 1 (Kelley LP Outer Approximation):** Up to 80 (strict certifier) or 150 (open-bound sweep) LP rounds adding supporting hyperplanes at both the current LP iterate and a smoothed iterate ($0.7 k_{\text{smooth}} + 0.3 k_{\text{cur}}$) whenever violation exceeds $0.05$--$0.10$.
2. **Phase 2 (Iterative OA-MILP):** Integrality is enforced on $k$ (or unary $b$) variables; HiGHS runs with 3--4 threads per worker, `mip_abs_gap = 0.20` (for strict optimality certification with $\ge 0.75$-unit margin above $\text{UB}^* - 1$) or progressive harvesting (`mip_rel_gap` in `{0.002, 0.001, 0.0005, 0.0}`, `mip_abs_gap = 0.95`, 25--35 s cap on open $\lambda \ge 5 \times 10^{-5}$ instances). At every integer incumbent, exact supporting cuts are added and the raw `.qs.xz` objective is evaluated in exact integer arithmetic (initialized with the feasible all-cash portfolio $k = 0$).

- **Results:**
  - **16/16** `l0` and `l1e-6` instances proved strictly optimal in 0.63--5.52 s each.
  - **8/8** open `l1e-5` instances proved strictly optimal (each with certified lower bound exceeding $\text{UB}^* - 1$ by at least $+0.75$ units, e.g., `a050_t10_orig_b020_l1e-5` proved at $-478{,}956$ with $\text{LB} = -478{,}956.0143$ in 5.96 s, compared with 1-hour Gurobi $\text{LB} = -486{,}617.2$).
  - **48/48** open `a050_*_b020` instances strictly improve the optimality lower bound over the 1-hour Gurobi 12.0.1 baseline in 25--37 s per instance (for example, `a050_t15_s00_b020_l1e-2` tightens the dual bound from $-1{,}411{,}947.89$ to $-258{,}278.39$ in 27.1 s).
  - All **128/128** canonical `.sol` files pass QOBLIB's `check_portfolio` Rust checker and `qoblib-check-submission` with 0 errors.

## 4. QOBLIB `07-independentset`: Pruned Bitset Suffix-Merging DP and Treewidth-DP Column Generation

### 4.1 Exact Bitset Suffix-Merging DP (`bitset_dp_mis.cpp`)

For graphs with $n \le 256$, `bitset_dp_mis.cpp` orders vertices by reverse degeneracy (`order = deg`) and tracks exact dynamic programming states by the canonical 256-bit mask $U_i$ of unblocked suffix vertices remaining at stage $i$, merging any distinct prefix assignments that leave the same unblocked suffix $U_i$.
Each candidate state is pruned whenever its prefix cardinality plus a fast 64-bit wordwise greedy clique-cover upper bound $\text{CC}(U_i) \ge \alpha(G[U_i])$ does not strictly exceed the incumbent (warm-started by 400 randomized greedy restarts with fixed seed 42; state cap `max_states = 2,000,000`).

- **Results:** Proves exact global optimality on **30/50** QOBLIB `07-independentset` instances at zero branch-and-bound nodes (for example, closing `brock200-1..4` in 0.01--0.04 s, 240x--670x faster than the Gurobi BLP baseline). All 30 `.sol` files pass `check_stableset` and `qoblib-check-submission` with 0 errors.

### 4.2 Certified Master LP via Treewidth-DP Column Generation (`cg_tw_dp_mis_v2.py`, `twdp_oracle.cpp`)

On 11 larger open `07-independentset` graphs, we combine a clique-cover / independent-set master LP with an exact treewidth-DP pricing oracle (`libtwdp.so`) over low-treewidth induced subgraphs to compute certified upper bounds on $\alpha(G)$ that tighten the 2-hour Gurobi dual bound on instances including `keller6`, `frb100-40`, `C4000-5`, and `sorrell7`. Full outputs are archived in the repository scripts and companion logs.

## 5. Open QPLIB `sporttournament30..50`: Checkpointed-Traceback OpenMP Frontier DP

All 11 open QPLIB instances (`QPLIB_3738` through `QPLIB_3850`, corresponding to `sporttournament30` through `sporttournament50`, $n \in [435, 1{,}225]$) have bipartite thin-level interaction graphs with vanishing spin-domain linear fields ($h_i = 0$ for every vertex).
`solve_thin_level_openmp.cpp` exploits exact integer spin energy $4f(x) = K + \sum_{u < v} q_{uv} s_u s_v$, fixing one spin on each frontier by global spin-flip symmetry to halve frontier width $w \mapsto w - 1$, parallelizing level transitions with OpenMP across 18 threads, and recovering the exact primal vector in under 750 MiB RAM using two-level checkpointed traceback (storing checkpoints every $B$ levels and recomputing local windows on demand).
Each instance is independently solved twice using forward and reversed thin-level traversals (`run_qplib_thin_level_openmp.jl`), and the reconstructed bitstring is verified in exact `Rational{BigInt}` arithmetic on the untouched native QPLIB model.

| Instance | Alias | $n$ | $m$ | Prev. Best | Exact Opt. | $\Delta$ | Wall (s) |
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

Total wall time across all 11 double-pass certified proofs is **332.0 s**, with **0** forward-vs-reversed discrepancies and **0** `Rational{BigInt}` verification errors.

## 6. Preprocessing Synergy with `QUBOPreprocessing.jl` (3,975 Instances) and Constructive Guards

### 6.1 Experimental Protocol (`launch_qubolib_dp_sweep.py`, `run_qubolib_dp_worker.jl`, `qubo_dp_unified.cpp`)

We evaluated 3,975 frozen `QUBOLib.jl` instances (all 29 `minlplib`, all 23 `qplib`, all 433 `qoblib`, 2,610 sparse/structured `mqlib`, and 880 `arXiv` XORSAT instances) across three modes: Raw, Strong, and Weak (`schedule_budgeted!`, 5.0 s soft preparation target), each followed by `qubo_dp_unified` (6.0 s DP cap, min-fill VE cap $w \le 22$, exact spin-symmetric dense frontier DP, and exact-scaled `WMB-MM` pruned sparse frontier DP with $W_b = 10$, frontier width cap 48, and 500,000-state cap).
All 11,925 runs completed under memory-guarded 6-shard execution with `0` witness verification discrepancies in exact `Rational{BigInt}` arithmetic, `0` cross-mode mismatches, and `0` conflicts against `QUBOLib.jl` `proven_optimal = 1` records.

- **Closures (3,095 non-arXiv instances):** Raw closes **903** (`839` VE, `20` dense FDP, `44` pruned DP); Strong closes **1,079** (`569` at 0 variables + `510` via DP; +186 unlocked over Raw, 61 via DP); Weak closes **1,115** (`615` at 0 variables + `500` via DP; +222 unlocked over Raw, 66 via DP, and +36 net over Strong).
- **Width Reduction and Speedups:** Among the 1,868 non-arXiv instances where Weak reduces variable count, min-fill width strictly decreases on 1,198 (64.1%). On mutually solved instances, Weak reduces shifted geometric mean DP runtime by 2.35x overall ($N = 1{,}767$, 11.45x state compression), 3.91x for Raw DP $\ge 0.01$ s ($N = 314$, 53.73x state compression), 9.16x for Raw DP $\ge 0.50$ s ($N = 22$, 70.95x state compression), and 21.41x for Raw DP $\ge 1.00$ s ($N = 11$, 2.98x end-to-end speedup including preprocessing, 810.65x state compression).
- **New `QUBOLib.jl` Proofs and Incumbent Improvements:** Including the 6 additional OpenMP QPLIB proofs, the campaign yields **1,619** stored-QUBO optimality proofs for previously unproven `QUBOLib.jl` records (`745` non-arXiv comprising `605` exact-integer proofs on exact residuals and `140` binary64 VE proofs on continuous-weight instances, plus `874` exact-integer `arXiv` proofs; `1,339` beyond empty-residual closures) and **219** strict improvements over stored catalogue values (`90` `SteinLib`, `74` `ImageSegmentation`, `40` `Rudy`, `10` `BiqMac`, `3` `qplib`, `1` `G-set`, `1` `Literature`).

### 6.2 Thin-Level Guard and Pre-Preprocessing Zero-Field Hub Gauge (`test_thin_level_and_hub_guard.jl`)

Diagnostic inspection of the 10 non-arXiv Raw-only regressions revealed that 7/10 occur on `qplib` `sporttournament26..38` thin-level graphs, where vanilla Weak eliminates degree-2 boundary vertices, raising minimum degree from 2 to 4 and doubling frontier width.
Testing two constructive guards across all 23 `qplib`, 29 `minlplib`, and 3 other Raw-only instances (55 instances total, 0 verification errors):

| Cohort | Configuration | Optimal | Unlocked | Raw Regressions | Mean $n_{\text{res}}$ |
|---|---|---:|---:|---:|---:|
| `qplib` (23) | Raw + DP | 10/23 | 0 | 0 | 533.6 |
| `qplib` (23) | Weak (vanilla) + DP | 3/23 | 1 | 8 | 490.0 |
| `qplib` (23) | Weak + thin-level guard + DP | 11/23 | 1 | 0 | 513.4 |
| `qplib` (23) | Hub gauge + Weak + thin-level guard + DP | 11/23 | 1 | 0 | 513.4 |
| `minlplib` (29) | Raw + DP | 9/29 | 0 | 0 | 916.3 |
| `minlplib` (29) | Weak (vanilla) + DP | 11/29 | 2 | 0 | 589.6 |
| `minlplib` (29) | Weak + thin-level guard + DP | 11/29 | 2 | 0 | 593.3 |
| `minlplib` (29) | Hub gauge + Weak + thin-level guard + DP | 13/29 | 4 | 0 | 556.1 |

The $O(n+m)$ thin-level guard restricts detected thin-level graphs to zero-fill variable-fixing passes (weak unary dominance and roof duality without strongly connected component contraction), eliminating all 8/8 vanilla Weak regressions on `qplib`.
Applying exact zero-field hub gauge fixing ahead of `QUBOPreprocessing.jl` collapses both 2,032-variable `chimera_mis` instances all the way to 0 residual variables in under 0.3 s and unlocks `chimera_k64ising-01.pip` ($n = 1{,}192$) and `chimera_k64ising-02.pip` ($n = 1{,}225$) from intractable residuals (widths 44 and 42 under vanilla Weak) to 15-variable width-8 residuals solved in exact VE.

## 7. Witness Verification and Reproducibility

All witness sets in `witnesses/` are independently audited by `src/python/verify_witnesses.py` and the official QOBLIB Rust checkers (`qoblib-submission/validation_log.txt`):

- `witnesses/qoblib/06-portfolio/`: 128 verified `.sol` files + manifest (`128/128` passed `check_portfolio` and `qoblib-check-submission`).
- `witnesses/qoblib/07-independentset/`: 30 verified `.sol` files + manifest (`30/30` passed `check_stableset` and `qoblib-check-submission`).
- `witnesses/qplib_open11/`: 11 double-pass verified `.sol` files + manifest.
- `witnesses/qubolib/`: `qubolib_1619_new_proofs.jsonl.gz` (all 1,619 full binary witnesses) and `qubolib_219_incumbent_improvements.csv`.
