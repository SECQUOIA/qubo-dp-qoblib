### Summary

This pull request adds two deterministic classical submissions validated directly against the official QOBLIB Rust solution checkers (`check_portfolio` and `check_stableset`) and `qoblib-check-submission`:

1. **`06-portfolio/submissions/20261206_TwinDP_SpectralOA_Bernal` (128 instances: all 64 `a010_*_b004` and all 64 `a050_*_b020`):**
   - **`a010_*_b004` (64/64 proved optimal):** Exact twin-count layered dynamic programming (`solve_portfolio_dp.cpp`, C++20) exploiting the exact 3-unit copy-slot symmetry (`|S| = 10,606` downward-closed feasible states per period) and an exact $O(20|S|)$ two-pass $L_1$ distance transform for inter-period rebalancing costs, paired with a spectral infeasibility-exclusion bound exceeding the feasible optimum by over $9 \times 10^6$ on every instance. Solves all 64 instances in 1.97 s total (mean 0.031 s), closing all 38 instances that reached the 1-hour time limit in `20250819_MIP_Schicker`.
   - **`a050_*_b020` (24/64 certified optimal, 48/48 open bounds tightened):** Exact twin-symmetry spectral-shift outer-approximation MILP (`certify_a050_8.py` and `sweep_a050_all48.py`, Python 3.13 + HiGHS 1.14.0). Shifting each period's twin risk Hessian by its minimum eigenvalue with exact unary linearization over $k \in \{0, 1, 2, 3\}$ certifies optimality on all 16 `l0`/`l1e-06` instances (0.63–5.52 s each) and closes all 8 open `l1e-05` instances (4.93–88.12 s each, each with a HiGHS dual lower bound exceeding $\text{UB}^* - 1$ by at least 0.858 units), while strictly tightening the optimality lower bound over the archived 1-hour Gurobi baseline on all 48/48 open `a050_*_b020` instances (the 40 remaining open $\lambda \ge 5 \times 10^{-5}$ instances run in 25.8–36.7 s each).
   - **Aggregate `06-portfolio` impact:** 88/128 instances proved optimal, closing 46 instances that timed out at 1 hour in `20250819_MIP_Schicker` (reducing open instances from 86 to 40) and proving 66 instances currently labeled `best known` in `06-portfolio/solutions/` (22 were already labeled `optimal`). Every solution file is in QOBLIB canonical position-line format generated via `06-portfolio/misc/lp_sol_to_canonical.py` with claimed integer objectives verified bit-for-bit by `check_portfolio`.

2. **`07-independentset/submissions/20261206_BitsetDP_Bernal` (30 exact instances):**
   - Exact bitset suffix-merging dynamic programming (`bitset_dp_mis.cpp`, C++20) with reverse-degeneracy vertex ordering and greedy bitset clique-cover pruning, proving exact optimality without branch-and-bound search and without state-cap truncation (for example, `brock200-1..4` in 0.009–0.025 s; all 30 instances were previously closed by `20250715_MIP_Schicker`). Every solution file is in canonical 1-based active-vertex format verified by `check_stableset`.

### Reference, Hardware, and Software

- **Code and Technical Report:** https://github.com/SECQUOIA/qubo-dp-qoblib (see `REPORT.md` for full formulations, hyperparameters, trusted-code boundaries, and audit logs).
- **Hardware:** Intel(R) Xeon(R) w5-2565X (18 cores, 36 threads), 39 GiB RAM, Ubuntu Linux x86_64.
- **Software:** `g++ 13.3.0` (`-O3 -std=c++20 -march=native`), Python 3.13.5, `numpy`, `scipy`, and `highspy` (HiGHS 1.14.0).

### Validation Executed Locally (Base: `ZIB-AOPT/QOBLIB` `main` `55384509a6`)

- `uv run --project misc qoblib-check-submission --strict-problem-match 06-portfolio/submissions/20261206_TwinDP_SpectralOA_Bernal`: **128/128 passed, 0 failed (`Overall: OK`, exit code 0)** with `check_portfolio`.
- `uv run --project misc qoblib-check-submission --strict-problem-match 07-independentset/submissions/20261206_BitsetDP_Bernal`: **30/30 passed, 0 failed (`Overall: OK`, exit code 0)** with `check_stableset`.
- `uv run --project misc qoblib-check-bkv --warn-only --base main --head HEAD`: **Best-known-value check passed (exit code 0)**.

### AI disclosure

assisted: C++20/Python solver implementations, verification scripts, and QOBLIB submission packaging were drafted with an AI coding assistant (Google Antigravity), then reviewed, independently audited against raw `.qs.xz`/`.gph` models and QOBLIB's Rust solution checkers, and verified by the submitting author.
