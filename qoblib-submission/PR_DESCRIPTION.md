# Prepared (Unposted) Pull Request for `ZIB-AOPT/QOBLIB`

> **STATUS: PREPARED LOCALLY, NOT YET POSTED.**
> Per `ZIB-AOPT/QOBLIB` `AI_POLICY.md` and project instructions, this PR has **not** been pushed or opened automatically. Review the pre-submission checklist below before pushing to your fork and opening the PR.

## Pre-Submission Checklist

1. **Public reference URL:** Every `*_summary.csv` and root `README.md` currently sets `Reference` to `https://github.com/SECQUOIA/qubo-dp-qoblib` (created as a **private** repository). Make `SECQUOIA/qubo-dp-qoblib` public (or replace `Reference` with your public paper / arXiv URL and re-run `generate_qoblib_submission.py`) before opening the public QOBLIB PR.
2. **Authorship & Affiliation:** Currently set to `David E. Bernal Neira` (`Purdue University`). Update `SUBMITTER` and `AFFILIATION` in `generate_qoblib_submission.py` if co-authors should be listed, and re-run `qoblib-check-submission --generate-readme --strict-problem-match`.
3. **Review AI disclosure:** Verify the `## AI disclosure` block below and in both submission-root `README.md` files matches your preference under `ZIB-AOPT/QOBLIB`'s `AI_POLICY.md`.
4. **Decide single PR vs. two PRs:** Both `06-portfolio/submissions/20261206_TwinDP_SpectralOA_Bernal` (128 instances) and `07-independentset/submissions/20261206_BitsetDP_Bernal` (30 instances) are validated on the same prepared branch; you may submit them together or cherry-pick `06-portfolio` alone.

---

## Suggested Pull Request Title

`[06-portfolio, 07-independentset] Add exact Twin-DP, Spectral-Shift OA-MILP (46 portfolio closures), and Bitset-DP submissions`

---

## Pull Request Description (Copy-Paste Ready)

### Summary

This pull request adds two deterministic classical submissions validated directly against the official QOBLIB Rust solution checkers (`check_portfolio`, `check_stableset`) and `qoblib-check-submission`:

1. **`06-portfolio/submissions/20261206_TwinDP_SpectralOA_Bernal` (128 instances: all 64 `a010_*_b004` and all 64 `a050_*_b020`):**
   - **`a010_*_b004` (64/64 proved optimal):** Exact twin-count layered dynamic programming (`solve_portfolio_dp.cpp`, C++20) exploiting the exact 3-unit copy-slot symmetry (`|S| = 10,606` feasible states per period) and an exact $O(20|S|)$ $L_1$ distance transform for inter-period rebalancing costs, paired with an exact spectral infeasibility-exclusion certificate on the unconstrained QUBO. Solves all 64 instances in 1.97 s total, closing all 38 instances that reached the 1-hour time limit in `20250819_MIP_Schicker`.
   - **`a050_*_b020` (24/64 proved optimal, 48/48 open bounds tightened):** Exact twin-symmetry spectral-shift outer-approximation MILP (`certify_a050_8.py` and `sweep_a050_all48.py`, Python 3.13 + HiGHS 1.14.0). Shifting each period's twin risk Hessian by its minimum eigenvalue with exact unary linearization over $k \in \{0, 1, 2, 3\}$ proves strict optimality on all 16 `l0`/`l1e-6` instances and closes all 8 open `l1e-5` instances (each certified with at least 0.75-unit margin above the next integer objective), while strictly tightening the optimality lower bound over the 1-hour Gurobi baseline on all 48/48 open `a050_*_b020` instances.
   - **Aggregate `06-portfolio` impact:** 88/128 instances proved optimal (closing 46 instances that timed out at 1 hour in `20250819_MIP_Schicker`, reducing open instances from 86 to 40, and proving 66 instances currently marked `best known` in `06-portfolio/solutions/`). Every solution file is in QOBLIB canonical position-line format generated via `06-portfolio/misc/lp_sol_to_canonical.py` with claimed integer objectives verified bit-for-bit by `check_portfolio`.

2. **`07-independentset/submissions/20261206_BitsetDP_Bernal` (30 exact instances):**
   - Exact bitset suffix-merging dynamic programming (`bitset_dp_mis.cpp`, C++20) with reverse-degeneracy vertex ordering and greedy bitset clique-cover pruning, proving exact optimality at zero branch-and-bound nodes (e.g., `brock200-1..4` in 0.01--0.04 s). Every solution file is in canonical 1-based active-vertex format verified by `check_stableset`.

### Reference, Hardware, and Software

- **Code & Technical Report:** https://github.com/SECQUOIA/qubo-dp-qoblib (see `REPORT.md` for full formulations, hyperparameters, and audit logs).
- **Hardware:** Intel(R) Xeon(R) w5-2565X (18 cores, 36 threads), 39 GiB RAM, Ubuntu Linux x86_64.
- **Software:** `g++ 13.3.0` (`-O3 -std=c++20 -march=native`), Python 3.13.5, `numpy`, `scipy`, `highspy` (HiGHS 1.14.0).

### Validation Executed Locally (Base: `ZIB-AOPT/QOBLIB` `main` `55384509a6`)

- `uv run --project misc qoblib-check-submission --strict-problem-match 06-portfolio/submissions/20261206_TwinDP_SpectralOA_Bernal`: **128/128 passed, 0 failed (`Overall: OK`, exit code 0)** with `check_portfolio`.
- `uv run --project misc qoblib-check-submission --strict-problem-match 07-independentset/submissions/20261206_BitsetDP_Bernal`: **30/30 passed, 0 failed (`Overall: OK`, exit code 0)** with `check_stableset`.
- `uv run --project misc qoblib-check-bkv --warn-only --base main --head HEAD`: **Best-known-value check passed (exit code 0)**.

### AI disclosure

assisted: C++20/Python solver implementations, verification scripts, and QOBLIB submission packaging were drafted with an AI coding assistant (Google Antigravity), then reviewed, independently audited against raw `.qs.xz`/`.gph` models and QOBLIB's Rust solution checkers, and verified by the submitting author.

---

## Commands to Push and Open the PR When Ready

Apply the validated patch cleanly on a fresh fork of `ZIB-AOPT/QOBLIB` (or push directly from your fork):

```bash
git clone https://github.com/bernalde/QOBLIB.git qoblib-submit
cd qoblib-submit
git remote add upstream https://github.com/ZIB-AOPT/QOBLIB.git
git fetch upstream main
git checkout -b submission/secquoia-portfolio-mis-dp-oa-2026 upstream/main
gzip -dc /path/to/qubo-dp-qoblib/qoblib-submission/qoblib_submission.patch.gz | git am

# Re-run official CI validation before pushing
uv run --project misc qoblib-check-submission --strict-problem-match 06-portfolio/submissions/20261206_TwinDP_SpectralOA_Bernal
uv run --project misc qoblib-check-submission --strict-problem-match 07-independentset/submissions/20261206_BitsetDP_Bernal
uv run --project misc qoblib-check-bkv --warn-only --base upstream/main --head HEAD

# Push to your fork and open the PR against ZIB-AOPT/QOBLIB
git push -u origin submission/secquoia-portfolio-mis-dp-oa-2026
gh pr create \
  --repo ZIB-AOPT/QOBLIB \
  --base main \
  --head bernalde:submission/secquoia-portfolio-mis-dp-oa-2026 \
  --title "[06-portfolio, 07-independentset] Add exact Twin-DP, Spectral-Shift OA-MILP (46 portfolio closures), and Bitset-DP submissions" \
  --body-file /path/to/qubo-dp-qoblib/qoblib-submission/PR_DESCRIPTION.md
```
