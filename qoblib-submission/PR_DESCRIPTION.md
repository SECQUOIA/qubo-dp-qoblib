# Prepared (Unposted) Pull Request Runbook for `ZIB-AOPT/QOBLIB` (PR 1)

> **STATUS: PREPARED LOCALLY, NOT YET POSTED.**
> Per `ZIB-AOPT/QOBLIB` `AI_POLICY.md` (which prohibits automated agents from opening pull requests) and project instructions, this PR has **not** been pushed or opened automatically. The clean public pull request body lives in [`PR_BODY.md`](PR_BODY.md) using QOBLIB's official `.github/PULL_REQUEST_TEMPLATE/submission_results.md` format so internal checklist items are never posted upstream.

All 128 `06-portfolio` (`a010` + `a050`) and 30 `07-independentset` instances in this package were freshly executed on Purdue's Dantzig server (`AMD EPYC 7643`, `g++ 11.5.0`, Python `3.12.16`, HiGHS `1.16.1`) with the current hardened model-verification, `VALID_MIP_DUAL_STATUSES`, and exact `Decimal` downward-flooring (`bound_is_floored = True`) pipeline, and re-verified end-to-end against `ZIB-AOPT/QOBLIB` `origin/main` (`55384509a6`) in [`validation_log.txt`](validation_log.txt).

See [`PR_EXTENDED_DESCRIPTION.md`](PR_EXTENDED_DESCRIPTION.md) and [`PR_EXTENDED_BODY.md`](PR_EXTENDED_BODY.md) for the companion stacked PR 2 covering the 224 remaining `06-portfolio` instances (`a003`–`a005`, `a200`, `a400`).

## Pre-Submission Checklist (Before Opening)

1. **Make `SECQUOIA/qubo-dp-qoblib` public:** Every `*_summary.csv` and submission-root `README.md` sets `Reference` to `https://github.com/SECQUOIA/qubo-dp-qoblib`, which is currently **private**. Merge/push the updated branch to `SECQUOIA/qubo-dp-qoblib` and switch repository visibility to `public` right before opening the QOBLIB PR so maintainers can inspect the code, technical report, and audit logs.
2. **Confirm coauthor details and method folder names:** Configured as:
   - `Submitter`: `David E. Bernal Neira, Sergey Gusev`
   - `Affiliation`: `Purdue University, Purdue University` (repeated to match the 2 authors per `CONTRIBUTING.md`)
   - `Date`: `2026-12-14`
   - Submission folders: `20261214_TwinDP_SpectralOA_BernalGusev` and `20261214_BitsetDP_BernalGusev`
3. **Optional preprint links:** Both submission-root `README.md` files and `PR_BODY.md` cite the two forthcoming manuscripts cleanly as *"manuscript in preparation (Purdue University / SECQUOIA)"* (zero placeholder tags); add arXiv/DOI links once posted if desired.
4. **Confirm certification and open-primal disclosures:** Verify that [`PR_BODY.md`](PR_BODY.md) and the `06-portfolio` submission `README.md` accurately frame (a) that the 24 `a050` optimality claims rely on HiGHS 1.16.1 floating-point MILP dual bounds (minimum conservatively floored margin `0.8508`, spectral infeasibility-exclusion gaps $\ge 7,706,150.2$) without an independently replayable exact rational dual certificate, and (b) that all 40 open `a050` entries are dual-bound-focused with primals worse than archived BKVs.
5. **Confirm AI disclosure wording:** Verify that `### AI disclosure (do not remove)` in [`PR_BODY.md`](PR_BODY.md) and `## AI disclosure` in both submission-root `README.md` files match `ZIB-AOPT/QOBLIB`'s `AI_POLICY.md`.

## Suggested Pull Request Title

`[06-portfolio, 07-independentset] Add exact Twin-DP, Spectral-Shift OA-MILP (46 portfolio closures), and Bitset-DP submissions`

## Commands to Push and Open PR 1 When Ready (Human-Executed)

Option A — Push directly from the verified local worktree (`/path/to/QOBLIB-wt/submission-secquoia-portfolio-mis-dp-oa-2026`, branch `submission/secquoia-portfolio-mis-dp-oa-2026` at `339aecf4`):

```bash
cd /path/to/QOBLIB-wt/submission-secquoia-portfolio-mis-dp-oa-2026
git push -u bernalde submission/secquoia-portfolio-mis-dp-oa-2026
gh pr create \
  --repo ZIB-AOPT/QOBLIB \
  --base main \
  --head bernalde:submission/secquoia-portfolio-mis-dp-oa-2026 \
  --title "[06-portfolio, 07-independentset] Add exact Twin-DP, Spectral-Shift OA-MILP (46 portfolio closures), and Bitset-DP submissions" \
  --body-file /path/to/qubo-dp-qoblib/qoblib-submission/PR_BODY.md
```

Option B — Re-apply the archived patch from scratch onto fresh `ZIB-AOPT/QOBLIB` `main`:

```bash
git clone https://github.com/bernalde/QOBLIB.git qoblib-submit
cd qoblib-submit
git remote add upstream https://github.com/ZIB-AOPT/QOBLIB.git
git fetch upstream main
git checkout -b submission/secquoia-portfolio-mis-dp-oa-2026 upstream/main
gzip -dc /path/to/qubo-dp-qoblib/qoblib-submission/qoblib_submission.patch.gz | git am

# Re-run official CI validation before pushing
uv run --project misc qoblib-check-submission --strict-problem-match 06-portfolio/submissions/20261214_TwinDP_SpectralOA_BernalGusev
uv run --project misc qoblib-check-submission --strict-problem-match 07-independentset/submissions/20261214_BitsetDP_BernalGusev
uv run --project misc qoblib-check-bkv --warn-only --base upstream/main --head HEAD

git push -u origin submission/secquoia-portfolio-mis-dp-oa-2026
gh pr create \
  --repo ZIB-AOPT/QOBLIB \
  --base main \
  --head bernalde:submission/secquoia-portfolio-mis-dp-oa-2026 \
  --title "[06-portfolio, 07-independentset] Add exact Twin-DP, Spectral-Shift OA-MILP (46 portfolio closures), and Bitset-DP submissions" \
  --body-file /path/to/qubo-dp-qoblib/qoblib-submission/PR_BODY.md
```
