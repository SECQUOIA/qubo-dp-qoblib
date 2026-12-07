# Prepared (Unposted) Follow-Up PR Runbook for `ZIB-AOPT/QOBLIB` (Compatible with PR `#105`)

> **STATUS: PREPARED LOCALLY ON BRANCH `exp/portfolio-a003-a400-csv`, NOT YET POSTED.**
> Open this follow-up PR **after** our first PR (`20261207_TwinDP_SpectralOA_BernalGusev` + `20261207_BitsetDP_BernalGusev`) and/or community PR `#105` (`20261126_QIcing_RuzzaLaCorteSalvi`) are merged (or directly against `ZIB-AOPT/QOBLIB` `main` / PR `#105`'s branch, since there is zero path overlap).

## Verified Compatibility Matrix

The frozen patch `qoblib_extended_submission.patch.gz` (673 files, strictly under `06-portfolio/submissions/20261207_NetPosOA_TwinDP_BernalGusev/`) has been verified to apply cleanly with **zero conflicts** and **zero CI warnings** on:
1. `ZIB-AOPT/QOBLIB` `main` (`55384509a6`),
2. `ZIB-AOPT/QOBLIB` `main` + PR `#105` (`a029da45e8`), and
3. `ZIB-AOPT/QOBLIB` `main` + PR `#105` (`a029da45e8`) + our first PR (`20261207_TwinDP_SpectralOA_BernalGusev` + `20261207_BitsetDP_BernalGusev`).

## Pre-Submission Checklist

1. **Merge or expose `exp/portfolio-a003-a400-csv` on public `SECQUOIA/qubo-dp-qoblib`:** Ensure `SECQUOIA/qubo-dp-qoblib` is public and either merge `exp/portfolio-a003-a400-csv` into `main` or keep the branch publicly readable.
2. **Confirm folder name and date:** Currently `20261207_NetPosOA_TwinDP_BernalGusev` (`Date = 2026-12-07`, `Submitter = David E. Bernal Neira, Sergey Gusev`, `Affiliation = Purdue University, Purdue University`). Regenerate in one command via `generate_qoblib_extended_submission.py --sub-dir ... --date ...` if you open it on a later date or rename the method.
3. **Human-opened PR (`AI_POLICY.md`):** Open the PR yourself using the clean standalone [`PR_EXTENDED_BODY.md`](PR_EXTENDED_BODY.md).

## Suggested Pull Request Title

`[06-portfolio] Add Net-Position Spectral-Shift OA-MILP & Twin-DP submission (8/8 a200 l1e-6 proved optimal, 4 BKV improvements over PR #105)`

## Commands to Apply, Re-Validate, and Open the Follow-Up PR

### Option A: Open against `ZIB-AOPT/QOBLIB` `main` (after PR `#105` and/or our first PR are merged)

```bash
git clone https://github.com/bernalde/QOBLIB.git qoblib-submit-extended
cd qoblib-submit-extended
git remote add upstream https://github.com/ZIB-AOPT/QOBLIB.git
git fetch upstream main
git checkout -b submission/secquoia-portfolio-a003-a400-oa-dp-2026 upstream/main
gzip -dc /path/to/qubo-dp-qoblib/qoblib-submission/qoblib_extended_submission.patch.gz | git am

uv run --project misc qoblib-check-submission --strict-problem-match 06-portfolio/submissions/20261207_NetPosOA_TwinDP_BernalGusev
uv run --project misc qoblib-check-bkv --warn-only --base upstream/main --head HEAD

git push -u origin submission/secquoia-portfolio-a003-a400-oa-dp-2026
gh pr create \
  --repo ZIB-AOPT/QOBLIB \
  --base main \
  --head bernalde:submission/secquoia-portfolio-a003-a400-oa-dp-2026 \
  --title "[06-portfolio] Add Net-Position Spectral-Shift OA-MILP & Twin-DP submission (8/8 a200 l1e-6 proved optimal, 4 BKV improvements over PR #105)" \
  --body-file /path/to/qubo-dp-qoblib/qoblib-submission/PR_EXTENDED_BODY.md
```

### Option B: Stack directly on top of PR `#105` before PR `#105` merges

```bash
git fetch upstream pull/105/head:pr105-base
git checkout -b submission/secquoia-portfolio-a003-a400-on-pr105 pr105-base
gzip -dc /path/to/qubo-dp-qoblib/qoblib-submission/qoblib_extended_submission.patch.gz | git am
uv run --project misc qoblib-check-submission --strict-problem-match 06-portfolio/submissions/20261207_NetPosOA_TwinDP_BernalGusev
uv run --project misc qoblib-check-bkv --warn-only --base pr105-base --head HEAD
```
