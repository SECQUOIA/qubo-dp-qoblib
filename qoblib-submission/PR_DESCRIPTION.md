# Prepared (Unposted) Pull Request Runbook for `ZIB-AOPT/QOBLIB`

> **STATUS: PREPARED LOCALLY, NOT YET POSTED.**
> Per `ZIB-AOPT/QOBLIB` `AI_POLICY.md` and project instructions, this PR has **not** been pushed or opened automatically. The clean public pull request body lives in [`PR_BODY.md`](PR_BODY.md) so internal checklist items are never posted to upstream QOBLIB.

## Pre-Submission Checklist

1. **Public reference URL:** Every `*_summary.csv` and submission-root `README.md` currently sets `Reference` to `https://github.com/SECQUOIA/qubo-dp-qoblib` (created as a **private** repository). Make `SECQUOIA/qubo-dp-qoblib` public (or replace `Reference` with your public paper or arXiv URL and re-run `generate_qoblib_submission.py`) before opening the public QOBLIB PR.
2. **Authorship, affiliation, and method name:** Currently set to `David E. Bernal Neira` (`Purdue University`) and `20261206_TwinDP_SpectralOA_Bernal` / `20261206_BitsetDP_Bernal`. Update `SUBMITTER`, `AFFILIATION`, and folder names in `generate_qoblib_submission.py` once coauthors and method naming are finalized, then re-run `qoblib-check-submission --generate-readme --strict-problem-match`.
3. **Review AI disclosure:** Verify that the `## AI disclosure` block in [`PR_BODY.md`](PR_BODY.md) (and in both submission-root `README.md` files) matches your preference under `ZIB-AOPT/QOBLIB`'s `AI_POLICY.md`.
4. **Decide single PR or two PRs:** Both `06-portfolio/submissions/20261206_TwinDP_SpectralOA_Bernal` (128 instances) and `07-independentset/submissions/20261206_BitsetDP_Bernal` (30 instances) are validated on the same prepared branch; you may submit them together or cherry-pick `06-portfolio` alone.

## Suggested Pull Request Title

`[06-portfolio, 07-independentset] Add exact Twin-DP, Spectral-Shift OA-MILP (46 portfolio closures), and Bitset-DP submissions`

## Commands to Push and Open the PR When Ready

Apply the validated patch cleanly on a fresh fork of `ZIB-AOPT/QOBLIB`, re-verify with QOBLIB's CI tools, push, and open the PR using the clean standalone [`PR_BODY.md`](PR_BODY.md):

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
  --body-file /path/to/qubo-dp-qoblib/qoblib-submission/PR_BODY.md
```
