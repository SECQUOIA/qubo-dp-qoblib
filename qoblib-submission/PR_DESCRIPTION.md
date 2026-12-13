# Prepared (Unposted) Pull Request Runbook for `ZIB-AOPT/QOBLIB`

> **STATUS: PREPARED LOCALLY, NOT YET POSTED.**
> Per `ZIB-AOPT/QOBLIB` `AI_POLICY.md` (which prohibits automated agents from opening pull requests) and project instructions, this PR has **not** been pushed or opened automatically. The clean public pull request body lives in [`PR_BODY.md`](PR_BODY.md) using QOBLIB's official `.github/PULL_REQUEST_TEMPLATE/submission_results.md` format so internal checklist items are never posted upstream.

The packaged portfolio results preserve the original objectives, bounds and runtimes. The [implementation archived with the results](https://github.com/SECQUOIA/qubo-dp-qoblib/tree/d21586d86eacb2b50b2d32898407f10415e28c17/src/python) shifted only negative eigenvalues. The archive contains no per-run source hashes. Its logs do not establish whether every historical HiGHS status would pass current checks. The updated patch corrects the method description in the portfolio summaries and READMEs. The historical validation log predates these wording changes. Before submission, review the revised text and rerun the official checks below.

## Pre-Submission Checklist (Before Opening)

1. **Make `SECQUOIA/qubo-dp-qoblib` public:** Every `*_summary.csv` and submission-root `README.md` sets `Reference` to `https://github.com/SECQUOIA/qubo-dp-qoblib`, which is currently **private**. Switch `SECQUOIA/qubo-dp-qoblib` to public right before opening the QOBLIB PR so maintainers can inspect the code, technical report, and audit logs.
2. **Confirm coauthor details and method folder names with Sergey Gusev:** Currently configured as:
   - `Submitter`: `David E. Bernal Neira, Sergey Gusev`
   - `Affiliation`: `Purdue University, Purdue University` (repeated to match the 2 authors per `CONTRIBUTING.md`)
   - `Date`: `2026-12-11`
   - Submission folders: `20261211_TwinDP_SpectralOA_BernalGusev` and `20261211_BitsetDP_BernalGusev`
   If Sergey selects a different method name (or affiliation/date), regenerate both submission trees in one command using `generate_qoblib_submission.py --portfolio-dir ... --mis-dir ... --overwrite`, re-run `qoblib-check-submission --generate-readme --strict-problem-match`, and update the paths in `PR_BODY.md`.
3. **Optional preprint links:** Both submission-root `README.md` files and `PR_BODY.md` cite the two forthcoming manuscripts cleanly as *"manuscript in preparation (Purdue University / SECQUOIA)"* (no placeholder tags remain); add arXiv/DOI links once posted if desired.
4. **Confirm certification and open-primal disclosures:** Verify that the explicit disclosures in [`PR_BODY.md`](PR_BODY.md) and the `06-portfolio` submission `README.md` — noting (a) that the 24 `a050` optimality claims rely on HiGHS 1.14.0 floating-point MILP dual bounds without an independently replayable exact rational dual certificate, and (b) that all 40 open `a050` entries are dual-bound-focused with primals worse than archived BKVs — match your intended framing.
5. **Confirm AI disclosure wording:** Verify that `### AI disclosure (do not remove)` in [`PR_BODY.md`](PR_BODY.md) and `## AI disclosure` in both submission-root `README.md` files match your preference under `ZIB-AOPT/QOBLIB`'s `AI_POLICY.md` (which requires naming the tool and model version and declaring `none`, `assisted`, or `generated`).
6. **Decide single PR or two PRs:** Both `06-portfolio` (128 instances) and `07-independentset` (30 instances) are validated together on the prepared branch (`qoblib_submission.patch.gz`). You can open one combined PR or split them by cherry-picking one problem directory per PR. Note that `06-portfolio` already has open community PR `#105` on `ZIB-AOPT/QOBLIB`, while `main` remains at `55384509a6`.

## Suggested Pull Request Title

`[06-portfolio, 07-independentset] Add exact Twin-DP, Spectral-Shift OA-MILP (46 portfolio closures), and Bitset-DP submissions`

## Commands to Push and Open the PR When Ready (Human-Executed)

Your fork `bernalde/QOBLIB` already exists on GitHub (currently behind upstream `ZIB-AOPT/QOBLIB` `main`). Apply the prepared patch on top of fresh `upstream/main`, re-verify with QOBLIB's CI tools, push to `bernalde/QOBLIB`, and open the PR using the clean standalone [`PR_BODY.md`](PR_BODY.md):

```bash
git clone https://github.com/bernalde/QOBLIB.git qoblib-submit
cd qoblib-submit
git remote add upstream https://github.com/ZIB-AOPT/QOBLIB.git
git fetch upstream main
git checkout -b submission/secquoia-portfolio-mis-dp-oa-2026 upstream/main
gzip -dc /path/to/qubo-dp-qoblib/qoblib-submission/qoblib_submission.patch.gz | git am

# Re-run official CI validation before pushing
uv run --project misc qoblib-check-submission --strict-problem-match 06-portfolio/submissions/20261211_TwinDP_SpectralOA_BernalGusev
uv run --project misc qoblib-check-submission --strict-problem-match 07-independentset/submissions/20261211_BitsetDP_BernalGusev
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
