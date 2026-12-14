# Prepared (Unposted) Pull Request Runbook for `ZIB-AOPT/QOBLIB` (PR 2 — Extended `06-portfolio` `a003`–`a400`)

> **STATUS: PREPARED LOCALLY, NOT YET POSTED.**
> Per `ZIB-AOPT/QOBLIB` `AI_POLICY.md` (which prohibits automated agents from opening pull requests) and project instructions, this PR has **not** been pushed or opened automatically. The clean public pull request body lives in [`PR_EXTENDED_BODY.md`](PR_EXTENDED_BODY.md) using QOBLIB's official `.github/PULL_REQUEST_TEMPLATE/submission_results.md` format.

## Branch Stacking & GitHub Cross-Fork Note

The local PR 2 branch `submission/secquoia-portfolio-a003-a400-2026` (`ca02bfaa`, worktree `/path/to/QOBLIB-wt/submission-secquoia-portfolio-a003-a400-2026`) is **stacked directly on PR 1** (`submission/secquoia-portfolio-mis-dp-oa-2026`, `339aecf4`), and its single commit adds only `06-portfolio/submissions/20261214_NetPosOA_TwinDP_BernalGusev/` (completely disjoint from PR 1's paths).

Because GitHub cross-fork PRs targeting `ZIB-AOPT/QOBLIB` can only set `--base` to a branch in `ZIB-AOPT/QOBLIB` (such as `main`), you have two clean ways to open PR 2:

1. **Wait for PR 1 to merge into `ZIB-AOPT/QOBLIB:main` (recommended for strict stacking):** Push `submission/secquoia-portfolio-a003-a400-2026` as-is (or rebase onto updated `upstream/main` after PR 1 merges) and open PR 2 against `--base main`.
2. **Open PR 2 immediately alongside PR 1 without duplicating PR 1's diff:** Cherry-pick `ca02bfaa` (or apply `qoblib_extended_submission.patch.gz`) onto a clean branch off `origin/main` (`55384509a6`) and open PR 2 against `--base main` immediately. Both PRs touch completely disjoint directories and merge cleanly in either order.

## Suggested Pull Request Title

`[06-portfolio] Add Net-Position OA-MILP and Twin-DP submissions for a003-a005, a200, and a400 (224 instances, 120 proved optimal)`

## Commands to Push and Open PR 2 When Ready (Human-Executed)

Option A — Push the prepared stacked branch directly (open PR 2 against `main` after PR 1 merges, or immediately if you are fine with PR 2's diff including PR 1 until PR 1 merges):

```bash
cd /path/to/QOBLIB-wt/submission-secquoia-portfolio-a003-a400-2026
git push -u bernalde submission/secquoia-portfolio-a003-a400-2026
gh pr create \
  --repo ZIB-AOPT/QOBLIB \
  --base main \
  --head bernalde:submission/secquoia-portfolio-a003-a400-2026 \
  --title "[06-portfolio] Add Net-Position OA-MILP and Twin-DP submissions for a003-a005, a200, and a400 (224 instances, 120 proved optimal)" \
  --body-file /path/to/qubo-dp-qoblib/qoblib-submission/PR_EXTENDED_BODY.md
```

Option B — Apply `qoblib_extended_submission.patch.gz` cleanly onto `upstream/main` if you want PR 2's diff independent of PR 1 immediately:

```bash
git -C /path/to/QOBLIB fetch origin main
git -C /path/to/QOBLIB worktree add -b submission/secquoia-portfolio-a003-a400-2026-standalone /path/to/QOBLIB-wt/submission-pr2-standalone origin/main
cd /path/to/QOBLIB-wt/submission-pr2-standalone
gzip -dc /path/to/qubo-dp-qoblib/qoblib-submission/qoblib_extended_submission.patch.gz | git am
uv run --project misc qoblib-check-submission --strict-problem-match 06-portfolio/submissions/20261214_NetPosOA_TwinDP_BernalGusev
uv run --project misc qoblib-check-bkv --warn-only --base origin/main --head HEAD
git push -u bernalde submission/secquoia-portfolio-a003-a400-2026-standalone
gh pr create \
  --repo ZIB-AOPT/QOBLIB \
  --base main \
  --head bernalde:submission/secquoia-portfolio-a003-a400-2026-standalone \
  --title "[06-portfolio] Add Net-Position OA-MILP and Twin-DP submissions for a003-a005, a200, and a400 (224 instances, 120 proved optimal)" \
  --body-file /path/to/qubo-dp-qoblib/qoblib-submission/PR_EXTENDED_BODY.md
```
