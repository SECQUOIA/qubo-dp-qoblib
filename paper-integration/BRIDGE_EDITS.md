# Integration Guide for `qubo-preprocessing-benchmarks/paper/`

To integrate the preprocessing-plus-DP synergy subsection into `paper/manuscript.tex` cleanly without path or terminology drift, apply the following drop-in placements:

## 1. File Placement and Macro Input

1. Copy `dp_synergy_macros.tex` and `tables/*.tex` into `paper/data/followup_dp_synergy_20261206/generated/`.
2. Copy `dp_synergy_subsection.tex` into `paper/dp_synergy_subsection.tex`.
3. In `paper/manuscript.tex` preamble (right after the existing `\input{data/followup_*/macros.tex}` lines):
   ```latex
   \newcommand{\DPTableDir}{data/followup_dp_synergy_20261206/generated}
   \input{data/followup_dp_synergy_20261206/generated/dp_synergy_macros.tex}
   ```
4. In `paper/manuscript.tex` Section 6 (after `\subsection{\RepairSectionTitle}\label{sec:repair-refresh}`):
   ```latex
   \input{dp_synergy_subsection.tex}
   ```

## 2. Suggested Bridge Edits in `abstract.tex`, `manuscript.tex`, and `conclusions.tex`

### `paper/abstract.tex` (append after line 11)

```latex
Paired with a \DPTimeLimitSec{}~s exact and pruned dynamic programming engine across \DPNonArxivTotal{} non-arXiv and \DPArxivTotal{} planted \texttt{XORSAT} instances, Weak preprocessing raises non-arXiv closures from \DPNonArxivRawOpt{} to \DPNonArxivWeakOpt{} (net $+\DPNonArxivWeakNetOverRaw{}$, with \DPNonArxivWeakUnlocked{} unlocks and \DPNonArxivRawOnly{} Raw-only regressions) and accelerates end-to-end runtime on the \DPMutOneSecN{} mutually solved instances requiring at least 1.00~s under Raw, while adding overhead on faster instances.
A thin-level preprocessing guard eliminates all \DPGuardQPLIBVanReg{} single-process vanilla Weak regressions on \texttt{QPLIB}, pre-preprocessing zero-field hub fixing unlocks two additional \texttt{MINLPLib} Chimera instances, and double-pass spin-symmetric frontier dynamic programming closes all \DPQPLIBOpenTotal{} open \texttt{QPLIB} tournament instances.
```

### `paper/manuscript.tex` (`\section{\ProtocolSectionTitle}` and `\section{\ResultsSectionTitle}`)

- Line 611: Extend the opening research-question list to include `or reduce graph width for treewidth-based dynamic programming`.
- Line 613 and `\Cref{tab:design}`: Update `The three timed studies` to `The four timed studies` and add a fourth protocol row summarizing the DP synergy sweep (3,975 instances, `QUBOPreprocessing.jl` v0.2.0 `schedule_budgeted!` / `policy=:budgeted`, `integerize_scale=false`, `materialize(ws; rounding=:nearest)`, 5.0 s soft prep + 6.0 s DP cap across six parallel shards, exact primal verification without nonzero reduction-chain replay, plus the 55-instance single-process guard ablation and 12-thread OpenMP QPLIB pass).
- Line 690 (`\section{\ResultsSectionTitle}`): Add one roadmap sentence:
  ```latex
  Finally, \Cref{sec:dp-synergy} evaluates preprocessing paired with exact and pruned dynamic programming, tests structural guards against width regressions, and closes the remaining open \texttt{QPLIB} tournament instances.
  ```

### `paper/conclusions.tex` (append as final paragraph)

```latex
Pairing preprocessing with treewidth-based dynamic programming shows that variable elimination and width reduction can unlock exact solves that neither stage closes alone, while remaining sensitive to fill-in on thin-level and near-threshold graphs.
On mutually solved instances, preparation overhead made end-to-end runtime slower than Raw dynamic programming on fast inputs and paid off end-to-end only once Raw dynamic programming exceeded one second.
Guarding thin-level graphs and fixing zero-field hubs ahead of preprocessing resolved the \texttt{QPLIB} regressions and unlocked additional \texttt{MINLPLib} Chimera instances, while three \texttt{MQLib} fill-in regressions remained open.
Extending budgeted preprocessing to protect downstream dynamic programming generally will require width-aware acceptance tests that reject local contractions when fill-in pushes residual treewidth across the solver threshold, together with independent exact replay for nonzero reduction chains.
```
