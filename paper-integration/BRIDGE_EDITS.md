# Integration Guide for `qubo-preprocessing-benchmarks/paper/`

This guide explains how to integrate the preprocessing-before-DP subsection and its supplementary material into `qubo-preprocessing-benchmarks/paper/` across both build targets (`manuscript.tex` and `reading-sequence.tex`).

## 1. File Placement, Macros, and Bibliography

1. Copy `dp_synergy_macros.tex` and `tables/*.tex` into `paper/data/followup_dp_synergy_v023_20261214/generated/`.
2. Copy `dp_synergy_subsection.tex` into `paper/dp_synergy_subsection.tex` and `dp_synergy_supplement.tex` into `paper/dp_synergy_supplement.tex`.
3. Append the six verified BibTeX entries in `dp_synergy_refs.bib` to `paper/references.bib`.
4. Load the table path and macros in **both** `paper/manuscript.tex` and `paper/reading-sequence.tex` right after `\input{data/followup_repair_20261104/generated/macros.tex}`:
   ```latex
   \newcommand{\DPTableDir}{data/followup_dp_synergy_v023_20261214/generated}
   \input{data/followup_dp_synergy_v023_20261214/generated/dp_synergy_macros.tex}
   ```
5. In `paper/manuscript.tex`, insert the main subsection at the end of `\section{\ResultsSectionTitle}` (after `\subsection{\RepairSectionTitle}\label{sec:repair-refresh}` and its `\FloatBarrier`):
   ```latex
   \input{dp_synergy_subsection.tex}
   ```
6. In `paper/manuscript.tex`, insert the supplementary section at the end of `\section*{Supplementary Material}` (after `\section{Held-Out SCIP Cases}` and its table):
   ```latex
   \input{dp_synergy_supplement.tex}
   ```
   (`dp_synergy_supplement.tex` begins with `\clearpage` and resets `\setcounter{table}{0}` and `\setcounter{figure}{0}`, so its tables number `D1` and `D2`.)
7. In `paper/reading-sequence.tex`, add a `\subsection*{6.6\quad Preprocessing Before Dynamic Programming}` entry right after `6.5 \RepairSectionTitle` inputting `\DPTableDir/table_dp_collection.tex` (or a matching nonfloating `\captionof{table}` block) so the reading sequence includes the display referenced by its abstract, protocol table, and conclusions.

External macros, packages, and labels expected from `manuscript.tex` (all already present): `\QUBOLibVersion`, `\QUBOLibDataTag`, `\QUBOPreprocessingSolverVersion`, `\QUBOToolsVersion`, `\DeadlineFollowupSGMShiftSec`, `\abs`, `\Cref`, `\eqref`, `\FloatBarrier`, `booktabs`, and labels `prop:gauge`, `eq:gauge-cond`, `sec:verification`, `sec:corpus`, `sec:census-refresh`, `sec:deadline-followup`, `tab:deadline-exact`, and `sec:res-reductions`.
External BibTeX keys expected from the host `paper/references.bib` (in addition to the six entries in `dp_synergy_refs.bib`): `bussieck2003minlplib`, `dunning2018works`, `furini2019qplib`, `hen2019equation`, `koch2025quantum`, `kowalsky2022xorsat`, and `qubolib2026zenodo`.

## 2. Bridge Edits (Anchored by File and Label)

### `paper/abstract.tex` (append one sentence after the solver-deadline sentences)

```latex
With a \DPTimeLimitSec{}~s dynamic programming solver on \DPNonPlantedTotal{} non-planted QUBOLib instances, preprocessing that also permits zero-margin reductions (\DPPrepBudgetSec{}~s soft preparation target) raises solver-reported optimal counts from \DPNonPlantedRawOpt{} to \DPNonPlantedWeakOpt{} (including exact-integer and binary64 variable-elimination statuses), with \DPNonPlantedWeakLost{} losses.
```

### `paper/manuscript.tex` (`\section{Introduction}\label{sec:intro}` and `\subsection{Contributions}`)

- Near `\label{sec:intro}` (`"We study these three uses of the same reduction procedure"` and the downstream-uses paragraph naming certification, deadline pipelines, and repair), note that the solver-pipeline evaluation also includes width-limited dynamic programming (and update `figure-1-overview.tex` / `figure-2-accounting.tex` if you want a fourth panel matching `tab:design`; otherwise scope those figure references explicitly to the three core pipelines).
- In `paper/figures/manuscript/contributions.tex` (item 4, `\SolverRepairContribution`), add one clause noting the evaluation of preprocessing before dynamic programming.

### `paper/study-tables.tex` (`\ProtocolSummaryBody`, referenced by `\label{tab:design}`)

- In `paper/manuscript.tex` (`\section{\ProtocolSectionTitle}\label{sec:corpus}`), extend the opening question list to include whether preprocessing lowers heuristic graph width for dynamic programming, and update `"The three timed studies"` to `"The four timed studies"`.
- In `paper/study-tables.tex`, add one row to `\ProtocolSummaryBody`:
  ```latex
  Dynamic programming & \DPNonPlantedTotal{} non-planted and \DPPlantedTotal{} planted stored QUBOs (\DPCohortTotal{} total), plus a \DPGuardTotal{}-instance guard ablation &
    Raw, Strong, and Weak entering the same four-stage dynamic programming solver &
    Separate \DPPrepBudgetSec{}~s soft preparation target and \DPTimeLimitSec{}~s internal dynamic programming limit; loading, transfer, lifting, and exact primal checks excluded from reported times \\
  ```

### `paper/manuscript.tex` (`\section{\ResultsSectionTitle}\label{sec:results}`)

- Append one roadmap sentence at the start of `\section{\ResultsSectionTitle}`:
  ```latex
  We conclude by testing preprocessing before dynamic programming in \Cref{sec:dp-synergy}.
  ```

### `paper/conclusions.tex` (fold into the third paragraph on solver pipelines)

Append two sentences to the end of the solver-pipeline paragraph (`"The benefit of preprocessing under a deadline depends on the whole solver pipeline..."`):

```latex
Before dynamic programming, preprocessing expands the solvable set when reductions eliminate all variables or lower heuristic elimination width, while preparation overhead dominates on fast inputs and eliminating boundary vertices can introduce fill edges that disrupt thin-level orderings.
Avoiding those losses on layered or near-cap graphs points to width-aware elimination and contraction rules, whereas certifying optimality on nonempty residuals requires exact reduction-chain replay.
```

### `paper/manuscript.tex` (`\section*{Data and Software Availability}`)

- Add one sentence pointing to the companion DP code, aggregated benchmark summaries, archived per-instance raw sweep JSONLs (`results/qubolib_dp_sweep_raw.jsonl.gz`), guard-ablation records, verified witnesses, and deterministic LaTeX generator in `SECQUOIA/qubo-dp-qoblib`.

## 3. Build Verification

After applying the integration edits in `qubo-preprocessing-benchmarks/`, verify both targets compile cleanly with zero undefined references:

```bash
make -C paper pdf reading-sequence
```
