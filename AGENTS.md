# AGENTS.md — Instructions for AI Coding Agents

**Project:** Beyond the Result — counterfactual decision-quality evaluation for football
**Audience:** AI coding agents and human contributors
**Last updated:** 3 December 2026

Read this file **before** touching the repository. Then read [`CONTEXT.md`](CONTEXT.md)
(the research source of truth) and [`PROGRESS.md`](PROGRESS.md) (where the work currently
stands).

---

## 0. The one thing to understand first

This is an **academic research project**, not a product. It is assessed on whether its
claims are *defensible*, not on whether it ships. That inverts several normal engineering
instincts:

- A model that performs well but cannot be validated is **worth less** than a simple one
  that can.
- Deleting a result because it is inconvenient is **misconduct**, not tidying.
- "It works" is not the bar. "It works, and here is the evidence, and here is what it
  cannot do" is the bar.

The thesis's central contribution is a **validation methodology for a quantity that has no
ground truth**. Protect that. Everything else is secondary.

---

## 1. Current phase — what you may and may not do

**Phase: foundation complete, modelling not started.**

| | |
|---|---|
| ✅ Allowed | Pipeline code in `src/`, tests, docs, EDA, baselines (xT, VAEP) |
| ⚠️ Ask first | Adding a dependency; changing the data splits; changing the DQ definition |
| ❌ Do not | Start Tier 3 (deep learning) before Tier 2 is validated; invent new research questions; change datasets |

The phase plan is **CONTEXT.md §20**. Do not skip ahead. If a phase gate has not been met,
say so rather than working around it.

---

## 2. Hard rules

### 2.1 Never modify raw data
`data/raw/` and `data/external/` are **immutable**. No script writes there, ever. Derived
data goes to `data/interim/` (scratch) or `data/processed/` (analysis-ready Parquet).
If you think you need to "fix" a raw file, you are wrong — handle it in the loader and
document the defect in `docs/datasets/dataset_metadata.md`.

### 2.2 Never hard-code a path
All paths come from `beyond_the_result.config.paths`:

```python
from beyond_the_result.config import paths, settings

events_dir = paths.statsbomb / "events"  # correct
events_dir = Path("data/raw/statsbomb/events")  # WRONG — breaks BTR_DATA_DIR
```

### 2.3 Never fabricate a number
Every figure in a document must be either `[MEASURED]` (computed from files in this repo,
by a script that is committed) or `[PUBLISHED]` (cited to a primary source) or
`[UNVERIFIED]` (explicitly flagged). If you cannot verify it, say so. Do not round, infer,
or recall numbers from memory.

This has already caught real errors: a dataset's own title said "Soccer match events" while
its only file was a DBLP co-authorship graph, and a web search reported SkillCorner as
10 matches when the repository holds 20.

### 2.4 Never let outcome information leak into features
This is the project's most dangerous failure mode, because it produces *good-looking*
results that are worthless. Specifically forbidden in the feature set:

- anything observed **after** the action (`pass_outcome`, the eventual receiver, any
  possession-level aggregate computed over the whole possession);
- **player identity** — a model that learns "elite players pass well" and then rates elite
  players highly is circular. Identity enters only at aggregation.

Splits are **by match, never by action**, and the in-domain test set is **strictly later in
time** than training. Leakage controls must be covered by a test in `tests/`, not assumed.

### 2.5 Never report accuracy on imbalanced outcomes
Use Brier score, log-loss, ROC-AUC and a calibration curve. A miscalibrated success model
corrupts every downstream `Q̂`, so calibration matters more than ranking.

### 2.6 Never claim one model beats another without evidence
Report an interval or a significance test across matches. "Model A scored higher" on a
single split is not a finding.

---

## 3. Architecture rules

```
src/beyond_the_result/     all reusable logic lives here
scripts/                   thin CLI wrappers — no logic
notebooks/                 exploration only — never the pipeline
tests/                     pytest; cheap by default
```

- **If a notebook produces a thesis number, that computation must move into `src/` with a
  test.** Notebooks are not reproducible artefacts.
- **Composition over inheritance.** The model layer is three independent estimators
  (selection, success, value) composed into `Q̂`. Keep them independent — the decomposition
  exists so each part is *separately validatable*.
- **Pure functions where possible.** A function that takes a dataframe and returns a
  dataframe is testable; one that reads and writes files internally is not.

### Dependency policy
The dependency list in `pyproject.toml` is deliberately small and each entry is justified
in `docs/research/model_comparison.md`. **Before adding one, ask:**

1. Does an existing dependency do this?
2. Is it worth the reproducibility cost?
3. Is it justified in the research docs?

Use the published libraries rather than reimplementing: `socceraction` for SPADL and the
VAEP baseline, `kloppy` for reading DFL/SkillCorner/PFF formats, `mplsoccer` for pitches.
Reimplementing VAEP would waste weeks and introduce bugs.

Explicitly rejected (see `model_comparison.md` for reasoning): transformer/LLM event
models, broadcast computer vision, a single end-to-end "decision network", and any web/API
framework. **This project has no backend, no frontend and no database.** Do not add one.

---

## 4. Coding standards

- **Python 3.12**, managed by **uv**. Never `pip install` into the venv directly — add to
  `pyproject.toml` and run `uv sync` so `uv.lock` stays authoritative.
- **Type hints** on public functions. `from __future__ import annotations` at the top.
- **Ruff** for lint and format (`line-length = 100`), **mypy** for types.
- **Naming:** `snake_case` functions/variables, `PascalCase` classes, `UPPER_SNAKE`
  constants. Domain terms keep their published spelling: `xT`, `xG`, `VAEP`, `SPADL`, `DQ`.
- **Docstrings** state *why*, not *what*. The code says what it does.
- **Comments** explain non-obvious decisions, especially where a choice affects a research
  result. Do not narrate.
- **Seeds:** every stochastic step takes its seed from `settings.random_seed`. Never
  hard-code `42` inline.

### Commands

```bash
uv sync                                  # create/refresh the environment
uv run pytest                            # tests
uv run ruff check . && uv run ruff format .
uv run mypy src
uv run python scripts/profile_datasets.py
```

---

## 5. Documentation duties — not optional

Three documents must stay current. **Updating them is part of the task, not a follow-up.**

| File | Update when | What goes in |
|---|---|---|
| [`CONTEXT.md`](CONTEXT.md) | A research or architectural decision changes | The decision **and the reason**, plus a row in the §25 change log |
| [`PROGRESS.md`](PROGRESS.md) | Any session that changes the repo | What was done, what is in flight, what is blocked, next steps |
| [`AGENTS.md`](AGENTS.md) | A new rule or constraint emerges | The rule and why it exists |

Also update `docs/datasets/dataset_metadata.md` whenever a dataset is added, corrected or
re-measured — with the measurement script that produced the new numbers.

**A change to datasets, models, research questions or evaluation design without a
corresponding CONTEXT.md change-log entry is an incomplete change.**

---

## 6. Research integrity

These are not style preferences.

1. **Report negative results.** If DQ fails its split-half reliability threshold, that is a
   finding. Write it down. Do not tune until it passes and then report only the tuned
   number.
2. **State assumptions where they are made**, not in a footnote at the end.
3. **Do not p-hack.** The hypotheses and thresholds in CONTEXT.md §5 were fixed in advance.
   Changing a threshold after seeing results requires a change-log entry saying so.
4. **Preserve the audit trail.** Never rewrite history to hide a wrong turn. The record of
   what was tried matters for the thesis.
5. **Attribution is a legal obligation.** StatsBomb requires source attribution and their
   logo; Impect requires credit and their logo; DFL and Wyscout data are CC-BY 4.0.
   See `docs/datasets/dataset_metadata.md` §3.
6. **Ethics.** Do not produce public rankings of named players. Measured finding: women's
   matches have systematically worse freeze-frame coverage (7.11 vs 8.33 opponents
   visible). Any cross-gender comparison must control for this, or it reports a *camera*
   difference as a *football* difference.

---

## 7. Known traps

| Trap | Why it bites | What to do |
|---|---|---|
| **Scoring DQ against the best alternative** | `max` over noisy estimates is biased upward, so nearly every decision scores negative. The earlier prototype hit exactly this | Use a **distributional** reference (mean / p75); ablate it |
| **Training on played actions, scoring unplayed ones** | Covariate shift — players do not choose at random. The main internal-validity threat | Restrict to supported regions, report the out-of-support fraction, propensity-weight, and measure the bias in the simulator |
| **Defenders and goalkeepers topping the leaderboard** | Safe play is low-variance, so it scores well | Role-conditioned normalisation, or report honestly as a limitation |
| **Assuming all 22 players are visible** | Mean is **8.0 of 11 opponents**; only 7.0% of frames show all eleven | Carry visibility as a covariate; never silently drop it |
| **Random k-fold on event data** | Actions within a possession are heavily correlated → leakage | `GroupKFold` by match; strictly temporal final holdout |
| **Trusting a dataset's title** | Already burned once (see §2.3) | Verify the *files* |

---

## 8. When you are unsure

**Ask, or write down the uncertainty.** A flagged assumption is cheap; a silent wrong
assumption propagates into the thesis.

Specifically, stop and ask before: changing the DQ definition, changing data splits,
adding a dependency, changing a hypothesis threshold, or anything that would alter a number
already written into `CONTEXT.md`.

If you discover something that contradicts `CONTEXT.md` — a measurement, a paper, a bug —
**say so plainly and update the document**. The research record is more valuable than
internal consistency.
