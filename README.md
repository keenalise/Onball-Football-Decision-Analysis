# Beyond the Result

**A model for evaluating the decision-making quality of football players**

Final-year research project — BSc (Hons) Artificial Intelligence with Computer Science
Softwarica College of IT & E-commerce / Coventry University · Module ST6000CEM
Prajwal Bhandari (240057) · Thesis due July 2026

> **Status:** research and foundation complete; no modelling code written yet.
> See [PROGRESS.md](PROGRESS.md).

---

## Overview

Football analytics judges players mostly by what happened *after* their actions. A pass
that leads to a goal is recorded as a good pass; a near-identical pass that is intercepted
is recorded as a mistake. The difference is often a defender's reaction time or the bounce
of the ball — not the quality of the player's thinking.

This project builds and rigorously validates a **decision-quality (DQ) metric**: a score
for an on-ball action reflecting how good the *choice* was, given the situation the player
faced, independently of how it turned out. It reconstructs the realistic options available
at the moment of the decision, values each on a common scale, and scores the chosen action
against that distribution.

## Design and development aim

**Aim.** To design, build and rigorously validate a model that evaluates the quality of a
footballer's in-game decisions by comparing the value of the action they took against the
values of the realistic alternatives available at that same moment — producing a score that
reflects the *choice* rather than the *result*.

The system is designed around three deliberate commitments:

- **Alternative-aware by construction.** The pipeline reconstructs a feasible action set
  `𝒜(s)` at every on-ball moment and values each option on one common scale, so the chosen
  action is always scored in context rather than in isolation.
- **Validation-first.** Because the target quantity is unobservable, the design treats
  *evidence that the metric means anything* as a first-class deliverable, not an afterthought
  — hence separate evaluation paths for meta-metrics, simulator ground truth and an
  occlusion benchmark.
- **Honest about its data.** Partial observability is measured and carried through the
  system as a covariate rather than assumed away.

### Development objectives

1. Build a reproducible pipeline from raw StatsBomb event + 360 data to SPADL actions with
   freeze-frame context.
2. Benchmark published baselines — realised outcome, xT, VAEP.
3. Estimate selection, success and value models across the **full action menu**
   (pass / shoot / carry / retain), not passes alone.
4. Define DQ with a **distributional** reference policy.
5. Validate with the Franks et al. (2016) meta-metric battery.
6. Validate the counterfactual estimator against **observable ground truth** in simulation.
7. Quantify what **partial observability** costs, against full 25 Hz tracking.
8. Test cross-domain generalisation: men ↔ women, tournament ↔ league.

Full research design: **[CONTEXT.md](CONTEXT.md)**.

## Problem statement

Possession-value models (xT, VAEP, EPV) improved on raw outcome statistics, but they share
a structural property with what they replaced: **they value the action that was played,
without reference to the actions that were available.** They estimate a function of the
realised transition `V(s′) − V(s)`, not the action-value function `Q(s,a)` over the
feasible set `𝒜(s)`. Without `Q` over `𝒜(s)`, "was this the right choice?" cannot be posed.

The deeper problem, and the one this thesis treats as central: **decision quality has no
ground truth.** You never observe what would have happened. So the metric cannot be
validated by accuracy against a label. *Designing a credible validation strategy for an
unobservable quantity is the research problem here.*

## Key features

- **Counterfactual action valuation** over the full action menu, from partially-observed
  freeze frames.
- **Validation without ground truth** — meta-metrics, simulator ground truth, and an
  occlusion benchmark. This is the thesis's primary contribution.
- **Measured, not assumed, data quality.** Every figure in the documentation is computed
  from files on disk by a committed script, or cited to a primary source.
- **Reproducible by construction** — `uv.lock` pins the environment; one script
  regenerates the 4.6 GB primary corpus.

## Technology stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12 | Ecosystem |
| Environment | **uv** + `pyproject.toml` + `uv.lock` | Exact, fast, reproducible resolution |
| Data | pandas, NumPy, **PyArrow/Parquet** | 718k actions × many candidates each is too big for CSV |
| Football | **`socceraction`** (SPADL + VAEP), **`kloppy`**, `mplsoccer` | Published libraries — don't reimplement |
| Modelling | scikit-learn, **XGBoost**, SciPy, statsmodels | State of the art for tabular data at this scale; CPU-feasible |
| Interpretability | **SHAP** | An explicit project goal |
| Tracking | **MLflow** | Many model × split × ablation combinations |
| Quality | pytest, ruff, mypy | Leakage controls must be *tested*, not assumed |
| Optional | PyTorch (`--extra deep`), `gfootball` (`--extra sim`) | Tier 3 comparator; Tier 4 validation |

**No database, no backend, no frontend** — and that is deliberate. Processed data is
Parquet on disk; a server would add operational complexity with no analytical benefit for a
single-user batch workload. If ad-hoc SQL is ever needed, the answer is DuckDB over the
Parquet files in place. See [CONTEXT.md](CONTEXT.md) §22.

## Architecture

```
Acquisition → Storage → Preprocessing → Modelling → Evaluation → Outputs
```

- **Acquisition** — idempotent, logged downloads; failures recorded.
- **Storage** — `raw/` and `external/` immutable; `interim/` scratch; `processed/` Parquet.
- **Preprocessing** — SPADL conversion, 360 frame join, **feasible action set construction**
  (this is the research; isolated so its choices can be ablated).
- **Modelling** — three independent estimators (selection, success, value) composed into
  `Q̂(s,a)`, then `DQ(s,a) = Q̂(s,a) − E_{a′∼π_ref}[Q̂(s,a′)]`.
- **Evaluation** — component metrics, meta-metrics, simulator ground truth, occlusion
  benchmark, cross-domain tests.

Full Mermaid diagram and component responsibilities: [CONTEXT.md](CONTEXT.md) §14.

## Folder structure

```text
beyond-the-result/
├── CONTEXT.md              # research source of truth — read this first
├── AGENTS.md               # rules for AI agents and contributors
├── PROGRESS.md             # task log, status, next steps
├── pyproject.toml          # dependencies + tooling (uv-managed)
├── uv.lock                 # pinned, reproducible resolution
├── .env.example            # every environment variable, documented
│
├── src/beyond_the_result/  # all reusable logic
│   ├── config.py           # paths + settings — the ONLY module that knows the layout
│   ├── data/               # ingestion: StatsBomb, DFL, Wyscout, Impect; SPADL
│   ├── features/           # feasible action set A(s) + feature extraction
│   ├── models/             # xT, xG, selection / success / value, DQ
│   ├── evaluation/         # component metrics, meta-metrics, validation
│   └── viz/                # pitch plots
│
├── scripts/                # thin CLI wrappers — no logic
├── data/                   # ~15 GB, gitignored, reproducible
│   ├── raw/statsbomb/      #   IMMUTABLE first-party download
│   ├── external/           #   IMMUTABLE third-party datasets
│   ├── interim/            #   scratch, safe to delete
│   ├── processed/          #   analysis-ready Parquet
│   └── metadata/           #   small derived profiles (committed)
│
├── docs/
│   ├── datasets/dataset_metadata.md    # inventory, licences, measured limitations
│   └── research/           # literature review, dataset analysis, methodology, …
│
├── configs/                # experiment configuration
├── notebooks/              # exploration only — never the pipeline
├── reports/figures/        # generated figures
└── tests/                  # pytest
```

## Prerequisites

- **Linux or macOS** (developed on Linux 6.17)
- **Python 3.12** — uv will fetch it if absent
- **~20 GB free disk** (15 GB datasets + environment)
- **16 GB RAM** comfortable. **No GPU needed** for the core work (Tiers 0–2)
- `git`, `curl`

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, from the project root:

```bash
uv sync
```

That creates `.venv/`, installs all pinned dependencies plus dev tools, and installs the
project itself in editable mode. Verify:

```bash
uv run pytest
```

Optional extras, only when needed:

```bash
uv sync --extra deep --extra notebooks
```

## Environment variables

**Every variable is optional** — the project runs correctly with no `.env` file. Copy the
template only if you need to override a default:

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
|---|---|---|
| `BTR_DATA_DIR` | `<repo>/data` | Relocate the 15 GB corpus to another disk without moving the repo |
| `BTR_MODELS_DIR` | `<repo>/models` | Where model artefacts are written |
| `BTR_RANDOM_SEED` | `42` | Global seed. **Changing it changes published numbers** — record it in PROGRESS.md |
| `BTR_N_JOBS` | `8` | Parallel workers for downloads and dataframe work |
| `BTR_LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `MLFLOW_TRACKING_URI` | `file://<repo>/mlruns` | MLflow backend; local directory, no server |
| `MLFLOW_EXPERIMENT_NAME` | `beyond-the-result` | Run grouping |
| `BTR_STATSBOMB_BASE_URL` | StatsBomb `master` | Point at a mirror or pinned commit |
| `HF_TOKEN` | — | Only for gated Hugging Face datasets (e.g. SoccerTrack v2) |

`.env` is gitignored. Never commit it.

## Datasets

Six public datasets, ~15 GB, all measured from disk rather than quoted:

| Dataset | Scale | Role | Licence |
|---|---|---|---|
| **StatsBomb Open Data (360)** | **425 matches · 718,275 framed on-ball actions** · 4.3 GB | **Primary** | StatsBomb OD — attribution + logo required |
| DFL / IDSSE | 7 matches · 25 Hz full tracking + synced events | Partial-observability benchmark | CC-BY 4.0 |
| Wyscout / Pappalardo | 1,941 matches · 3,251,294 events | External validity | CC-BY 4.0 |
| Impect Open Data | 306 matches · 939,200 events (Bundesliga 23/24) | Cross-provider + third-party `pxT` | Custom — credit + logo |
| SkillCorner | 20 matches broadcast tracking + body pose | Robustness | MIT |
| Metrica | 3 matches tracking + events | Pipeline dev | Acknowledge source |

Per-dataset provenance, measured contents, limitations and licence obligations:
**[docs/datasets/dataset_metadata.md](docs/datasets/dataset_metadata.md)**.
Everything screened — acquired *and* rejected:
[docs/research/dataset_discovery_catalogue.md](docs/research/dataset_discovery_catalogue.md).

### Setting up the data

If `data/` is already populated, **do nothing** — the fetch script is idempotent but there
is no need to run it. On a fresh clone:

```bash
uv run python scripts/fetch_statsbomb_360.py
```

This downloads only the 426 matches carrying 360 freeze frames (~4.6 GB, 1,278 files) and
writes a `match_inventory.json`. It skips files already present and records any failures.
The five external datasets are not scripted — acquire them from the links in the inventory.

Regenerate the measured tables that appear throughout the documentation:

```bash
uv run python scripts/profile_datasets.py && uv run python scripts/measure_visibility.py
```

### Database

There isn't one, deliberately — see **Technology stack** above.

## Running the project

There is **no application to run**. This is a research pipeline; modelling code has not
been written yet (see [PROGRESS.md](PROGRESS.md)). What works today:

```bash
uv run pytest
```

```bash
uv run python scripts/profile_datasets.py
```

```bash
uv run python scripts/measure_visibility.py
```

```bash
uv run mlflow ui --backend-store-uri ./mlruns
```

## Development workflow

1. **Read [AGENTS.md](AGENTS.md) first.** It encodes the hard rules — immutable raw data,
   no hard-coded paths, no leakage, no fabricated numbers.
2. Check [PROGRESS.md](PROGRESS.md) for current status and the next task.
3. Work in `src/`; keep `scripts/` thin and notebooks exploratory.
4. Before committing:

```bash
uv run ruff check . && uv run ruff format . && uv run mypy src && uv run pytest
```

5. **Update the docs as part of the change, not afterwards** — `PROGRESS.md` every
   session, `CONTEXT.md` (with a §25 change-log entry) for any research or architectural
   decision, `AGENTS.md` when a new rule emerges.

Adding a dependency requires a justification in
[docs/research/model_comparison.md](docs/research/model_comparison.md), an edit to
`pyproject.toml`, and `uv sync` so `uv.lock` stays authoritative. Never `pip install` into
the venv directly.

## Attribution

Contains **StatsBomb Open Data**, used under the StatsBomb Open Data Licence — attribution
and logo required in published output. Also uses **Impect Open Data** (credit + logo
required), and data from **Bassek et al. (2025)** and **Pappalardo et al. (2019)**, both
CC-BY 4.0, and **SkillCorner** open data (MIT). Full citations and obligations in
[docs/datasets/dataset_metadata.md](docs/datasets/dataset_metadata.md).

## Licence

Code: MIT. Data: governed by each dataset's own licence as listed above.
