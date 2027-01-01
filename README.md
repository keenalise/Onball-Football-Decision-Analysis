# Beyond the Result

**A model for evaluating the decision-making quality of football players**

Final-year research project — BSc (Hons) Artificial Intelligence with Computer Science
Softwarica College of IT & E-commerce / Coventry University · Module ST6000CEM
Prajwal Bhandari (240057) · Thesis due July 2026

> **Status:** The decision-quality metric is defined, validated and ablated. Data pipeline,
> baselines, the set-model ladder (padded MLP, Deep Sets, VCSE), all three `DQ` components,
> the Franks et al. (2016) meta-metric battery, the §13.4 ablation grid and the
> visibility-matched cross-domain comparison are built, tested and measured. Outstanding:
> the SoccerMap raster comparator, the occlusion benchmark, and the simulator ground truth.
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
│   │   ├── splits.py       #   the leakage guard — match-level, strictly chronological
│   │   ├── build.py        #   candidate table: one row per (decision, candidate)
│   │   ├── player_sets.py  #   player table: one row per decision, the set itself
│   │   └── labels.py       #   outcomes, kept in a separate table from features
│   ├── features/           # feasible action set A(s) + feature extraction
│   ├── models/             # xT, baselines, set encoders, DQ
│   │   ├── tokens.py       #   candidate-relative player tokens (pure NumPy)
│   │   ├── neural.py       #   padded MLP, Deep Sets, VCSE
│   │   ├── dataset.py      #   tensor assembly + the train-only context scaler
│   │   ├── training.py     #   one loop for all three rungs; Brier early stopping
│   │   ├── success.py      #   P(success) per action type; the retain assumption
│   │   ├── selection.py    #   pi_ref, the reference policy
│   │   ├── decision_quality.py  # Q and DQ over the full menu
│   │   └── bundle.py       #   save / restore every fitted part behind DQ
│   ├── evaluation/         # component metrics, meta-metrics, validation
│   │   ├── metrics.py      #   Brier, ECE, calibration, paired match-level bootstrap
│   │   ├── degradation.py  #   E5: performance vs how much the camera saw
│   │   ├── attention.py    #   does the VCSE look at the players it claims to?
│   │   ├── meta_metrics.py #   Franks battery: discrimination, stability, independence
│   │   ├── error_analysis.py  # stratified DQ; the positional failure-mode detector
│   │   ├── ablations.py    #   the §13.4 grid over the DQ definition
│   │   ├── leakage.py      #   split-design and freeze-frame ablations
│   │   ├── cross_domain.py #   RQ4 with the visibility confound controlled
│   │   └── match_scoring.py  # score one match with the saved models
│   ├── viz/                # thesis figures
│   │   ├── palette.py      #   the validated colour palette, single light mode
│   │   └── figures.py      #   seven figures, each from a saved report
│   └── gui/                # the control panel's logic — never part of the pipeline
│       ├── steps.py        #   the pipeline's steps in plain language
│       ├── jobs.py         #   start, watch and stop one script at a time
│       ├── runner.py       #   the small process that wraps a running script
│       └── charts.py       #   the pitch and the result charts
│
├── app/                    # control panel pages (Streamlit) — thin, like scripts/
│
├── scripts/                # thin CLI wrappers — no logic
├── data/                   # ~15 GB, gitignored, reproducible
│   ├── raw/statsbomb/      #   IMMUTABLE first-party download
│   ├── external/           #   IMMUTABLE third-party datasets
│   ├── interim/            #   scratch, safe to delete
│   ├── processed/          #   analysis-ready Parquet
│   └── metadata/           #   small derived profiles (committed)
│
├── models/                 # trained checkpoints (gitignored)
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

If you have ROS 2 sourced in your shell, note that `pyproject.toml` blocks its seven pytest
plugins by name. ROS puts its own `site-packages` on `PYTHONPATH`, pytest auto-loads every
plugin it finds there, and one of them (`launch_testing`) imports a package that is not in
this venv — which aborts the run before any test is collected. Blocking a plugin that is
not installed does nothing, so the setting is harmless elsewhere.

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
uv run python scripts/profile_data.py && uv run python scripts/measure_data.py
```

### Database

There isn't one, deliberately — see **Technology stack** above.

## Running the project

The research pipeline is batch: each stage reads files and writes files. There is also a
**control panel** (stage 8) that starts these same stages and shows their results — it fits
nothing itself and duplicates no modelling. It is an optional extra, and the pipeline runs fully without it.

Every script takes `--help`, and the expensive ones take a `--limit` / `--limit-matches`
flag so you can smoke-test on a few matches before committing to a full run.

### 0. Environment

```bash
uv sync
```

```bash
uv sync --extra deep
```

The second adds PyTorch, needed only for the set models (stage 4). A GPU is optional —
everything runs on CPU, just slower.

### 1. Data (one-off, ~15 GB)

```bash
uv run python scripts/download_data.py
```

Writes `data/raw/statsbomb/` (4.3 GB). Third-party corpora land in `data/external/`
(11 GB). Both are **immutable** — nothing downstream writes there.

### 2. Measure the corpus (fast, optional)

```bash
uv run python scripts/profile_data.py
```

```bash
uv run python scripts/measure_data.py
```

These regenerate the `[MEASURED]` figures the research documents cite — the 86.4% frame
join rate, the 8.00/11 mean visible opponents, the coverage disparity between men's and
women's matches. Run them if you want to verify a number rather than trust it.

### 3. Derived datasets (one-off, slow)

```bash
uv run python scripts/build_dataset.py
```

```bash
uv run python scripts/build_player_sets.py
```

The first writes the candidate table — one row per *(decision, candidate)*, 13.6M rows,
482 MB. The second writes the player-set table — one row per decision holding the
freeze-frame players themselves, 110 MB. Both are partitioned by split, which makes it
physically awkward to train on an evaluation partition by accident.

### 4. Models

```bash
uv run python scripts/train_baselines.py
```

```bash
uv run python scripts/train_set_models.py
```

Baselines first: xT by value iteration, then the pass-success rungs. Then the set-model
ladder — padded MLP, Deep Sets, VCSE — which takes about six minutes on an RTX 3050 and
leaves checkpoints in `models/set_models/`. The ladder enforces the Tier-2-before-Tier-3
gate: baselines are the thing a neural model has to beat.

Optional follow-ups:

```bash
uv run python scripts/analyse_attention.py
```

```bash
uv run python scripts/compare_checkpoints.py --incumbent models/set_models/vcse.pt --challenger models/set_models_no_self_attention/vcse.pt
```

### 5. The metric (slow — about 25 minutes)

```bash
uv run python scripts/build_decision_quality.py
```

The long one. Fits a success model per action type, fits the reference policy `π_ref` on
7.3M candidates, assembles `Q` and `DQ` over the full menu for three splits, then runs the
Franks battery and the error analysis. Peaks around 6 GB of RAM. Everything after this
stage reads its output, so run it once.

Smoke-test first if you have changed anything upstream:

```bash
uv run python scripts/build_decision_quality.py --limit-matches 8 --selection-epochs 2
```

A default run also saves every fitted part of `DQ` to `models/decision_quality/`. To fit
and save the models without rescoring or touching any report:

```bash
uv run python scripts/build_decision_quality.py --fit-only
```

Ablations and smoke tests never overwrite the saved models; pass `--models-dir` to keep
theirs somewhere else.

#### Score one match (seconds)

```bash
uv run python scripts/score_match.py --match-id 3930158
```

This uses the saved models, so nothing is refitted. For a match outside the corpus, pass
StatsBomb-format files instead; the 360 file is required:

```bash
uv run python scripts/score_match.py --events my_match.json --frames my_match_360.json
```

It writes `<match>_decisions.csv` (one row per played action) and `<match>_options.parquet`
(every option considered) to `reports/match_scores/`, and says whether the models saw the
match during fitting. **Do not rate players from it:** one match has far too few decisions.

The bundle is a pickle, so only load one you built yourself. It refuses to load under a
different scikit-learn version or feature list; refit with `--fit-only`.

### 6. Ablations and cross-domain (fast)

```bash
uv run python scripts/run_ablations.py
```

```bash
uv run python scripts/run_cross_domain.py
```

```bash
uv run python scripts/run_component_ablations.py
```

The first two read stage 5's Parquet tables and need no refitting, so they return in
seconds to minutes. The third refits the pass-success model under different split designs
and feature sets, so it takes a few minutes.

### 7. Figures and the results digest (seconds)

```bash
uv run python scripts/make_figures.py --format pdf
```

```bash
uv run python scripts/make_results_digest.py
```

Seven figures into `reports/figures/`, and `reports/results_digest.md` — every headline
number re-extracted **from the saved JSON** with the file it came from. The digest exists
because figures quoted by hand can be mistyped; regenerating them from source makes any
claim in the write-up checkable in one step. Both read saved reports only, so a missing
input skips one figure rather than failing the run.

### 8. The control panel (optional)

```bash
uv sync --extra gui --extra deep
```

```bash
uv run streamlit run app/control_panel.py
```

Opens on <http://localhost:8501>, on this computer only. It is written for someone who has
not read the code.

| Page | What it is for |
|---|---|
| Home | Every step in plain language, what is done, and what to do next |
| Run steps | Start a step, watch its log and learning curve, stop it |
| Explore a match | See whether each choice was good and whether it worked, a better option, and a short video of both. Also lists possible tactical fouls |
| Results | The main findings, read from the saved reports |

The panel starts the same scripts listed above, one at a time, and asks before replacing
saved results. A step keeps running if the browser is closed. Logs are kept in
`data/interim/control_panel/`. The panel itself fits nothing, and a missing result is shown
as missing.

**Choice and result are separate.** A failed pass can be a good choice and a completed one a poor
choice. Better options are limited to things typical players do at least 10% of the time in that
situation, and are estimates: nobody can observe what would have happened. Tactical fouls are not
labelled in the data, so they are found by a simple rule and shown as *possible*; the models cannot
suggest an alternative to a foul. In the videos only the ball and its carrier move, because the data
holds player positions at one instant. Videos are MP4 when `ffmpeg` is installed, otherwise GIF.

`uv run python scripts/check_suggestions.py` measures both against real outcomes and writes
`reports/suggestions/suggestion_check.json`.

The 3D match viewer that was part of the previous GUI has been removed. The tracking data it
used can still be built with `scripts/build_tracking.py` (about 20 s and 39 MB per match).

### Where the results go

| Path | Contents |
|---|---|
| `reports/baselines/` | xT surface, pass-success baselines |
| `reports/set_models/` | the ladder, paired comparisons, attention audit |
| `reports/decision_quality/` | `DQ` tables, the Franks battery, error analysis |
| `reports/ablations/` | the §13.4 grid, split-design and feature ablations |
| `reports/cross_domain/` | RQ4, visibility-matched |
| `models/set_models/` | trained checkpoints (gitignored) |
| `models/decision_quality/` | the fitted models behind `DQ`, plus `manifest.json` (gitignored) |
| `reports/match_scores/` | per-match scores from `score_match.py` (gitignored: names players) |
| `reports/figures/` | the seven thesis figures |
| `reports/results_digest.md` | every measurement, with provenance |
| `app/` | the control panel pages |
| `src/beyond_the_result/gui/` | its steps, job control and charts |
| `src/beyond_the_result/tracking/` | DFL/Sportec readers and the columnar tracking build |
| `data/processed/tracking/` | built tracking stores, one directory per match (gitignored) |

### Known rough edge

`--limit` on `train_baselines.py` limits only the xT fit; the pass tables always load the
full split. It is there for quick xT iteration, not for a fast end-to-end run.

### Current results

Brier is the primary metric throughout: calibration matters more than ranking, because a
miscalibrated success model corrupts every downstream action value (see
[CONTEXT.md](CONTEXT.md) §13). Accuracy is deliberately never reported — predicting
"complete" for every pass scores 85% and is worthless.

**Pass success, test (in-domain).** All models are fitted and scored on the same 194,042
training / 46,202 test passes — the decisions that actually have a 360 freeze frame, since
a set encoder cannot encode an empty set:

| Model | Brier ↓ | AUC ↑ | ECE ↓ |
|---|---:|---:|---:|
| Base rate | 0.13172 | 0.500 | 0.0041 |
| Logistic regression | 0.09205 | 0.890 | 0.0300 |
| Gradient boosting | 0.08463 | 0.905 | 0.0091 |
| Padded MLP | 0.08746 | 0.894 | 0.0090 |
| Deep Sets | 0.08242 | 0.911 | 0.0121 |
| **VCSE** | **0.08128** | **0.913** | 0.0101 |

Each rung is compared to the one below it with a **paired, match-level bootstrap**, because
two aggregate numbers are not evidence. Every interval is clear of zero: the padded MLP
*loses* to gradient boosting despite seeing the same raw players, Deep Sets beats it by
ΔBrier −0.0052, and the VCSE beats Deep Sets by −0.0012. The padded MLP's loss is what
makes the gain attributable to permutation invariance rather than to having the players.

Expected Threat converges in 73 iterations over 427,582 actions, with zone values from
0.003 (own goal line) to 0.313 (penalty area).

**The decision-quality metric itself.** `DQ(s,a) = Q(s,a) − E_{π_ref}[Q(s,a′)]`, assembled
from three separately-validated components over menus averaging 16.9 candidates. Because
the metric has no ground truth, it is validated by the Franks et al. (2016) meta-metric
battery rather than by prediction accuracy:

| Meta-metric | Result | Target | Verdict |
|---|---:|---|---|
| Discrimination (split-half, ≥ 50 actions) | **+0.247** (null −0.017) | r ≥ 0.5 | real but **below target** |
| Independence vs threat-added | +0.090 | low | independent |
| Independence vs raw `Q` | +0.164 | low | independent |
| Independence vs goals + assists / 90 | +0.013 | low | independent |

`DQ` measures a real, player-specific property — it clearly exceeds its permutation null —
and it is **not** a restatement of xT, of its own action value, or of realised output, which
is the project's central claim (H2). It is also **weaker than the 0.5 reliability target**,
and that is reported rather than tuned away: the low variance is forced by the definition,
since the reference expectation is taken under a policy fitted to predict the very action
being scored.

**Results that cut against the project's own hypotheses**, recorded rather than buried:

- The visibility-degradation curve is **U-shaped, not monotonic**, and in the
  least-visible band the set models' advantage over gradient boosting is **not**
  statistically established. The experiment that can settle it is artificial occlusion of
  full tracking data, where the situation is held fixed.
- The VCSE's cross-attention is **not** interpretable as "which defender might intercept" —
  unless the self-attention blocks are removed, after which it correlates −0.84 with
  distance to the passing lane, at a measured cost of ΔBrier 0.0008.
- `DQ`'s split-half reliability is 0.247 against a 0.5 target.

And one that went the project's way: the failure mode the earlier prototype showed —
**defenders and goalkeepers scoring highest because safe play is low-variance** — did not
reproduce. Measured, defensive positions sit *below* attacking ones by 2.1 standard errors.

### Why the battery is the contribution

The ablation over the reference policy is the clearest evidence that reporting all three
meta-metrics *together* is necessary rather than thorough. Scoring `DQ` against
progressively more demanding references raises reliability and destroys independence at the
same time:

| Reference | Discrimination ↑ | r(raw action value) | Verdict |
|---|---:|---:|---|
| **mean** (learned `π_ref`) | 0.247 | **+0.164** | the primary result |
| p75 | 0.435 | −0.331 | drifting |
| **max** (the proposal's original definition) | **0.894** | **−0.910** | measures the *situation*, not the choice |

`max` separates players almost perfectly — because it has become a sign-flipped proxy for
how good the available options were. Selecting a reference on reliability alone, the
obvious choice, would have picked the definition the project exists to argue against. It
also scores **0.000** of played actions as positive, confirming the upward bias that
motivated correcting the proposal in the first place.

### Cross-domain (RQ4)

`DQ` transfers; its components do not. Against the women's cross-domain set, `DQ`'s gap is
indistinguishable from zero (95% CI [−2.5e-05, +8.8e-05]) with reliability 0.229 against
0.247 in-domain — while the pass-success model over-predicts completion by **3.55
percentage points**. `DQ` survives because it is a contrast taken *within* one decision, so
an additive domain bias shifts the reference and the played action together and cancels.

Visibility matching makes the component gap **worse** (−3.55pp → −4.80pp): it grows with
coverage, from −0.48pp where 0–4 opponents are visible to −7.23pp where 9–11 are. So the
failure is not that the camera sees less of women's football — it is that what the model
learned to do with visible-opponent information does not generalise. Reading the raw gap as
lower decision quality in women's football would have been precisely the harm
[CONTEXT.md](CONTEXT.md) §18.3 warns about.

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
