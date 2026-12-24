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
│   │   └── decision_quality.py  # Q and DQ over the full menu
│   ├── evaluation/         # component metrics, meta-metrics, validation
│   │   ├── metrics.py      #   Brier, ECE, calibration, paired match-level bootstrap
│   │   ├── degradation.py  #   E5: performance vs how much the camera saw
│   │   ├── attention.py    #   does the VCSE look at the players it claims to?
│   │   ├── meta_metrics.py #   Franks battery: discrimination, stability, independence
│   │   ├── error_analysis.py  # stratified DQ; the positional failure-mode detector
│   │   ├── ablations.py    #   the §13.4 grid over the DQ definition
│   │   ├── leakage.py      #   split-design and freeze-frame ablations
│   │   └── cross_domain.py #   RQ4 with the visibility confound controlled
│   ├── viz/                # thesis figures
│   │   ├── palette.py      #   the validated colour palette, single light mode
│   │   └── figures.py      #   seven figures, each from a saved report
│   └── gui/                # demonstration interface — a view, never a model
│       ├── loading.py      #   readers; a missing artefact is reported, not faked
│       ├── caching.py      #   the Streamlit cache layer, kept separate to stay testable
│       ├── components.py   #   charts and the pitch view
│       └── inference.py    #   live VCSE scoring — the only model call in the GUI
│
├── app/                    # Streamlit pages — thin, like scripts/
│   ├── Overview.py
│   └── pages/              #   Data · Models · Decision Explorer · Evaluation · Ablations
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
**demonstration GUI** (stage 8) which is a *view* over those files — it fits nothing and
duplicates no modelling. It is an optional extra, and the pipeline runs fully without it.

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

The first writes the candidate table — one row per *(decision, candidate)*, 13.9M rows,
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

### 8. The demonstration GUI (optional)

```bash
uv sync --extra gui
```

```bash
uv run streamlit run app/Overview.py
```

Opens on <http://localhost:8501>. Seven pages — Overview, Data, Models, Decision Explorer,
Evaluation, Ablations, 3D Match — reading the same reports every other stage wrote.

It runs against whatever exists: a stage that has not been built is reported as missing,
with the command that builds it, rather than filled with a plausible number. The one place
it touches a model is the Decision Explorer's **live inference**, which loads the trained
VCSE checkpoint and scores a chosen decision's pass options on CPU — that needs the `deep`
extra and `scripts/train_set_models.py` to have run.

Three things the GUI deliberately does **not** show, despite being dashboard staples:
accuracy, a confusion matrix, and F1. 84.8% of passes complete, so all three flatter a
model that has learned nothing; the project reports Brier, ECE and calibration curves
instead, and the Models page says so on the page.

### 9. The 3D match viewer (optional)

Replays a real match in 3D from the DFL/IDSSE tracking data: 22 articulated player models
at their recorded positions, in the kit colours and shirt numbers the provider recorded,
with the ball at its recorded height.

```bash
uv run python scripts/build_tracking.py --list
```

```bash
uv run python scripts/build_tracking.py --match J03WPY
```

About 20 s and 39 MB per match (all seven: ~2 min, 261 MB, gitignored). Then open the
**3D Match** page in the GUI.

The source XML in `data/external/dfl-idsse` is read-only and never modified. The build
transposes it from FrameSet-major (every frame of one player, then the next) into a
frame-sorted columnar store the viewer can window into.

| What is on screen | Where it comes from |
|---|---|
| Player positions, ball position **and height** | DFL positions file, 25 Hz, unmodified |
| Shirt numbers, names, positions | DFL match metadata |
| Kit shirt and shorts colours | DFL match metadata (`PlayerShirtMainColor`) |
| Sock colour | **derived** — the provider does not record it; takes the shirt colour |
| Player facing | **derived** — from the position series (see below) |
| Pass actually played | DFL event feed, drawn between both players' tracked positions |
| Teammates available | geometry over tracked positions — *not* a scored candidate menu |
| Decision quality (`DQ`) | **not shown here**, and the page says why |

That last row is the important one. The models are fitted and validated on StatsBomb 360
freeze frames; scoring DFL tracking frames instead is the open cross-domain question
(objective O7), not a free extension. Real `DQ` output lives on the Decision Explorer page.

Two provider fields are deliberately unused. `S` is speed and was verified to be **km/h**
(its median ratio to a finite difference of the provider's own positions is 3.611 over a
full half). `D` is **not** a heading — 55% of its values exceed 2π — and its meaning is
undocumented, so player facing is derived from positions instead and flagged as derived in
every match's `meta.json`.

Rendering is Three.js r169 (MIT, vendored under
`src/beyond_the_result/gui/pitch3d/frontend/vendor/`) inside a hand-written static
Streamlit component. There is no npm toolchain and no build step. The player models are
built from geometry rather than loaded from a rigged asset, because no licensed,
redistributable footballer model with a customisable kit is in the project; the result is a
stylised figure, not a photoreal one, and `createPlayerModel` is the seam where a licensed
GLB would drop in.

### Where the results go

| Path | Contents |
|---|---|
| `reports/baselines/` | xT surface, pass-success baselines |
| `reports/set_models/` | the ladder, paired comparisons, attention audit |
| `reports/decision_quality/` | `DQ` tables, the Franks battery, error analysis |
| `reports/ablations/` | the §13.4 grid, split-design and feature ablations |
| `reports/cross_domain/` | RQ4, visibility-matched |
| `models/set_models/` | trained checkpoints (gitignored) |
| `reports/figures/` | the seven thesis figures |
| `reports/results_digest.md` | every measurement, with provenance |
| `app/` | the demonstration GUI (thin pages) |
| `src/beyond_the_result/gui/` | its loaders, caching, components and inference |
| `src/beyond_the_result/tracking/` | DFL/Sportec readers and the columnar tracking build |
| `src/beyond_the_result/gui/pitch3d/` | the 3D viewer: payload, context, static frontend |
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
from three separately-validated components over menus averaging 17.14 candidates. Because
the metric has no ground truth, it is validated by the Franks et al. (2016) meta-metric
battery rather than by prediction accuracy:

| Meta-metric | Result | Target | Verdict |
|---|---:|---|---|
| Discrimination (split-half, ≥ 50 actions) | **+0.244** (null −0.019) | r ≥ 0.5 | real but **below target** |
| Independence vs threat-added | +0.094 | low | independent |
| Independence vs raw `Q` | +0.175 | low | independent |
| Independence vs goals + assists / 90 | +0.026 | low | independent |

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
- `DQ`'s split-half reliability is 0.244 against a 0.5 target.

And one that went the project's way: the failure mode the earlier prototype showed —
**defenders and goalkeepers scoring highest because safe play is low-variance** — did not
reproduce. Measured, defensive positions sit *below* attacking ones by 2.2 standard errors.

### Why the battery is the contribution

The ablation over the reference policy is the clearest evidence that reporting all three
meta-metrics *together* is necessary rather than thorough. Scoring `DQ` against
progressively more demanding references raises reliability and destroys independence at the
same time:

| Reference | Discrimination ↑ | r(raw action value) | Verdict |
|---|---:|---:|---|
| **mean** (learned `π_ref`) | 0.244 | **+0.175** | the primary result |
| p75 | 0.430 | −0.296 | drifting |
| **max** (the proposal's original definition) | **0.896** | **−0.908** | measures the *situation*, not the choice |

`max` separates players almost perfectly — because it has become a sign-flipped proxy for
how good the available options were. Selecting a reference on reliability alone, the
obvious choice, would have picked the definition the project exists to argue against. It
also scores **0.000** of played actions as positive, confirming the upward bias that
motivated correcting the proposal in the first place.

### Cross-domain (RQ4)

`DQ` transfers; its components do not. Against the women's cross-domain set, `DQ`'s gap is
indistinguishable from zero (95% CI [−3.8e-05, +7.3e-05]) with reliability 0.246 against
0.244 in-domain — while the pass-success model over-predicts completion by **3.55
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
