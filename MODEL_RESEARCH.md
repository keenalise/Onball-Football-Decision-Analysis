# MODEL_RESEARCH.md

**Neural Network Architecture Research for Counterfactual Decision-Quality Evaluation in Football**

| | |
|---|---|
| **Project** | Beyond the Result — Evaluating the Decision-Making Quality of Football Players |
| **Author** | Prajwal Bhandari (240057), BSc (Hons) AI with Computer Science |
| **Institution** | Softwarica College / Coventry University · ST6000CEM |
| **Document** | v1.0 — 9 December 2026 |
| **Status** | Research and analysis only. **No models implemented, trained or benchmarked.** |

> **Evidence conventions used throughout.**
> `[MEASURED]` — computed in this session from the files in `data/`, by code that is reproducible.
> `[PUBLISHED]` — stated in a cited paper or official documentation.
> `[HYPOTHESIS]` — a reasoned expectation that **must be tested experimentally**; not a claim.
>
> No performance number is claimed for any architecture on this data, because none has been run.

---

## Table of contents

1. [Project Overview and Research Objectives](#1-project-overview-and-research-objectives)
2. [Documentation Review](#2-documentation-review)
3. [Dataset Inventory and Structure](#3-dataset-inventory-and-structure)
4. [Detailed Dataset Analysis](#4-detailed-dataset-analysis)
5. [Data Quality and Limitations](#5-data-quality-and-limitations)
6. [Dataset Suitability for Neural Network Modelling](#6-dataset-suitability-for-neural-network-modelling)
7. [Required Preprocessing and Data Transformations](#7-required-preprocessing-and-data-transformations)
8. [Candidate Neural Network Architectures](#8-candidate-neural-network-architectures)
9. [Advanced and Hybrid Model Possibilities](#9-advanced-and-hybrid-model-possibilities)
10. [Comparative Model Evaluation](#10-comparative-model-evaluation)
11. [Recommended Research Direction](#11-recommended-research-direction)
12. [Proposed Experimental Methodology](#12-proposed-experimental-methodology)
13. [Evaluation Metrics and Validation Strategy](#13-evaluation-metrics-and-validation-strategy)
14. [Implementation Feasibility and Computational Requirements](#14-implementation-feasibility-and-computational-requirements)
15. [Research Challenges, Risks, and Limitations](#15-research-challenges-risks-and-limitations)
16. [Expected Research Contribution](#16-expected-research-contribution)
17. [Final Recommendations and Next Steps](#17-final-recommendations-and-next-steps)
18. [References and Supporting Research](#18-references-and-supporting-research)

---

## 1. Project Overview and Research Objectives

### 1.1 The problem

Football analytics evaluates players largely by what happened **after** their actions. A pass
that leads to a goal is recorded as a good pass; a near-identical pass that is intercepted is
recorded as a mistake. The difference is often a defender's reaction time or the bounce of
the ball, not the quality of the player's thinking.

Formally, existing possession-value models (xT, VAEP, EPV) estimate a function of the
**realised transition**, `V(s′) − V(s)`. They do not estimate the **action-value function**

> `Q(s, a) = E[V(s′) | s, a]` over the feasible action set `𝒜(s)`.

Without `Q` over `𝒜(s)`, the question *"was this the right choice?"* cannot even be posed.

### 1.2 The decision-quality metric

The project defines, for a state `s` and chosen action `a`:

> **`DQ(s, a) = Q̂(s, a) − E_{a′ ∼ π_ref(·|s)}[Q̂(s, a′)]`**

where `π_ref` is a **reference policy** — what a typical player would do in state `s`.
`Q̂` decomposes into three separately-estimable quantities:

> **`Q̂(s, a) = P(success | s, a) · V(s′_success) + (1 − P(success | s, a)) · V(s′_failure)`**

This decomposition is not cosmetic. It exists because **each component can be validated
against observable labels**, whereas `DQ` itself cannot — see §1.4.

### 1.3 Research questions (from `CONTEXT.md` §5)

| | Question | Status after this analysis |
|---|---|---|
| **RQ1** | Can an action-value function estimated from partially-observed freeze-frame data rank feasible actions well enough to support a DQ score? | **Supported** by the data; the architecture question is the subject of this document |
| **RQ2** | Is DQ statistically distinguishable from outcome-anchored metrics? | Supported; requires the meta-metric battery |
| **RQ3** | What accuracy is lost by using 360 freeze frames rather than full tracking? | **Supported, and strengthened** — see §6.3; this is where the architecture choice becomes a research contribution |
| **RQ4** | Does the metric transfer across domains (men ↔ women, tournament ↔ league)? | Supported, but **confounded** by a measured coverage disparity (§5.3) |
| **RQ5** | What ethical risks arise from per-player decision scores? | Unchanged; strengthened by §5.3 |

### 1.4 The constraint that governs everything

**`DQ` has no ground truth.** The counterfactual is never observed: you cannot see what would
have happened had the player passed instead of shot. This has three consequences that run
through every section of this document:

1. The metric **cannot be validated by accuracy against a label**. Validation must be
   indirect (meta-metrics), simulated (where counterfactuals *are* observable), or
   comparative (against full tracking).
2. **Calibrated probabilities matter more than ranking accuracy.** `Q̂` is a weighted sum of
   probabilities; a miscalibrated success model corrupts every downstream `DQ` even if its
   ROC-AUC is excellent.
3. **Architecture complexity is only justified if it improves a *validatable* component.**
   A more expressive network that improves nothing measurable is not a contribution.

---

## 2. Documentation Review

Reviewed: `CONTEXT.md` (755 lines), `AGENTS.md`, `PROGRESS.md`, `README.md`,
`docs/research/{literature_review, dataset_analysis, model_comparison, methodology,
dataset_discovery_catalogue}.md`, `docs/datasets/dataset_metadata.md`, and the original
research proposal (*Beyond the Result*, 18 pp., Softwarica/Coventry, ST6000CEM).

### 2.1 What the documentation establishes

| Source | Load-bearing content for this document |
|---|---|
| **Proposal** | Aim: score decisions against realistic alternatives. Motivated by outcome bias (Baron & Hershey, 1988). Proposed xT + VAEP + optional "SoccerMap-inspired spatial network" |
| `CONTEXT.md` §6.2 | The proposal's claimed research gap is **not open** — `un-xPass` (KDD 2023) already builds selection/success/value models on StatsBomb 360 data |
| `CONTEXT.md` §12 | DQ must use a **distributional** reference, not the max — `max` over noisy estimates is upward-biased |
| `CONTEXT.md` §13 | Validation battery: Franks meta-metrics + simulator ground truth + occlusion benchmark |
| `AGENTS.md` §1 | **Tier 3 (deep learning) may not begin before Tier 2 is validated** |
| `AGENTS.md` §2.4 | No post-action features; no player-identity features; splits by match and strictly temporal |
| `AGENTS.md` §3 | "Explicitly rejected: transformer/LLM event models … a single end-to-end 'decision network'" |
| `PROGRESS.md` | Phase 0–1 complete; environment reproducible; no modelling code written |

### 2.2 Two tensions this document must resolve

**Tension 1 — `AGENTS.md` rejects transformers and end-to-end decision networks.**
That rejection is correct *as written*, and it is narrower than it looks. It rejects
**(a)** autoregressive token models over event streams (which answer "what happens next",
a different question), and **(b)** a single monolithic network trained end-to-end on `DQ`
(which is unvalidatable, since `DQ` has no label).

It does **not** rule out attention used as a **permutation-invariant set encoder** inside
one of the three separately-validated components. §8.4 argues that this is in fact the
representation the data demands. **This distinction must be recorded in `CONTEXT.md` §25
before any implementation**, because it narrows a previously-stated rule.

**Tension 2 — the phase gate.** `AGENTS.md` forbids starting Tier 3 before Tier 2 is
validated. Nothing in this document overrides that. Everything proposed here is
*architecture research for when that gate opens*, and §17 keeps the gate intact.

---

## 3. Dataset Inventory and Structure

Six datasets, **15 GB**, all verified present on disk `[MEASURED]`.

| # | Dataset | Format | On disk | Scale | Positions? | Licence |
|---|---|---|---|---|---|---|
| 1 | **StatsBomb Open Data (360)** | JSON | 4.59 GB | **424 matches, 1,578,884 events, 829,843 on-ball actions** | Partial (camera view) | StatsBomb OD — attribution + logo |
| 2 | **DFL / IDSSE** | XML | 2.63 GB | 7 matches, 25 Hz full tracking + events | **Full, with speed** | CC-BY 4.0 |
| 3 | **Wyscout / Pappalardo** | JSON/CSV | 0.97 GB | 1,941 matches, **3,251,294 events** | None | CC-BY 4.0 |
| 4 | **Impect Open Data** | JSON | 3.37 GB | 306 matches, 939,200 events | Aggregate (counts) | Custom — credit + logo |
| 5 | **SkillCorner** | JSON | 3.78 GB | 20 matches broadcast tracking + body pose | Partial | MIT |
| 6 | **Metrica** | CSV/JSON/XML | 0.24 GB | 3 matches tracking + events | Full | Acknowledge source |

All sizes and counts `[MEASURED]` via `scripts/download_data.py` and `scripts/profile_data.py`.

### 3.1 The binding requirement

The feasible action set `𝒜(s)` cannot be constructed without knowing **where the other
players were standing at the instant of the action**. This single requirement determines
the entire data strategy:

- **Only #1 satisfies it at scale.** It is the sole training corpus.
- **#2 satisfies it perfectly but is 7 matches** — a measuring instrument, not a training set.
- **#3 is 4× larger in raw events and is unusable for the core model.** Size ≠ suitability.
- **#4 has defensive *context* but not defensive *geometry*** — `opponents` is an integer
  packing count (range 1–11, mean 9.18) `[MEASURED]`, and `distanceToOpponent` is a banded
  string such as `MORE_THAN_FOUR_METERS`. It cannot support a geometric action menu.

### 3.2 Structure of the primary corpus

```
data/raw/statsbomb/
├── events/<match_id>.json       # nested event objects, ~3,724 per match [MEASURED]
├── three-sixty/<match_id>.json  # [{event_uuid, visible_area, freeze_frame}]
├── lineups/<match_id>.json
├── matches/<comp_id>/<season_id>.json
├── competitions.json
└── match_inventory.json         # authoritative list of what was downloaded
```

A **freeze frame** is a list of player records:

```json
{"teammate": true, "actor": false, "keeper": false, "location": [41.87, 56.86]}
```

Three facts about this structure drive §8:

1. It is a **set**, not a sequence, grid or image — no canonical ordering.
2. It is **variable-length** — 1 to 22 players `[MEASURED]`.
3. It contains **no player identities** for non-actors, which (helpfully) makes the
   identity-leakage rule in `AGENTS.md` §2.4 easy to honour.

### 3.3 Other formats, verified

- **Wyscout** `[MEASURED]`: flat records with 12 keys — `eventId, subEventName, tags,
  playerId, positions, matchId, eventName, teamId, matchPeriod, eventSec, subEventId, id`.
  `positions` holds start/end in **percentage** coordinates. Top events: Pass 328,657,
  Duel 176,688, Shot 8,451 (England alone).
- **DFL** `[MEASURED]`: XML with `PitchSize X=105.00 Y=68.00`, and `<Frame N T X Y D S>` —
  **`S` is speed and `D` is distance, so velocities are available.** This corrects a
  statement in earlier project documents that the project has no velocity data anywhere: it
  has none in the *primary* corpus, but the DFL benchmark does carry it.
- **Impect** `[MEASURED]`: 31 fields including `pxT`, `packingZone`, `pitchPosition`,
  `lane`, `pressure`, `distanceToGoal`.

---

## 4. Detailed Dataset Analysis

All figures in this section are `[MEASURED]` across the full 424-match corpus
(718,274 freeze-framed on-ball actions).

### 4.1 Target variables and class balance

**Action selection** — the reference policy `π_ref`:

| Action | Count | Share |
|---|---:|---:|
| Pass | 446,186 | **53.77%** |
| Carry | 359,432 | **43.31%** |
| Dribble | 13,225 | 1.59% |
| Shot | 11,000 | 1.33% |
| **Total** | **829,843** | 100% |

> **This is a severe imbalance, and it is the *interesting* classes that are rare.** Shots
> and dribbles together are 2.9% of actions. A selection model trained with unweighted
> cross-entropy will learn "predict Pass or Carry" and be nearly useless for the decisions
> that matter most. Class weighting, focal loss (Lin et al., 2017), or per-action-type
> sub-models are required. See §7.4.

**Pass success** — the success model:

| Outcome | Count | Share of passes |
|---|---:|---:|
| Complete | 366,963 | **82.24%** |
| Incomplete | 68,350 | 15.32% |
| Out | 7,213 | 1.62% |
| Unknown | 2,010 | 0.45% |
| Pass Offside | 1,343 | 0.30% |
| Injury Clearance | 307 | 0.07% |

Binary completion at **82.2% / 17.8%** is a mild, entirely workable imbalance.
**Important schema detail:** StatsBomb *omits* the `outcome` field when a pass is completed,
so "no outcome key" means success. Treating missing as missing-data would silently invert
the label — a real trap.

**Shot outcome** — the xG model:

| Outcome | Count | Share |
|---|---:|---:|
| Off Target | 3,328 | 30.25% |
| Blocked | 2,851 | 25.92% |
| Saved | 2,575 | 23.41% |
| **Goal** | **1,292** | **11.75%** |
| Wayward | 610 | 5.55% |
| Post | 251 | 2.28% |
| Saved to Post / Off Target | 93 | 0.85% |

> **1,292 positive examples is the single hardest constraint in this project.** It is ample
> for gradient boosting and **far too few to justify a deep network for xG**. §8.1 and §10
> treat this as settled: xG stays tabular.

### 4.2 The candidate action menu — the central measurement

Every decision's option set is built from the players the camera saw:

| Quantity | mean | sd | min | p05 | p25 | median | p75 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Teammates visible** | **7.68** | 1.79 | 1 | 5 | 6 | 8 | 9 | 10 | 11 |
| **Opponents visible** | **8.00** | 2.22 | 0 | 4 | 7 | 9 | 10 | 11 | 13* |

\* 13 is impossible; see §5.2.

**Interpretation.** The pass-candidate menu is a **variable-size set averaging ~7.7 real
teammates**, plus whatever open-space destinations the design adds. Combined with
shoot / carry / retain, a typical decision has on the order of **10–15 candidates**. Over
718,274 framed actions, a candidate-level training set is therefore in the region of
**7–10 million (state, candidate) rows** `[HYPOTHESIS — depends on the menu design]`.
That is a large dataset by any standard, and it changes the feasibility calculus for
neural approaches considerably.

> **Updated 9 December 2026 from the implemented pipeline.** The first menu
> implementation produced **24.57 candidates per decision** `[MEASURED]` — above this
> estimate, because an unbounded open-space grid contributed candidates the player could
> not realistically reach. Adding a plausible-reach limit (`space_max_distance = 40`
> units ≈ 35 m) brought it to **16.69** `[MEASURED]`, extrapolating to roughly
> **13.9 M rows (~420 MB compressed)** over the full corpus. The completed build
> confirms this: **13,905,590 rows from 818,443 decisions, 482 MB, mean 16.99
> candidates per decision** `[MEASURED, 9 Dec 2026]`.
>
> This matters beyond storage. `DQ` is an expectation over the reference policy, so a
> menu padded with implausible options would inflate every score — the chosen action
> would be beating a crowd of absurd alternatives. The mitigation is twofold: the
> reach limit above, and the fact that `π_ref` is **learned**, so implausible candidates
> receive near-zero weight. **A uniform reference policy would be invalid for this
> reason**, which is an additional argument against the `max` reference already rejected
> in §1.2. `space_max_distance` is an ablation axis.

### 4.3 Sequential structure

| Quantity | n | mean | median | p75 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|
| **Possession length (events)** | 74,592 | 21.17 | 14 | 28 | 64 | 265 |
| **Events per match** | 424 | 3,723.8 | 3,717 | 3,989 | 4,567 | 5,195 |

**74,592 possessions with a mean length of 21 events** is genuinely rich sequential
structure — enough to support recurrent or attention-based sequence models for the *value*
component (§8.5), though not for the per-decision components, which are inherently
instantaneous.

### 4.4 Contextual features available

| Feature | Distribution `[MEASURED]` |
|---|---|
| **Play pattern** | Regular Play 364,907 (44.0%) · Throw-in 187,522 (22.6%) · Free Kick 121,475 (14.6%) · Goal Kick 64,351 (7.8%) · Corner 28,229 (3.4%) · Kick-off 27,628 · Keeper 26,047 · Counter 6,092 · Other 3,592 |
| **Under pressure** | 22.57% of on-ball actions |
| **Pass height** | Ground 325,142 (69.0%) · High 73,009 (15.5%) · Low 48,035 (10.2%) |
| **Position** (top) | L/R Centre Back 179,538 · L/R Back 114,696 · L/R Defensive Midfield 106,700 |
| **Location x** | mean 59.46, sd 27.87, range 0.1–120.5 (pitch is 120 long) |
| **Location y** | mean 39.64, sd 23.46, range 0.1–80.0 (pitch is 80 wide) |
| **Keeper in frame** | 34.27% of frames |
| **Actor in frame** | **100.00%** of frames |

> **Set pieces are 56% of all on-ball actions** (everything except Regular Play). Decision
> dynamics from a throw-in differ fundamentally from open play. `play_pattern` must be a
> conditioning variable, and set-piece actions may warrant separate treatment or exclusion
> from headline results. This is an easy thing to overlook and it would distort every number.

### 4.5 Relationships and predictive signal

| Relationship | Expected signal | Basis |
|---|---|---|
| Opponents in the passing lane → pass success | Strong negative | Geometry; established in pass-success literature (Fernández & Bornn, 2020) |
| Distance / angle to goal → shot success | Strong | The foundation of every xG model |
| Distance to nearest opponent → success | Moderate positive | Pressure proxy |
| Pitch zone → state value | Strong | The basis of xT (Singh, 2019) |
| `under_pressure` → action selection | Moderate | 22.6% base rate gives adequate contrast |
| **Visible-opponent count → *everything*** | **Confounding, not causal** | §5.3 — this is a property of the *camera*, not the football |

The last row is the critical one. Visibility is correlated with pitch region, competition,
and gender. Treated naively it becomes a **shortcut feature**: the model can learn to
predict from how much the camera saw rather than from the football situation.

---

## 5. Data Quality and Limitations

The corpus is, by the standards of open sports data, **exceptionally clean**. The defects
that exist are specific and documented.

### 5.1 Missingness `[MEASURED]`

| Field | Missing | % of relevant rows | Interpretation |
|---|---:|---:|---|
| `freeze_frame` | 111,569 | **13.4% of on-ball actions** | No 360 context. **Not an error** — carry as a covariate; do not drop silently |
| `pass.recipient` | 23,776 | 5.33% of passes | Structurally absent for incomplete passes. **Encodes the outcome — must never be a feature** (`AGENTS.md` §2.4) |
| `location` | **0** | 0% | Every on-ball action has coordinates |
| `pass.end_location` | **0** | 0% | Complete |
| `carry.end_location` | **0** | 0% | Complete |
| `shot.statsbomb_xg` | **0** | 0% | Present for every shot |

**No duplicate event IDs across the entire corpus** — 0 duplicates among the full set of
unique IDs `[MEASURED]`.

### 5.2 Structural anomalies `[MEASURED]`

A full scan of **1,381,466 freeze frames** found **7 frames (0.0005%)** with an impossible
player count: `(opponents, teammates)` = (13,8)×3, (13,9), (12,8), **(16,0)**, **(14,0)**.
Five are in La Liga 2020/21, one in Women's Euro 2025, one in Women's World Cup 2023.

The two frames showing 14 and 16 opponents with **zero** teammates are clearly corrupt
rather than merely odd. At 0.0005% the practical impact is nil, but a validation filter
should reject frames with >11 on either side, and the count should be reported.

**One corrupt file:** `three-sixty/3845506.json` (Women's Euro 2022, England–Sweden) is
malformed in StatsBomb's own repository — whitespace has overwritten part of the JSON, and
re-downloading reproduces identical bytes. Excluded, never repaired.

**One unusable competition:** African Cup of Nations 2023 advertises 360 coverage and ships
**1 frame across 1 match**. Excluded by policy in `beyond_the_result.data.statsbomb`.

### 5.3 Partial observability — the defining limitation

Across all 718,274 framed on-ball actions `[MEASURED]`:

- Mean **8.00 of 11 opponents** visible
- Only **7.0%** of frames show all eleven
- **14.6%** show fewer than six
- **13.4%** of on-ball actions have no frame at all

**And it is not uniform:**

| Group | on-ball actions | framed | mean opponents | <6 visible | all 11 visible |
|---|---:|---:|---:|---:|---:|
| **Male** | 613,068 | 85.8% | **8.33** | 11.3% | 8.2% |
| **Female** | 216,775 | 88.6% | **7.11** | **23.7%** | 3.6% |
| FIFA World Cup 2022 | 125,566 | 87.4% | 7.66 | 18.6% | 4.9% |
| Women's World Cup 2023 | 110,393 | 89.1% | 7.04 | 24.5% | 3.0% |
| UEFA Euro 2020 | 101,385 | 87.2% | 7.78 | 17.1% | 5.9% |

> **Women's matches are systematically less well covered.** A naive cross-domain experiment
> (RQ4) would report "the model generalises worse to women's football" when the true cause is
> **broadcast camera coverage**. Any RQ4 result must either match on visibility or include it
> as a covariate. This is simultaneously a statistical confound and an ethics finding.

### 5.4 Other limitations

| Limitation | Consequence |
|---|---|
| **No velocities in the primary corpus** | Static snapshots. Pitch-control and momentum models cannot be reproduced faithfully. *DFL does have speed, so the cost of this can be measured* |
| **No identities for non-actors** | Cannot model specific opponents — but this helpfully enforces the no-identity rule |
| **Tournament-weighted** | 260 of 424 matches are international tournaments, tactically distinct from league play |
| **Set pieces are 56% of actions** | Must be conditioned on or separated |
| **Single provider** | Results may partly reflect StatsBomb's annotation conventions. Impect provides the cross-check |
| **`visible_area` not yet exploited** | Each frame carries a polygon of what the camera saw. Currently unused; it is the principled way to distinguish "no defender" from "not seen" (§7.3) |

---

## 6. Dataset Suitability for Neural Network Modelling

### 6.1 What the data can realistically support

| Objective | Supported? | Evidence |
|---|---|---|
| Pass success model | ✅ **Strongly** | 446,186 passes, 82/18 balance, zero missing geometry |
| Action selection model (`π_ref`) | ✅ **Yes, with care** | 829,843 actions, but 2.9% in the two interesting classes |
| State-value model `V(s)` | ✅ **Strongly** | 74,592 possessions, 1.58M events; Wyscout adds 3.25M more for component transfer |
| xG model | ⚠️ **Tabular only** | 11,000 shots / **1,292 goals** — too few for a deep net |
| Counterfactual `Q̂` over the menu | ✅ **Feasible**, with a caveat | ~7–10M (state, candidate) rows; the caveat is covariate shift (§15.2) |
| **`DQ` as a supervised target** | ❌ **Impossible** | No label exists. Must be *composed*, never *learned end-to-end* |
| Full-tracking models (pitch control, SoccerMap as published) | ❌ Not on the primary corpus | No velocities; partial visibility |

### 6.2 The structural fact that determines the architecture

> **The decision state is a variable-size, unordered SET of partially-observed players.**

Not a fixed-length vector. Not a sequence. Not an image. Three properties follow:

1. **Permutation invariance.** Teammate #3 and teammate #7 in the JSON array carry no
   meaning. A model that is not permutation-invariant must either learn to ignore ordering
   (wasteful) or will overfit to it (wrong). This is precisely the setting Deep Sets
   (Zaheer et al., 2017) and Set Transformer (Lee et al., 2019) were designed for, both of
   which are proven universal approximators of permutation-invariant functions `[PUBLISHED]`.
2. **Variable cardinality.** 1 to 22 players; mean 15.68. Padding to a fixed 22 and masking
   is workable but wasteful; set and graph encoders handle it natively.
3. **Relational structure.** What matters is not absolute positions but **relations** —
   who is in the passing lane, who is nearest, who is behind the defensive line. Relational
   inductive bias is exactly the argument for graph networks (Battaglia et al., 2018)
   `[PUBLISHED]`.

### 6.3 Why this matters more than it first appears — the raster problem

The proposal's suggested approach, and the published state of the art (SoccerMap,
Fernández & Bornn, 2020), **rasterises the pitch into a multi-channel image and applies a
fully-convolutional network**. On full tracking data that is an excellent choice.

**On this corpus it has a specific, measurable flaw.** With a mean of 8.00 of 11 opponents
visible, a raster cannot distinguish:

- *"there is no defender in this region"* (genuine free space — pass is safe), from
- *"the camera did not see this region"* (unknown — pass may be suicidal).

Both become zeros in the same channel. The CNN is given a confidently wrong input in
**93% of frames** (those not showing all eleven opponents) `[MEASURED]`.

A **set or graph representation does not have this failure mode**: an unseen player is
simply an absent node, and the model can be given the `visible_area` polygon plus a
visibility count as explicit uncertainty inputs.

> This is the strongest architectural argument available to this project, it follows
> directly from a measurement rather than from fashion, and — critically — **it is testable**:
> the DFL benchmark provides full tracking on which both representations can be compared
> under matched artificial occlusion (§12.3). `[HYPOTHESIS — must be tested]`

---

## 7. Required Preprocessing and Data Transformations

### 7.1 Pipeline

1. **Ingest** raw JSON verbatim (`data/raw/` is immutable).
2. **SPADL conversion** via `socceraction` for provider independence and VAEP comparability.
3. **Join 360 frames** on `event_uuid` — 86.6% join rate `[MEASURED]`.
4. **Construct `𝒜(s)`**: visible teammates as pass targets; a coarse grid of open-space
   destinations; shoot; carry destinations within a reachable radius; retain.
5. **Feature extraction** per `(state, candidate)`.
6. **Persist** to Parquet in `data/processed/`, partitioned by competition-season.

### 7.2 Representations, per architecture family

| Family | Representation | Shape |
|---|---|---|
| Tabular (GBM / MLP) | Hand-engineered vector per `(state, candidate)` | `[n_candidates, d≈40]` |
| **Set encoder** | Per-player tokens + candidate query | `[n_players ≤ 22, d_player]` + `[n_candidates, d_cand]` |
| **Graph (GNN)** | Nodes = players, edges = k-NN or lane-based | `[V ≤ 22, d]`, `[E, d_e]` |
| Raster CNN | Multi-channel pitch grid | `[C, 68, 104]` |
| Sequence | Possession as a token sequence | `[T ≤ 265, d]` |

### 7.3 Specific transformations required

**Coordinate normalisation.** StatsBomb uses a 120×80 pitch; DFL uses 105×68 metres
centred at zero; Wyscout uses percentages. **All must be mapped to a common metric frame**
before any cross-dataset comparison, and the direction of play normalised so the attacking
goal is always the same end.

**Relative geometry, not absolute.** For each candidate, derive distance and angle from
actor to target, from target to goal, number of opponents whose perpendicular distance to
the passing lane is below a threshold, distance to nearest opponent at origin and at
destination, and whether the target is beyond the defensive line.

**Explicit uncertainty encoding** — the novel preprocessing step:

- `n_visible_opponents`, `n_visible_teammates` as features
- a boolean *"is this candidate's destination inside `visible_area`?"*
- a per-candidate confidence weight derived from local visibility

This converts the project's central weakness into **model input** rather than silent noise.

**Normalisation.** Standardise continuous features (neural models require it; GBMs do not).
Fit scalers on the **training split only** — fitting on the full corpus is a leakage path.

### 7.4 Handling class imbalance

Shot (1.33%) and Dribble (1.59%) are the rare, interesting classes. Options, in order of
preference:

1. **Class-weighted cross-entropy** — simplest; preserves calibration best.
2. **Focal loss** (Lin et al., 2017) — down-weights easy examples; `[PUBLISHED]` effective
   for extreme imbalance, but **known to degrade calibration**, which matters here.
3. **Hierarchical decomposition** — first `P(shoot | s)`, then `P(target | s, pass)`.
   Arguably the most natural: shooting and passing are different decisions.
4. **Resampling** — least preferred; it distorts the base rates that `π_ref` must represent.

> **Whatever is chosen must be followed by recalibration** (temperature scaling; Guo et al.,
> 2017) and verified on a reliability diagram. Imbalance handling that improves ranking
> while destroying calibration is a net loss for this project.

### 7.5 Leakage controls (non-negotiable, from `AGENTS.md` §2.4)

| Risk | Control |
|---|---|
| Possession autocorrelation | **Split by match, never by action** |
| Temporal leakage | Test matches strictly later than training |
| Outcome leakage | No `pass.outcome`, no `pass.recipient`, no possession aggregates |
| Identity circularity | No player-ID features |
| Scaler leakage | Fit on train split only |
| Candidate-set leakage | The *actual* action must not be distinguishable by construction (e.g. by being the only candidate with a populated field) |

The last is subtle and specific to counterfactual work: if the chosen action's feature
vector is built differently from the unplayed ones, the model trivially identifies it.
**Candidates must be constructed identically, including the one that happened.**

---

## 8. Candidate Neural Network Architectures

### 8.1 Gradient-boosted trees — baseline, not a neural network

Included because the comparison is mandatory. Grinsztajn et al. (NeurIPS 2022) found that
tree-based models **still outperform deep learning on typical tabular data** `[PUBLISHED]`,
and Gorishniy et al. (2021) reach a compatible conclusion. With ~40 engineered features,
this is squarely that regime.

| | |
|---|---|
| **Relevance** | The honest baseline. Also the only sensible choice for xG (1,292 goals) |
| **Input** | `(state, candidate)` feature vector |
| **Training** | From scratch; CPU, minutes |
| **Advantages** | Strong on tabular data; fast; SHAP-interpretable; robust to unscaled features |
| **Limitations** | Cannot exploit set structure; needs manual geometric feature engineering |
| **Cost** | CPU only |
| **Novelty** | None — and that is the point |

### 8.2 Multilayer Perceptron — weak baseline

Fixed-size vector in, probability out. Needed to establish that *any* gain from a set-aware
model comes from the **representation**, not merely from "using a neural network".
Requires padding to 22 players with masking, which discards the structure that matters.

| | |
|---|---|
| **Advantages** | Trivial to implement; a clean ablation anchor |
| **Limitations** | Not permutation-invariant; wasteful padding; likely to lose to GBM `[HYPOTHESIS]` |
| **Novelty** | None |

### 8.3 Deep Sets — the minimal permutation-invariant model

`DS(X) = ρ(Σᵢ φ(xᵢ))` with `ρ, φ` as MLPs. Zaheer et al. (2017) prove this family is a
universal approximator of permutation-invariant functions `[PUBLISHED]`.

| | |
|---|---|
| **Relevance** | Matches the data's structure exactly (§6.2) with minimal machinery |
| **Input** | Per-player tokens: `[x, y, is_teammate, is_keeper, is_actor, rel_dist, rel_angle]` |
| **Preprocessing** | Relative geometry; no padding needed |
| **Advantages** | Handles variable cardinality natively; small; CPU-trainable; easy to reason about |
| **Limitations** | Sum-pooling discards **pairwise** interactions — it cannot directly represent "defender A is between the actor and teammate B", which is the crux of a passing lane |
| **Cost** | Low; CPU feasible |
| **Novelty** | Low alone; valuable as the ablation rung **between** MLP and attention |

### 8.4 Set Transformer / cross-attention over players — **the leading candidate**

Lee et al. (2019) replace sum-pooling with self-attention over set elements, modelling
pairwise and higher-order interactions while remaining permutation-invariant `[PUBLISHED]`.

**The formulation that fits this problem:**

- **Keys / Values** = the players in the freeze frame (≤ 22 tokens)
- **Queries** = the candidate actions (~10–15 per decision)
- Each candidate attends over all visible players and emits `P(success)` and `V(s′)`

| | |
|---|---|
| **Relevance** | Directly models "which defenders matter *for this specific pass*" — the exact quantity a decision model needs |
| **Input** | Player tokens + candidate tokens + visibility covariates |
| **Preprocessing** | §7.2–7.3; attention mask over absent players |
| **Advantages** | Pairwise interactions; permutation-invariant; variable cardinality; **scores all candidates in one forward pass**; attention weights are directly inspectable as "which defender did the model look at", which serves the project's interpretability goal |
| **Limitations** | More parameters → more overfitting risk; needs GPU for comfortable iteration; attention weights are *suggestive*, not causal explanations |
| **Cost** | GPU strongly preferred. Model is small (~1–5M params) by modern standards |
| **Suitability for data size** | 718k decisions × ~12 candidates is ample `[MEASURED]` |
| **Research contribution** | **Yes** — see §16. It is not merely "a transformer"; it is a defensible response to a measured property of the data |

> **Important scope note.** This is attention used as a *set encoder* inside one validated
> component. It is **not** an autoregressive sequence model over events, which `AGENTS.md`
> §3 rejects for sound reasons. §2.2 records this distinction.

### 8.5 Graph Neural Networks

Players as nodes, edges by k-nearest-neighbour or passing-lane geometry; message passing
(Kipf & Welling, 2017; Veličković et al., 2018). TacticAI (Wang et al., *Nature
Communications*, 2024) used geometric deep learning on corner kicks, with experts preferring
its suggestions to real setups 90% of the time `[PUBLISHED]`. GoalNet (2025) and
GIRL-GNN (*Scientific Reports*, 2026) apply GNNs to player valuation and tactical decisions.

| | |
|---|---|
| **Relevance** | Strong published precedent in exactly this domain |
| **Advantages** | Explicit relational bias; edge features can encode lane occlusion directly; can impose **geometric equivariance** (reflection symmetry of the pitch) |
| **Limitations** | **Edge construction is a modelling choice that silently determines results** — k-NN graphs can omit the one far defender who matters. Adds a dependency (PyTorch Geometric) |
| **Cost** | Similar to §8.4 |
| **Novelty** | Moderate — the approach is established in football; the *application to counterfactual menus* is less so |

A fully-connected GNN with attention is mathematically close to a Set Transformer. With
≤ 22 nodes, **full attention is cheap and avoids the edge-construction choice entirely** —
which is why §11 prefers §8.4, with GNN as the principal comparator.

### 8.6 SoccerMap-style fully-convolutional network

The published approach (Fernández & Bornn, ECML PKDD 2020): rasterise the pitch, predict a
dense surface, train through a single-pixel label `[PUBLISHED]`.

| | |
|---|---|
| **Relevance** | **Must be implemented as the published-state-of-the-art comparator** |
| **Limitations** | The raster problem (§6.3); no velocities available; designed for full tracking |
| **Cost** | GPU required |
| **Novelty** | None alone — its role is to be the thing the set model is tested against |

### 8.7 Recurrent and sequence models (LSTM / GRU / Transformer encoder)

For the **state-value** component over possessions: 74,592 possessions, mean 21 events
`[MEASURED]`.

| | |
|---|---|
| **Relevance** | Moderate — `V(s)` plausibly depends on how the possession developed |
| **Advantages** | Captures build-up context that a static xT grid cannot |
| **Limitations** | **Serious leakage hazard** — a possession encoder trivially sees the future unless strictly causally masked. Benefit over a grid xT is unproven here |
| **Novelty** | Low; Seq2Event-style work exists |
| **Recommendation** | **Defer.** Use grid xT / VAEP for `V(s)` initially |

### 8.8 Autoencoders and self-supervised pretraining

Pretrain a player-set encoder on all 718,274 frames (predict masked player positions,
or contrastive learning over augmented frames), then fine-tune the small heads.

| | |
|---|---|
| **Relevance** | Genuinely interesting — the pretext task needs no labels, and labels are the scarce resource for xG |
| **Advantages** | Could transfer to the 1,292-goal xG problem; a principled use of unlabelled frames |
| **Limitations** | Adds a whole experimental axis; gains unproven in this domain `[HYPOTHESIS]` |
| **Recommendation** | **Stretch goal.** Strong if time permits, droppable without harming the thesis |

### 8.9 Rejected, with reasons

| Approach | Why rejected |
|---|---|
| Autoregressive event/LLM models | Answers "what happens next", not "what was this worth". Destroys interpretability. `AGENTS.md` §3 |
| End-to-end `DQ` network | **No label exists.** Unvalidatable by construction |
| Computer vision from broadcast | A separate thesis; large upstream error source |
| Deep RL on real football data | Published attempts use *full tracking*. On partial freeze frames, undefendable in 15 weeks. Simulator-only (Tier 4) |
| Deep xG | 1,292 positives `[MEASURED]` |

---

## 9. Advanced and Hybrid Model Possibilities

### 9.1 Hybrid A — Set encoder + GBM head ★ **recommended**

Train the set encoder, extract its learned player-context embedding, concatenate it with the
hand-engineered features, and fit a GBM on the combination.

- **Rationale.** Gets the relational representation a GBM cannot build, while keeping the
  tabular strength that Grinsztajn et al. document `[PUBLISHED]`.
- **Advantage.** Also a clean **ablation**: if the GBM-on-embeddings beats GBM-on-features,
  the representation demonstrably carries information — a crisp, publishable result.
- **Cost.** Low beyond the encoder itself.

### 9.2 Hybrid B — Multi-task set encoder

One shared player encoder; three lightweight heads for selection, success and value.

- **Rationale.** All three read the same game state. Sharing regularises, and the rare
  classes (shots) borrow statistical strength from the common trunk.
- **Risk.** Task interference; the heads must stay **separately validatable**, which is the
  whole reason for the decomposition (`AGENTS.md` §3).

### 9.3 Hybrid C — Visibility-aware ensemble

Route decisions by how much the camera saw: a richer model where ≥ 9 opponents are visible,
a conservative one below. 14.6% of frames fall below six opponents `[MEASURED]`.

- **Rationale.** Treats partial observability as a first-class regime rather than noise.
- **Risk.** Two models, two calibrations; a discontinuity at the threshold.

### 9.4 Hybrid D — Uncertainty-aware heads

Predict a **distribution** over `Q̂` (deep ensembles, or MC-dropout) rather than a point.

- **Rationale.** `DQ` is a *difference of estimates*. Error bars on `DQ` would be a
  substantial honesty improvement over a bare number, and directly serve the thesis's
  validation-first framing.
- **Cost.** Deep ensembles multiply training cost by k (5 is typical).
- **Assessment.** **High value for this specific thesis** — arguably more than any
  additional architectural sophistication.

### 9.5 Experimental, flagged as such

| Idea | Status |
|---|---|
| Equivariant networks exploiting pitch reflection symmetry | Principled; adds complexity. `[HYPOTHESIS]` |
| Contrastive pretraining on frames | §8.8; stretch |
| Neural process / set-conditioned generative menu | Research-grade; **out of scope** for 15 weeks |
| Diffusion over player positions to *impute* unseen defenders | Interesting and directly targets §5.3 — but imputing the very thing you lack, then evaluating on it, is circular unless validated on DFL. **High risk; mention, do not plan** |

---

## 10. Comparative Model Evaluation

Scored 1 (poor) to 5 (excellent) for **this project's** constraints. These are *a priori*
assessments from the measured data, **not experimental results**.

| Criterion | GBM | MLP | Deep Sets | **Set Transf.** | GNN | SoccerMap CNN | Seq (LSTM/Tf) |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Compatibility with data structure | 2 | 2 | **5** | **5** | **5** | 2 | 3 |
| Handles partial observability | 3 | 3 | **4** | **5** | **4** | **1** | 3 |
| Captures pairwise interactions | 2 | 2 | 2 | **5** | **5** | 4 | 3 |
| Suits the dataset size | **5** | 4 | **5** | 4 | 4 | 3 | 3 |
| Calibration quality | **5** | 3 | 3 | 3 | 3 | 3 | 2 |
| Interpretability | **5** | 2 | 3 | 4 | 4 | **5** | 2 |
| Overfitting risk (5 = low) | **4** | 3 | 4 | 3 | 3 | 2 | 2 |
| Implementation difficulty (5 = easy) | **5** | **5** | 4 | 3 | 2 | 2 | 3 |
| Computational cost (5 = cheap) | **5** | **5** | 4 | 3 | 3 | 2 | 3 |
| Research novelty | 1 | 1 | 2 | **4** | **4** | 2 | 2 |
| Feasibility in a final-year project | **5** | **5** | **5** | 4 | 3 | 3 | 3 |
| **Total (/55)** | **42** | 35 | 41 | **43** | 40 | 29 | 29 |

### 10.1 Reading the table honestly

- **GBM scores 42 and is not the recommendation.** It wins on cost, calibration and
  interpretability, and scores 1 on novelty. It is the **baseline that must be beaten**, and
  a thesis whose neural model fails to beat it has produced a valid and reportable finding.
- **Set Transformer leads narrowly (43)**, on structural fit and novelty, at the price of
  cost and overfitting risk.
- **SoccerMap CNN scores lowest among serious candidates (29)** on *this* corpus — driven by
  the raster problem (§6.3). On full tracking it would score far higher. **It is included
  precisely because it is the published approach**: the thesis's argument is that it is the
  wrong choice *here*, and that claim has to be tested, not asserted.

### 10.2 Required baselines

| Baseline | Why it is necessary |
|---|---|
| Realised outcome (G+A/90) | The thing the project claims to improve on. Without it, H2 is untestable |
| xT grid | Transparent state-value reference |
| VAEP (`socceraction`) | The published, reproducible action-value standard |
| **GBM on engineered features** | **The honest competitor.** Any neural claim is measured against this |
| MLP (padded) | Isolates *representation* gains from *"it's a neural net"* gains |
| Uniform / distance-decay reference policy | Null model for the selection component |

Without the GBM and MLP rungs, a Set Transformer result is uninterpretable.

---

## 11. Recommended Research Direction

### 11.1 Recommendation

> **A permutation-invariant set encoder with cross-attention from candidate actions to
> visible players, used as the shared representation for the success and selection
> components, with explicit visibility conditioning — benchmarked against a
> gradient-boosting baseline and a SoccerMap-style raster CNN, and evaluated for how
> gracefully each degrades as visibility falls.**

Call it a **Visibility-Conditioned Set Encoder (VCSE)**.

### 11.2 Technical justification

1. **It matches the data's actual structure.** The state is a variable-size unordered set of
   partially-observed players `[MEASURED]`. Permutation-invariant set models are the
   theoretically correct family (Zaheer et al., 2017; Lee et al., 2019) `[PUBLISHED]`.
2. **It addresses the project's defining limitation rather than ignoring it.** With a mean
   of 8.00/11 opponents visible and only 7.0% of frames complete `[MEASURED]`, the raster
   representation conflates *empty* with *unseen* in 93% of frames (§6.3). A set does not.
3. **It is sized correctly for the data.** ~7–10M candidate rows from 718,274 framed
   decisions supports a few-million-parameter model; it does not support something larger.
4. **It serves the interpretability goal.** Cross-attention weights answer "which defender
   did the model consider for this pass?" — inspectable, and plottable on a pitch.

   > **AMENDED 22 Dec 2026, after measurement.** This holds only when the cross-attention
   > reads *raw* player embeddings. In the model as specified here — two self-attention
   > blocks before the cross-attention — it does **not**: measured on 46,202 in-domain
   > decisions, the top-attended player is a teammate 67.3% of the time against a 42.9%
   > population share, and attention correlates **+0.04** with distance to the passing lane
   > `[MEASURED]`. With `n_blocks=0` the same audit gives an opponent 88.9% of the time and
   > a correlation of **−0.84** `[MEASURED]`. The cause is that attention after
   > self-attention reads mixed representations, so slot *i* no longer denotes player *i*
   > (Jain & Wallace, 2019; Wiegreffe & Pinter, 2019). The 0-block variant still beats the
   > gradient-boosting baseline (ΔBrier −0.00262, CI [−0.00328, −0.00203]) and concedes
   > only +0.00079 to the 2-block variant, so interpretability is available at a known
   > price. See `reports/set_models/attention_*.json` and CONTEXT.md §25.
5. **It keeps the decomposition intact.** Still three separately-validatable components, so
   the project's central validation methodology survives unchanged.
6. **It is falsifiable.** If VCSE does not beat the GBM, that is a clean, reportable result.

### 11.3 Alternatives worth retaining

| Alternative | When it becomes the right answer |
|---|---|
| **GNN with lane-based edges** | If attention proves to overfit, or if explicit lane edges prove more interpretable. Principal comparator |
| **Deep Sets** | If compute is constrained, or as the ablation rung proving pairwise attention earns its cost |
| **GBM alone** | **If VCSE does not beat it.** This is a legitimate thesis outcome, not a failure |
| Self-supervised pretraining | Stretch; most attractive for the label-scarce xG head |

### 11.4 Hybrids recommended for inclusion

- **§9.1 (set embeddings → GBM)** — cheap, and a crisp test of whether the representation carries information.
- **§9.4 (uncertainty-aware heads)** — error bars on `DQ` fit this thesis's character better than more architectural novelty.

### 11.5 Expected contribution

See §16. In short: not "a transformer applied to football", but **a measured demonstration
of how representation choice interacts with partial observability in counterfactual action
valuation** — with the degradation curve as the headline result.

### 11.6 What is *not* recommended, and why

- **No deep xG.** 1,292 goals `[MEASURED]`.
- **No sequence model for `V(s)` initially.** Leakage risk high, benefit unproven (§8.7).
- **No end-to-end `DQ` network.** No label exists.
- **No diffusion-based imputation of unseen defenders.** Circular without DFL validation.

---

## 12. Proposed Experimental Methodology

### 12.1 Splits (from `CONTEXT.md` §10)

| Split | Content | Purpose |
|---|---|---|
| Train | WC 2022, Euro 2020, La Liga 20/21, Ligue 1 21/22 | Fit |
| Validation | Ligue 1 22/23 | Hyperparameters, early stopping |
| Test (in-domain) | Euro 2024, Bundesliga 23/24 | Headline — strictly later in time |
| Test (cross-domain) | WWC 2023, Women's Euro 2022 & 2025 | RQ4 — **must control for visibility** |
| Excluded | AFCON 2023, match 3845506, MLS 2023 | §5.2 |

### 12.2 Experiment ladder

| # | Experiment | Answers |
|---|---|---|
| E1 | Component baselines: xT, VAEP, GBM, MLP | Reference points |
| E2 | Deep Sets vs GBM on success and selection | Does permutation invariance help? |
| E3 | **VCSE vs Deep Sets** | Do pairwise interactions earn their cost? |
| E4 | **VCSE vs SoccerMap CNN** | Set vs raster on partially-observed data |
| E5 | **Degradation curve** — stratify E4 by visible-opponent count | **The core claim (§6.3)**. *Amended 22 Dec 2026: the measured curve is U-shaped, not monotonic, so a slope is not the statistic; and because StatsBomb visibility is not randomly assigned, E5 is observational and E6 is the decisive test. See CONTEXT.md §25.* |
| E6 | Occlusion benchmark on DFL | Ground-truth version of E5 |
| E7 | Hybrid: set embeddings → GBM | Does the representation carry information? |
| E8 | Calibration: raw vs temperature-scaled | Guo et al. (2017) |
| E9 | Imbalance: weighted CE vs focal vs hierarchical | Accuracy **and** calibration |
| E10 | Reference-policy ablation: mean / p75 / max | Confirms the max bias |
| E11 | Franks meta-metrics on final `DQ` | RQ2 |
| E12 | Cross-domain, visibility-matched | RQ4 |

**E5 and E6 are the thesis.** E1–E3 establish that the model is competent; E5/E6 produce
the finding.

### 12.3 The occlusion benchmark (E6) — design detail

The DFL dataset gives **full 25 Hz tracking of all 22 players with speed** `[MEASURED]`
on 7 matches. The procedure:

1. Compute `Q̂` from complete tracking → reference values.
2. Synthesise a StatsBomb-360-like view by masking players outside a simulated camera
   polygon, calibrated so the visible-opponent distribution matches the measured
   corpus (mean 8.00, 14.6% below six).
3. Recompute `Q̂` from the masked view under each representation.
4. Report rank correlation against the reference, as a function of occlusion severity.

> **This is the only place in the project where the effect of partial observability can be
> measured against truth rather than argued about.** Its weakness is honest and must be
> stated: **7 matches**, so intervals will be wide. The PFF FC request (64 matches) would
> materially strengthen it.

### 12.4 Ablations

Representation (vector / set / graph / raster) · visibility conditioning on–off ·
candidate-menu design · reference policy · pooling (sum / mean / attention) ·
loss function · temporal vs random split (reported to *demonstrate* leakage).

### 12.5 Error analysis

Stratify by visible-opponent count, pitch zone, action type, play pattern (set pieces are
56% of actions `[MEASURED]`), score state, and position. The known failure mode — defenders
and goalkeepers scoring highest because safe play is low-variance — must be analysed and
either corrected by role-conditioned normalisation or reported honestly.

---

## 13. Evaluation Metrics and Validation Strategy

### 13.1 Components — these have ground truth

| Component | Primary metric | Secondary | Why |
|---|---|---|---|
| Pass success | **Brier score** | log-loss, ROC-AUC, reliability diagram, ECE | Calibration propagates into every `Q̂` |
| xG | **Log-loss** | Brier, calibration-in-the-large | 11.75% base rate; accuracy is meaningless |
| Selection `π_ref` | **Top-k accuracy** | macro-F1, per-class recall, cross-entropy | Macro metrics expose the 1.3% shot class |
| State value | Correlation with realised possession outcome | — | Noisy but directional |

**Never report plain accuracy.** Predicting "Complete" for every pass scores 82.2%
`[MEASURED]` and is worthless.

### 13.2 The metric itself — no ground truth, so meta-metrics

Franks et al. (2016) `[PUBLISHED]`:

| Meta-metric | Procedure | Pre-registered target |
|---|---|---|
| **Discrimination** | Split each player's actions at random into halves, correlate, repeat 20× | split-half r ≥ 0.5 |
| **Stability** | Correlate player `DQ` across halves of a competition, and across seasons | Report; no threshold asserted |
| **Independence** | Correlate `DQ` against VAEP, xT, G+A/90, **and Impect's `pxT`** | Low — this is H2 |

Impect's `pxT` matters here: it is a **third-party** metric computed by someone else, so
independence against it is a stronger test than against xT/VAEP, which this project builds.

### 13.3 Counterfactual validation

1. **Simulator ground truth (O6).** Google Research Football — snapshot a state, execute
   each candidate, roll out *N* times, obtain true `Q(s,a)`; compare the estimator's ranking.
2. **Occlusion benchmark (O7).** §12.3.
3. **Expert preference test** (optional, following TacticAI's design) — requires
   human-participant ethics approval.

### 13.4 Statistical rigour

- **Bootstrap over matches**, not actions — actions within a match are not independent.
- Report **confidence intervals**, not point estimates.
- Pre-register thresholds (§13.2); changing one after seeing results requires a
  `CONTEXT.md` change-log entry saying so.
- Multiple-comparison awareness: E1–E12 is many comparisons.

---

## 14. Implementation Feasibility and Computational Requirements

| Tier | Model | Hardware | Est. train time | Feasible? |
|---|---|---|---|---|
| 0 | xT, VAEP, GBM, MLP | CPU, 16 GB | minutes–2 h | ✅ |
| 1 | 360-aware xG (GBM) | CPU | minutes | ✅ |
| 2 | Deep Sets | CPU ok, GPU faster | 1–3 h | ✅ |
| **3** | **VCSE (Set Transformer)** | **GPU ≥ 8 GB preferred** | **3–8 h** `[HYPOTHESIS]` | ✅ with GPU |
| 3b | GNN (PyTorch Geometric) | GPU | 3–8 h | ⚠️ extra dependency |
| 3c | SoccerMap CNN | **GPU required** | 6–12 h | ⚠️ |
| 4 | GRF simulator | CPU | days (build friction) | ⚠️ verify early |

### 14.1 Dependencies

Already present: `torch` behind `--extra deep`. **New dependency required only for the GNN
comparator** (`torch-geometric`) — and `AGENTS.md` §3 requires justification in
`docs/research/model_comparison.md` plus an explicit approval before adding it.

### 14.2 Hardware assessment — **resolved 9 December 2026**

**A GPU is available: NVIDIA GeForce RTX 3050 Laptop, 4 GB VRAM**, alongside 12 CPU cores
and 15 GB RAM `[MEASURED]`. The VCSE recommendation in §11 is therefore feasible as
written: with ≤ 22 player tokens and ~17 candidate queries per decision, the model is
small and 4 GB is ample. The SoccerMap raster comparator (§8.6) is also feasible, though
4 GB will constrain batch size on 104×68 multi-channel rasters.

The contingency below is retained for reference, and no longer applies:

- Tiers 0–2 (GBM, MLP, Deep Sets) remain fully feasible on CPU.
- **Deep Sets becomes the recommended neural model**, with VCSE reduced to a smaller
  configuration or dropped.
- The SoccerMap comparator becomes impractical, which weakens E4/E5 — the core claim.

> **This must be resolved before Phase 3.** It is the single largest feasibility unknown,
> and it changes the recommendation. See §17.

### 14.3 Data volume

~7–10M candidate rows `[HYPOTHESIS]` as Parquet: a few GB. Streaming loaders already exist
(`beyond_the_result.data.statsbomb.iter_matches`) and hold one match in memory at a time.
**Not compute-bound; bound by the validation design.**

---

## 15. Research Challenges, Risks, and Limitations

| # | Challenge | Severity | Mitigation |
|---|---|---|---|
| 1 | **No ground truth for `DQ`** | Critical | Meta-metrics + simulator + occlusion benchmark |
| 2 | **Covariate shift** — models trained on played actions, applied to unplayed ones | Critical | Support restriction + report out-of-support fraction + propensity weighting + simulator measurement |
| 3 | **Partial observability** (8.00/11) | High | Measured, conditioned on, and made the research question |
| 4 | **Visibility as a shortcut feature** | High | Visibility-matched evaluation; ablate conditioning on/off |
| 5 | Class imbalance (shots 1.33%) | High | §7.4 — then **recalibrate** |
| 6 | Calibration degradation from imbalance handling | High | Temperature scaling; reliability diagrams throughout |
| 7 | Candidate-menu design drives every result | High | Treat as an ablation axis; document every choice |
| 8 | **GPU availability unconfirmed** | High | §14.2 — resolve before Phase 3 |
| 9 | Overfitting (attention on 718k decisions) | Medium | Dropout, early stopping on a held-out *competition*, compare to Deep Sets |
| 10 | 7-match DFL benchmark → wide intervals | Medium | Report intervals honestly; pursue PFF FC |
| 11 | Set pieces 56% of actions | Medium | Condition on `play_pattern`; consider separate reporting |
| 12 | `torch-geometric` dependency | Low | Only if GNN is pursued; needs §3 justification |
| 13 | Scope overrun | Medium | Tiers 0–2 constitute a complete thesis |

### 15.1 What this project cannot claim

- That `DQ` measures "true" decision quality. It measures a **model's estimate** of value
  difference under partial observation.
- That a neural model is better **without** the GBM comparison.
- That cross-gender differences are **football** differences (§5.3).
- Any transfer of simulator conclusions to real football.

### 15.2 The deepest methodological risk

**Covariate shift is more dangerous than any architecture choice.** Success and value models
are trained only on actions players actually chose, then applied to actions they did not.
Players do not choose at random — unplayed candidates are systematically different from
played ones. A model can be excellently calibrated on played actions and arbitrarily wrong
on the unplayed ones that `DQ` depends on, **and no amount of architectural sophistication
fixes this.** It is the reason the simulator validation (O6) exists and why it should not
be the first thing dropped under time pressure.

---

## 16. Expected Research Contribution

| # | Contribution | Type | Basis |
|---|---|---|---|
| **1** | **Representation–observability interaction**: a measured account of how set/graph vs raster representations degrade as visibility falls, with ground truth from full tracking | **Primary — empirical + methodological** | §6.3, E5/E6 |
| **2** | A **visibility-conditioned** counterfactual action-value model that treats partial observation as an input rather than noise | Technical | §7.3, §11.1 |
| **3** | Alternative-aware evaluation across the **full action menu** (pass/shot/carry/retain), extending un-xPass's pass-only scope | Technical | §1.2 |
| **4** | A **validation battery for a metric with no ground truth** — meta-metrics + simulator + occlusion | **Methodological** | §13 |
| **5** | First measurement (to my knowledge) of the **cost of partial observability** to a counterfactual football metric | Empirical | E6 |
| **6** | A measured account of **data inequity between men's and women's open football data**, with statistical and ethical consequences | Empirical / ethical | §5.3 |

### 16.1 Why this is more than "applying a transformer to football"

The architecture is **derived from a measurement**, not chosen for novelty. The chain is:

> freeze frames see 8.00/11 opponents `[MEASURED]` → a raster cannot distinguish *empty*
> from *unseen* → set representations can → **therefore** the set model should degrade more
> gracefully as visibility falls `[HYPOTHESIS]` → and the DFL benchmark can test that
> against ground truth.

Each link is either measured or testable. **The contribution is the experiment, not the
architecture** — and that is what makes it defensible at viva.

### 16.2 Honest positioning against prior art

| Prior work | What it did | What remains open |
|---|---|---|
| un-xPass (KDD 2023) | Selection/success/value on StatsBomb 360 — **passes only**; target construct is *creativity* | Full action menu; outcome-independence as a measured property |
| SoccerMap (ECML 2020) | Raster FCN surfaces on **full tracking** | Behaviour under partial observation |
| EPV (ML Journal 2021) | Full-tracking possession value | Open-data feasibility |
| TacticAI (Nat. Comms 2024) | Geometric DL on corners; expert preference validation | Open-play decisions |
| GoalNet (2025), GIRL-GNN (2026) | GNNs for valuation and tactics | Counterfactual menus under occlusion |

---

## 17. Final Recommendations and Next Steps

### 17.1 The recommendation in one paragraph

Build a **Visibility-Conditioned Set Encoder** — a permutation-invariant player-set encoder
with cross-attention from candidate actions to visible players — as the shared
representation for the success and selection components of the decision-quality model.
Benchmark it against a gradient-boosting baseline (which it may not beat, and that is a
valid result), a padded MLP, a Deep Sets variant, and a SoccerMap-style raster CNN. **Make
the headline experiment the degradation curve as visibility falls**, validated against full
tracking on the DFL benchmark. Keep xG tabular. Defer sequence models. Keep the three-way
decomposition intact so every component stays separately validatable.

### 17.2 Decisions required from the supervisor / author

| # | Decision | Why it matters | My recommendation |
|---|---|---|---|
| ~~**D1**~~ | ~~Is a GPU available?~~ | — | **RESOLVED 9 Dec 2026: RTX 3050, 4 GB. VCSE feasible as recommended.** |
| **D2** | Approve narrowing of `AGENTS.md` §3 to permit attention **as a set encoder** (not as a sequence model) | Currently reads as a blanket rejection | Approve, with the distinction recorded in `CONTEXT.md` §25 |
| **D3** | Approve `torch-geometric` **if** the GNN comparator is pursued | Dependency policy | Defer — full attention over ≤22 nodes may make it unnecessary |
| **D4** | Submit the **PFF FC** request (64 matches, free, by form) | Widens E6 from 7 to 64 matches | **Do it now** — it is the cheapest large improvement available |
| **D5** | Set pieces (56% of actions): condition, separate, or exclude? | Affects every headline number | Condition on `play_pattern`; report open play separately |
| **D6** | Confirm that **GBM beating the neural model is an acceptable thesis outcome** | Governs how results are framed | It should be — and saying so in advance protects against p-hacking |

### 17.3 Next steps, in order

**Immediately (this phase):**
1. Review and approve this document; record D2 in `CONTEXT.md` §25.
2. Resolve D1 (GPU) and submit D4 (PFF FC).

**Phase 1 — data pipeline (gated on approval):**
3. SPADL conversion + 360 join into `data/processed/`.
4. **Write the leakage tests first** (§7.5), especially candidate-construction symmetry.
5. Build the candidate-menu generator; treat its parameters as ablation axes.
6. EDA figures into `reports/figures/`.

**Phase 2 — baselines (the gate for any neural work):**
7. xT, VAEP, GBM, MLP; component metrics with calibration curves.
8. **`AGENTS.md` §1 phase gate: Tier 3 does not begin until these are validated.**

**Phase 3 — the contribution:**
9. Deep Sets → VCSE → SoccerMap comparator.
10. E5 degradation curve; E6 occlusion benchmark.
11. Franks battery; cross-domain with visibility matching.

### 17.4 What would make this thesis fail, and how to avoid it

| Failure mode | Avoidance |
|---|---|
| Building VCSE first and baselines later | Respect the phase gate. Baselines make the result interpretable |
| Reporting a win without calibration | Brier + reliability diagram alongside every headline |
| Silently dropping the 13.4% of actions without frames | Carry as a covariate; report the subset explicitly |
| Cross-gender claims without visibility matching | §5.3 |
| Tuning until H2 passes, then reporting only that | Pre-register (§13.2); log changes |
| Running out of time on Tier 3 | Tiers 0–2 plus the validation battery is already a complete thesis |

---

## 18. References and Supporting Research

Each reference was checked against a primary record (publisher page, proceedings entry, or
arXiv listing). Entries marked `[UNVERIFIED]` could not be confirmed from a publisher record.

### Architectures and representation learning

1. **Zaheer, M., Kottur, S., Ravanbakhsh, S., Póczos, B., Salakhutdinov, R. and Smola, A. (2017)** 'Deep Sets', *NeurIPS 2017*. <https://proceedings.neurips.cc/paper/2017/file/f22e4747da1aa27e363d86d40ff442fe-Paper.pdf>
2. **Lee, J., Lee, Y., Kim, J., Kosiorek, A.R., Choi, S. and Teh, Y.W. (2019)** 'Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks', *ICML 2019*, PMLR 97. <http://proceedings.mlr.press/v97/lee19d.html>
3. **Vaswani, A. et al. (2017)** 'Attention Is All You Need', *NeurIPS 2017*. arXiv: [1706.03762](https://arxiv.org/abs/1706.03762)
4. **Battaglia, P.W. et al. (2018)** 'Relational inductive biases, deep learning, and graph networks'. arXiv: [1806.01261](https://arxiv.org/abs/1806.01261)
5. **Kipf, T.N. and Welling, M. (2017)** 'Semi-Supervised Classification with Graph Convolutional Networks', *ICLR 2017*. arXiv: [1609.02907](https://arxiv.org/abs/1609.02907)
6. **Veličković, P. et al. (2018)** 'Graph Attention Networks', *ICLR 2018*. arXiv: [1710.10903](https://arxiv.org/abs/1710.10903)
7. **Hochreiter, S. and Schmidhuber, J. (1997)** 'Long Short-Term Memory', *Neural Computation*, 9(8), pp. 1735–1780. DOI: [10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735)

### Tabular deep learning — why the GBM baseline matters

8. **Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022)** 'Why do tree-based models still outperform deep learning on typical tabular data?', *NeurIPS 2022 Datasets and Benchmarks*. <https://neurips.cc/virtual/2022/poster/55627>
9. **Gorishniy, Y., Rubachev, I., Khrulkov, V. and Babenko, A. (2021)** 'Revisiting Deep Learning Models for Tabular Data', *NeurIPS 2021*. arXiv: [2106.11959](https://arxiv.org/abs/2106.11959)
10. **Chen, T. and Guestrin, C. (2016)** 'XGBoost: A Scalable Tree Boosting System', *KDD '16*. DOI: [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)

### Calibration and imbalance

11. **Guo, C., Pleiss, G., Sun, Y. and Weinberger, K.Q. (2017)** 'On Calibration of Modern Neural Networks', *ICML 2017*, PMLR 70. <https://proceedings.mlr.press/v70/guo17a.html>
12. **Lin, T.-Y., Goyal, P., Girshick, R., He, K. and Dollár, P. (2017)** 'Focal Loss for Dense Object Detection', *ICCV 2017*. arXiv: [1708.02002](https://arxiv.org/abs/1708.02002)
13. **Lakshminarayanan, B., Pritzel, A. and Blundell, C. (2017)** 'Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles', *NeurIPS 2017*. arXiv: [1612.01474](https://arxiv.org/abs/1612.01474)

### Football analytics — action valuation

14. **Decroos, T., Bransen, L., Van Haaren, J. and Davis, J. (2019)** 'Actions Speak Louder than Goals: Valuing Player Actions in Soccer', *KDD '19*, pp. 1851–1861. DOI: [10.1145/3292500.3330758](https://doi.org/10.1145/3292500.3330758) · Code: <https://github.com/ML-KULeuven/socceraction>
15. **Fernández, J. and Bornn, L. (2020)** 'SoccerMap: A Deep Learning Architecture for Visually-Interpretable Analysis in Soccer', *ECML PKDD 2020*, pp. 491–506. DOI: [10.1007/978-3-030-67670-4_30](https://doi.org/10.1007/978-3-030-67670-4_30)
16. **Fernández, J., Bornn, L. and Cervone, D. (2021)** 'A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions', *Machine Learning*, 110(6), pp. 1389–1427. DOI: [10.1007/s10994-021-05989-6](https://doi.org/10.1007/s10994-021-05989-6)
17. **Robberechts, P., Van Roy, M. and Davis, J. (2023)** 'un-xPass: Measuring Soccer Player's Creativity', *KDD '23*. DOI: [10.1145/3580305.3599924](https://doi.org/10.1145/3580305.3599924) · Code: <https://github.com/ML-KULeuven/un-xPass>
18. **Singh, K. (2019)** 'Introducing Expected Threat (xT)'. <https://karun.in/blog/expected-threat.html> (not peer-reviewed; a de facto standard)
19. **Spearman, W. (2018)** 'Beyond Expected Goals', *MIT Sloan Sports Analytics Conference 2018*.

### Football analytics — graph and counterfactual methods

20. **Wang, Z. et al. (2024)** 'TacticAI: an AI assistant for football tactics', *Nature Communications*, 15, 1906. DOI: [10.1038/s41467-024-45965-x](https://doi.org/10.1038/s41467-024-45965-x)
21. **Van Roy, M., Robberechts, P., Yang, W.-C., De Raedt, L. and Davis, J. (2021)** 'Leaving Goals on the Pitch: Evaluating Decision Making in Soccer', *MIT SSAC 2021*. arXiv: [2104.03252](https://arxiv.org/abs/2104.03252)
22. **Rahimian, P., Van Haaren, J., Abzhanova, T. and Toka, L. (2022)** 'Beyond Action Valuation: A Deep Reinforcement Learning Framework for Optimizing Player Decisions in Soccer', *MIT SSAC 2022*.
23. **Kang, A. and Narasimhan, P. (2026)** 'Monte Carlo Pass Search: Using Trajectory Generation for 3D Counterfactual Pass Evaluation in Football', *CVPR 2026 CVSports Workshop*. arXiv: [2606.11120](https://arxiv.org/abs/2606.11120)
24. **'Unveiling Hidden Pivotal Players with GoalNet: A GNN-Based Soccer Player Evaluation System' (2025)**. arXiv: [2503.09737](https://arxiv.org/abs/2503.09737) `[UNVERIFIED author list]`
25. **'A graph-integrated reinforcement learning framework with graph neural networks for tactical decision modeling in professional football' (2026)**, *Scientific Reports*. DOI: [10.1038/s41598-026-50061-9](https://doi.org/10.1038/s41598-026-50061-9) `[UNVERIFIED author list]`

### Evaluation methodology

26. **Franks, A.M., D'Amour, A., Cervone, D. and Bornn, L. (2016)** 'Meta-analytics: tools for understanding the statistical properties of sports metrics', *Journal of Quantitative Analysis in Sports*, 12(4), pp. 151–165. DOI: [10.1515/jqas-2016-0098](https://doi.org/10.1515/jqas-2016-0098)
27. **Baron, J. and Hershey, J.C. (1988)** 'Outcome bias in decision evaluation', *Journal of Personality and Social Psychology*, 54(4), pp. 569–579. DOI: [10.1037/0022-3514.54.4.569](https://doi.org/10.1037/0022-3514.54.4.569)

### Datasets

28. **Bassek, M., Rein, R., Weber, H. and Memmert, D. (2025)** 'An integrated dataset of spatiotemporal and event data in elite soccer', *Scientific Data*, 12, 195. DOI: [10.1038/s41597-025-04505-y](https://doi.org/10.1038/s41597-025-04505-y)
29. **Pappalardo, L. et al. (2019)** 'A public data set of spatio-temporal match events in soccer competitions', *Scientific Data*, 6, 236. DOI: [10.1038/s41597-019-0247-7](https://doi.org/10.1038/s41597-019-0247-7)
30. **StatsBomb Open Data**. <https://github.com/statsbomb/open-data>
31. **Kurach, K. et al. (2020)** 'Google Research Football: A Novel Reinforcement Learning Environment', *AAAI*, 34(04), pp. 4501–4510. arXiv: [1907.11180](https://arxiv.org/abs/1907.11180)

---

## Appendix A — Reproducing the measurements in this document

```bash
uv run python scripts/download_data.py      # dataset availability and sizes
uv run python scripts/profile_data.py       # corpus profile, §3-§4
uv run python scripts/measure_data.py       # visibility measurements, §5.3
```

The exploratory analysis producing §4.1–§4.5 (class balance, menu size, possession lengths,
missingness, anomaly scan) was run from a scratch script against
`beyond_the_result.data.statsbomb`. **It should be promoted into
`src/beyond_the_result/data/` with tests before any of its numbers are quoted in the
thesis**, per `AGENTS.md` §3.

## Appendix B — Summary of measured figures

| Quantity | Value | Where |
|---|---|---|
| Matches (usable) | 424 | §3 |
| Events | 1,578,884 | §3 |
| On-ball actions | 829,843 | §4.1 |
| On-ball actions with a freeze frame | 718,274 (86.6%) | §5.1 |
| Passes / Carries / Dribbles / Shots | 446,186 / 359,432 / 13,225 / 11,000 | §4.1 |
| Pass completion rate | 82.24% | §4.1 |
| Goals (xG positives) | 1,292 (11.75% of shots) | §4.1 |
| Teammates visible (mean) | 7.68 | §4.2 |
| Opponents visible (mean) | 8.00 of 11 | §4.2 |
| Frames showing all 11 opponents | 7.0% | §5.3 |
| Frames showing < 6 opponents | 14.6% | §5.3 |
| Mean opponents visible — male / female | 8.33 / 7.11 | §5.3 |
| Possessions | 74,592 (mean 21.17 events) | §4.3 |
| Duplicate event IDs | 0 | §5.1 |
| Structurally impossible frames | 7 of 1,381,466 (0.0005%) | §5.2 |
| Set-piece share of on-ball actions | 56.0% | §4.4 |
| Actions under pressure | 22.57% | §4.4 |
