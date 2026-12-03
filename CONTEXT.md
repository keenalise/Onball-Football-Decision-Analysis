# CONTEXT.md — Beyond the Result

**A Model for Evaluating the Decision-Making Quality of Football Players**

| | |
|---|---|
| **Author** | Prajwal Bhandari (240057) |
| **Programme** | BSc (Hons) Artificial Intelligence with Computer Science |
| **Institution** | Softwarica College of IT & E-commerce / Coventry University |
| **Module** | ST6000CEM — Individual Project |
| **Thesis due** | July 2026 |
| **Document version** | 1.2 — 3 December 2026 |
| **Status** | Phase 0–1: research complete, project scaffolded. **No modelling code written.** See [PROGRESS.md](PROGRESS.md). |

> **This document is the single source of truth for the project.** Datasets, models,
> research questions and evaluation design are fixed here. Any later change must be
> recorded in §25 (change log) with a reason.
>
> **Conventions.** `[MEASURED]` = computed from files on disk in this repository.
> `[PUBLISHED]` = taken from a dataset's paper or repository. `[UNVERIFIED]` = could not be
> confirmed from a primary source. Nothing in this document is estimated or invented.

**Companion documents**
- [`AGENTS.md`](AGENTS.md) — rules for AI agents and contributors working in this repo
- [`PROGRESS.md`](PROGRESS.md) — task log, current status, next steps
- [`research/literature_review.md`](docs/research/literature_review.md) — 21 verified sources, prior art, gap analysis
- [`research/dataset_analysis.md`](docs/research/dataset_analysis.md) — strategy A/B/C comparison
- [`research/dataset_discovery_catalogue.md`](docs/research/dataset_discovery_catalogue.md) — multi-repository sweep: everything screened, acquired and rejected
- [`research/model_comparison.md`](docs/research/model_comparison.md) — model ladder and justification
- [`research/methodology.md`](docs/research/methodology.md) — full research methodology
- [`docs/datasets/dataset_metadata.md`](docs/datasets/dataset_metadata.md) — dataset inventory with licences

---

## 1. Project overview

Football analytics evaluates players mainly by what happened *after* their actions. A pass
that leads to a goal is recorded as a good pass; a near-identical pass that is intercepted
is recorded as a mistake. The difference is often a defender's reaction time or the bounce
of the ball — not the quality of the player's thinking.

This project builds and rigorously validates a **decision-quality metric**: a score for an
on-ball action that reflects how good the *choice* was, given the situation the player
faced, independently of how it turned out. The approach is counterfactual — reconstruct the
realistic options available at the moment of the decision, value each on a common scale,
and score the chosen action against that distribution.

**The deliverable is a research prototype plus a validation study, not a scouting product.**

---

## 2. Problem statement

Modern possession-value models (xT, VAEP, EPV) improved on raw outcome statistics by
crediting the build-up as well as the finish. But they share a structural property with
what they replaced: **they value the action that was played, without reference to the
actions that were available.**

Formally, they estimate a function of the realised transition `V(s′) − V(s)`. They do not
estimate the action-value function `Q(s,a) = E[V(s′) | s, a]` over the feasible set `𝒜(s)`.
Without `Q` over `𝒜(s)`, the question "was this the right choice?" cannot be posed, and
decision quality stays entangled with execution and luck.

**A second, deeper problem — and the one this thesis treats as central.** Decision quality
has **no ground truth**. You never observe what would have happened. A metric of this kind
therefore cannot be validated by accuracy against a label, and most work in this space
either sidesteps validation or validates only the components. **Designing a credible
validation strategy for an unobservable quantity is the substantive research problem here**,
and it is where this project can contribute.

---

## 3. Research motivation

1. **Behavioural.** Outcome bias is an experimentally established human failing
   (Baron and Hershey, 1988): people rate identical decisions more favourably when the
   result was good, even knowing the decision-maker could not have foreseen it. Football
   evaluation — commentary, recruitment, and most metrics — runs on exactly this pattern.
2. **Practical.** Scouting decisions involving substantial sums rest on metrics that reward
   players for favourable variance. Separating decision from outcome has direct value, and
   the risk of getting it wrong is borne by real people's careers.
3. **Technical.** Counterfactual estimation from partially-observed data is a genuinely
   hard inference problem with methods and failure modes that generalise well beyond sport
   — off-policy evaluation, covariate shift, and validation without ground truth.
4. **Opportunity.** The data position changed recently. StatsBomb's open 360 corpus now
   covers 425 usable matches with freeze-frame context `[MEASURED]`, and a CC-BY licensed
   full-tracking benchmark appeared in 2025 (Bassek et al.). Work that was infeasible on
   open data two years ago is feasible now.

---

## 4. Research objectives

| # | Objective |
|---|---|
| **O1** | Build a reproducible pipeline from raw StatsBomb event + 360 data to SPADL actions with freeze-frame context |
| **O2** | Implement and benchmark baselines: realised outcome, xT, and VAEP via `socceraction` |
| **O3** | Estimate selection, success and value models over the feasible action set across **all four action types** (pass / shot / carry / retain) |
| **O4** | Define a decision-quality metric with a **distributional** reference policy; ablate the reference choice |
| **O5** | Validate the metric with the Franks et al. (2016) meta-metric battery — discrimination, stability, independence |
| **O6** | Validate the counterfactual estimator against **observable ground truth** in the Google Research Football simulator |
| **O7** | Quantify the cost of partial observability against the DFL 25 Hz full-tracking benchmark |
| **O8** | Test cross-domain generalisation: men ↔ women, tournament ↔ league |
| **O9** | Error analysis, limitations, ethical framework and a reporting protocol |

---

## 5. Research questions

- **RQ1.** Can an action-value function estimated from partially-observed freeze-frame data
  rank the feasible actions in a game-state accurately enough to support a decision-quality
  score?
- **RQ2.** Is the resulting metric statistically distinguishable from existing
  outcome-anchored metrics — does it carry independent information while remaining
  discriminative and stable?
- **RQ3.** How much accuracy is lost by estimating the action set from 360 freeze frames
  (mean **8.00 of 11 opponents visible** `[MEASURED]`) rather than full 25 Hz tracking?
- **RQ4.** Does the metric transfer across domains — men's international football to
  women's football and to domestic league play?
- **RQ5.** What ethical risks arise from per-player decision scores, and what reporting
  practices mitigate them?

### Hypotheses

- **H1.** DQ has non-trivial spread and is not recoverable from realised outcome alone:
  regressing DQ on realised VAEP gives R² < 0.5.
- **H2.** At player-season level, `|corr(DQ, G+A per 90)| < |corr(VAEP, G+A per 90)|`
  **and** DQ achieves split-half reliability ≥ 0.5.
  *The second clause is essential: pure noise would also be uncorrelated with everything.*
- **H3.** DQ from 360 freeze frames correlates ≥ 0.7 with DQ from full tracking on the same
  decisions in the DFL benchmark.

---

## 6. Existing approaches and research gaps

### 6.1 Three generations of action valuation

| Generation | Representative work | What it does | Limitation |
|---|---|---|---|
| **1. Value the played action** | xT (Singh, 2019); VAEP (Decroos et al., 2019) | Scores the realised transition | No notion of the action set |
| **2. Reason about alternatives** | EPV (Fernández et al., 2021); un-xPass (Robberechts et al., 2023); RL recommendation (Rahimian et al., 2022) | Values unplayed options over a surface | Needs tracking data, or is pass-only |
| **3. Generative counterfactuals** | TacticAI (Wang et al., 2024); MCPS (Kang and Narasimhan, 2026) | Simulates alternative futures | Needs high-fidelity tracking; heavy compute |

### 6.2 The original proposal's gap claim does not survive

The project proposal states that no published model compares the action taken against the
alternatives available. **This is not accurate.** In particular:

- **un-xPass** (Robberechts, Van Roy and Davis, KDD 2023) trains pass-**selection**,
  pass-**success** and pass-**value** models on **StatsBomb 360 data** — the same data this
  project proposed to use — and scores a chosen pass against modelled alternatives. It is
  open source under Apache-2.0.
- **EPV** (Fernández, Bornn and Cervone, 2021) produces full-pitch value surfaces and
  explicitly discusses identifying the best available option.
- **Rahimian et al. (2022)** go further and output an *optimal* ball destination.

Proceeding without engaging with these would be the thesis's single biggest weakness. **The
gap must be restated.**

### 6.3 Gaps that do survive

| # | Gap | Why it is open |
|---|---|---|
| **G1** | Alternative-aware evaluation across the **full action menu** (pass / shot / carry / retain) | un-xPass is pass-only; a pass model cannot say "he should have shot" |
| **G2** | **Outcome-independence as a measured property**, not an assertion | No work found reports correlation with realised outcome as a validation target |
| **G3** | **Validating a counterfactual estimator against observable ground truth in simulation** | Google Research Football makes this possible; no football decision-quality work found does it |
| **G4** | Quantifying the **cost of partial observability** against full tracking on the same decisions | The CC-BY DFL tracking benchmark only appeared in 2025 |
| **G5** | **Cross-domain generalisation** of a decision metric across gender and competition type | The open 360 corpus spans both `[MEASURED]`; no decision-quality work found tests it |

**G3 and G4 are the contribution.** G1 is the technical extension that makes the metric
meaningful; G2 is cheap and directly tests H2; G5 carries ethical as well as scientific
weight.

---

## 7. Dataset investigation

Full detail: [`docs/datasets/dataset_metadata.md`](docs/datasets/dataset_metadata.md).

**The binding requirement** is positions of teammates and opponents *at the instant of the
action*. Without them the feasible action set cannot be constructed at all. This eliminates
most open football data regardless of size.

### 7.1 Acquired and verified on disk (1 December 2026)

| Dataset | Local path | Size | Licence |
|---|---|---|---|
| StatsBomb Open Data (360 subset) | `data/raw/statsbomb/` | 4.59 GB, 1,278 files, 0 failures | StatsBomb Open Data Licence — **attribution mandatory** |
| DFL / IDSSE tracking + events | `data/external/dfl-idsse/` | ~2.6 GB, 22 XML | CC-BY 4.0 |
| Wyscout / Pappalardo events | `data/external/wyscout-pappalardo/` | 923 MB | CC-BY 4.0 |
| Impect Open Data (Bundesliga 23/24) | `data/external/impect-opendata/` | 3.2 GB, 306 matches, 939,200 events | Custom — credit + logo |
| Metrica sample data | `data/external/metrica-sample-data/` | 234 MB | No formal licence — acknowledge source |
| SkillCorner open data | `data/external/skillcorner-opendata/` | 3.6 GB, 20 matches | MIT |

All sizes `[MEASURED]`.

### 7.2 Primary corpus, measured

| Competition | Season | G | Matches | Events | On-ball | Shots | Mean visible |
|---|---|---|---|---|---|---|---|
| FIFA World Cup | 2022 | M | 64 | 234,637 | 125,566 | 1,494 | 15.1 |
| Women's World Cup | 2023 | F | 64 | 226,118 | 110,393 | 1,678 | 14.1 |
| UEFA Euro | 2020 | M | 51 | 192,664 | 101,385 | 1,289 | 15.2 |
| UEFA Euro | 2024 | M | 51 | 187,924 | 100,674 | 1,340 | 16.4 |
| La Liga | 2020/21 | M | 35 | 139,030 | 75,282 | 839 | 16.9 |
| 1. Bundesliga | 2023/24 | M | 34 | 137,765 | 73,412 | 916 | 16.5 |
| Ligue 1 | 2022/23 | M | 32 | 129,490 | 70,148 | 851 | 17.5 |
| UEFA Women's Euro | 2025 | F | 31 | 105,658 | 53,953 | 913 | 14.7 |
| UEFA Women's Euro | 2022 | F | 30 | 102,046 | 52,429 | 853 | 13.9 |
| Ligue 1 | 2021/22 | M | 26 | 101,766 | 55,201 | 681 | 17.1 |
| Major League Soccer | 2023 | M | 6 | 21,786 | 11,400 | 146 | 13.9 |
| African Cup of Nations | 2023 | M | 1 | 3,374 | 1,763 | 33 | *1 frame — unusable* |
| **TOTAL** | | | **425** | **1,582,258** | **831,606** | **11,033** | |

All `[MEASURED]`. **The real training sample is 718,275 on-ball actions that carry a
freeze frame (86.4%)** — not 831,606, and not the 1.58M events.

### 7.3 Measured data-quality findings

These were discovered by measurement, not assumed, and each has consequences:

1. **Partial observability.** Mean **8.00 of 11 opponents** visible per frame; only **7.0%
   of frames see all 11**; **14.6% see fewer than 6**.
2. **Gender disparity in coverage.** Women's matches: **7.11 opponents visible, 23.7% of
   frames below 6**. Men's: **8.33 visible, 11.3% below 6**. Broadcast camera coverage is
   systematically worse for women's football. This confounds RQ4 and must be controlled.
3. **One corrupt file upstream.** `three-sixty/3845506.json` (Women's Euro 2022,
   England–Sweden) is malformed in StatsBomb's official repository; re-downloading
   reproduces identical bytes. **Excluded, not repaired.**
4. **AFCON 2023** advertises 360 but contains 1 frame. Exclude.
5. **No velocities** in freeze frames — pitch-control and motion-based models cannot be
   fully reproduced.

### 7.4 Identified, not acquired

- **PFF FC / Gradient Sports 2022 World Cup** — all 64 matches, broadcast tracking + events
  + grades, **free on request** via a form requiring acceptance of Terms of Use. Not
  downloaded: completing a registration form and accepting terms is the student's decision.
  **High value** — it overlaps World Cup fixtures already in the 360 corpus, so the same
  decisions could be observed through two data regimes. *Submit the request in week 1.*
- **SoccerNet** — rejected by design; broadcast CV is a separate thesis.
- **Google Research Football** — a simulator to install, not a dataset to download.

---

## 8. Dataset comparison

| Dataset | Matches | Events / frames | Positional context | Velocities | Licence | Role |
|---|---|---|---|---|---|---|
| StatsBomb 360 | 425 | 718,275 framed on-ball actions | Partial (8.0/11 opp) | ❌ | StatsBomb OD | **Primary** |
| StatsBomb non-360 | 3,809 | ~12.8 GB events | ❌ | ❌ | StatsBomb OD | Components only |
| DFL / IDSSE | 7 | 11,137 events, 25 Hz | **Complete** | ✅ | CC-BY 4.0 | **Benchmark (RQ3)** |
| Wyscout | 1,941 | 3,251,294 events | ❌ | ❌ | CC-BY 4.0 | External validity |
| PFF FC | 64 | tracking + events | Broadcast | ✅ | Terms of Use | Contingency |
| SkillCorner | 20 | broadcast tracking + body pose | Partial | ✅ | MIT | Robustness |
| Impect | 306 | 939,200 events, packing context | ❌ (counts only) | ❌ | Custom | Cross-provider / H2 |
| Metrica | 3 | tracking + events | Complete | ✅ | Acknowledge | Dev/viz |
| GRF simulator | ∞ | synthetic | **Perfect** | ✅ | Apache-2.0 | **Ground truth (O6)** |

**The decisive comparison:** Wyscout holds 4× more events than the entire 360 corpus and is
still unusable for the core model, because it cannot say where the defenders were. Size is
not suitability.

---

## 9. Recommended dataset strategy

**Strategy C — primary corpus plus role-assigned supplements. Nothing is merged into the
training set.**

| Dataset | Role | Answers |
|---|---|---|
| StatsBomb 360 (425 matches) | Train, test, compute DQ, meta-metrics | RQ1, RQ2, RQ4 |
| Google Research Football | Counterfactual ground truth | RQ1 / O6 |
| DFL IDSSE (7 matches) | Occlude full tracking, compare | RQ3 / O7 |
| Wyscout + StatsBomb non-360 | xT / value component transfer | External validity |
| **Impect (306 matches)** | Cross-provider check on Bundesliga 23/24; third-party `pxT` for the independence test | RQ2 / H2 |
| SkillCorner, Metrica | Alternative tracking formats | Robustness |
| PFF FC (if granted) | RQ3 at 64-match scale | RQ3 |

**Strategy A (single dataset) rejected:** leaves RQ3 unmeasurable and the counterfactual
unvalidated. **Strategy B (merge everything) rejected:** Wyscout lacks the binding
requirement, coordinate systems and event taxonomies differ, event densities differ by
roughly 2× (StatsBomb ~3,557/match vs Wyscout ~1,675/match `[MEASURED]`), and harmonisation
error would be inseparable from the research effect. Full argument in
[`research/dataset_analysis.md`](docs/research/dataset_analysis.md).

---

## 10. Data splits

| Split | Content | Purpose |
|---|---|---|
| Train | WC 2022, Euro 2020, La Liga 20/21, Ligue 1 21/22 | Fit all models |
| Validation | Ligue 1 22/23 | Hyperparameters |
| Test (in-domain) | Euro 2024, Bundesliga 23/24 | Headline results — strictly later in time |
| Test (cross-domain) | WWC 2023, Women's Euro 2022 & 2025 | **RQ4** |
| Excluded | AFCON 2023, match 3845506, MLS 2023 | Documented |

Splits are **by match**, never by action. The in-domain test set is strictly later in time
than training.

---

## 11. Preprocessing methodology

1. **Ingest** raw JSON verbatim. `data/raw/` is read-only; nothing is modified in place.
2. **Convert to SPADL** via `socceraction` for provider independence and baseline
   comparability.
3. **Join 360 frames** on `event_uuid`. Record per action: number of visible teammates,
   number of visible opponents, and whether the `visible_area` polygon covers the relevant
   region. **These become data-quality covariates, not silent omissions.**
4. **Construct the feasible action set 𝒜(s)**:
   - *Pass* — each visible teammate, plus a grid of open-space destinations
   - *Shot* — always available, valued by the 360-aware xG model
   - *Carry* — reachable destinations within a plausible radius
   - *Retain* — hold possession
5. **Features** per (state, candidate): distance/angle to goal, pass distance/angle,
   opponents in the passing lane, distance to nearest opponent at origin and destination,
   defensive-line position, score state, period, time, and the visibility covariates.
6. **Persist** to Parquet in `data/processed/`, partitioned by competition-season.

### Leakage controls (non-negotiable)

- **Split by match**, never by action — actions within a possession are heavily correlated.
- **Temporal ordering** — test matches strictly later than training matches.
- **`GroupKFold` with match ID** for hyperparameter search; final strictly-temporal holdout.
- **No post-action features** — nothing observed after the action, including
  `pass_outcome` or any possession-level aggregate.
- **No player-identity features.** A model that learns "elite players' passes are good" and
  then rates elite players highly is circular. Identity enters only at aggregation.
- **Cross-dataset duplicate check** by date + team pair.

---

## 12. Recommended models

Full justification: [`research/model_comparison.md`](docs/research/model_comparison.md).

### Is ML necessary?

Partly. The geometry — enumerating candidate passes, computing lanes — is pure
trigonometry and needs no learning. Learning is required for exactly three quantities:
`P(success | s, a)`, the reference policy `π_ref(a | s)`, and the state value `V(s)`.
Deep learning is **optional** and must beat a tabular baseline to justify itself.

### The ladder

| Tier | Model | Role | Compute |
|---|---|---|---|
| 0 | Realised outcome (G+A/90) | Straw-man baseline | Trivial |
| 0 | xT grid + value iteration | Transparent state value; interpretable fallback | Trivial |
| 0 | VAEP via `socceraction` (XGBoost) | Published reproducible baseline | CPU, minutes–hours |
| 1 | 360-aware xG (GBM) | Makes the *shoot* option comparable | CPU, minutes |
| 2 | **Selection / success / value models over the candidate set (XGBoost or LightGBM)** | **Core contribution (G1)** | CPU |
| 3 | SoccerMap-style FCN (PyTorch) | Advanced comparator — *stretch* | GPU |
| 4 | Fitted-Q on the simulator | Ground-truth validation only (O6) | CPU |

**Decision rule.** `Q̂(s,a) = P(succ)·V(s′_succ) + (1−P(succ))·V(s′_fail)`, and

> **DQ(s,a) = Q̂(s,a) − E_{a′∼π_ref}[Q̂(s,a′)]**

### Correcting the proposal's definition

The proposal defines DQ as `V(chosen) − V(best alternative)`. **This should be changed
before any code is written.** Taking the max over a menu of *noisy* estimates is biased
upward, so almost every decision scores negative. The earlier prototype for this project
exhibited exactly this. Kang and Narasimhan (2026) reach the same conclusion independently
and score against the **mean and percentiles**. Report `mean` (primary), `p75`, and `max`
(only to demonstrate the bias).

### The main internal-validity threat

Success and value models are trained **only on played actions** and applied to **unplayed
candidates** — covariate shift, because players do not choose at random. Treatment, in
order of strength: (1) restrict candidates to regions with training support and report the
out-of-support fraction; (2) propensity weighting by the selection model; (3) **measure the
bias directly in the simulator (O6)**.

### Explicitly rejected

Transformer/LLM event models (answer a different question, destroy interpretability);
computer vision from broadcast (separate thesis); a single end-to-end "decision network"
(unvalidatable — the decomposition exists precisely so each part *is* validatable);
training the core model on all 4,235 StatsBomb matches (3,809 have no frames).

---

## 13. Evaluation methodology and metrics

### 13.1 Components — these *do* have ground truth

| Component | Metrics |
|---|---|
| Pass success | ROC-AUC, **Brier**, calibration curve |
| xG | Log-loss, Brier, calibration-in-the-large |
| Selection | Top-k accuracy, cross-entropy |
| State value | Correlation with realised possession outcome |

Calibration matters more than ranking: a miscalibrated success model corrupts every
downstream `Q̂`.

### 13.2 The metric itself — no ground truth, so use meta-metrics

Following **Franks et al. (2016)**:

| Meta-metric | Procedure | Target |
|---|---|---|
| **Discrimination** | Split each player's actions at random into halves, correlate, repeat 20× | DQ split-half r ≥ 0.5 |
| **Stability** | Correlate player DQ across halves of a competition and across seasons | Report; no threshold pre-asserted |
| **Independence** | Correlate DQ against VAEP, xT, G+A/90 | Low — this is **H2** |

### 13.3 Counterfactual validation — the novel part

- **Simulator ground truth (O6).** In Google Research Football, snapshot a state, execute
  each candidate action, roll out *N* times, measure empirical value → **true Q(s,a)**.
  Then run the estimator on the same states using only 360-equivalent information and
  report rank correlation against truth. *This is the only direct validation of the
  estimator available, and it is the thesis's distinguishing move.*
- **Partial-observability benchmark (O7).** On the 7 DFL matches, compute DQ from full
  25 Hz tracking and from an artificially occluded view mimicking the 360 visible area;
  report the degradation. This measures the cost of the project's central compromise.
- **Expert preference test (optional).** Following TacticAI's design, present matched
  decision pairs to football-knowledgeable judges. **Requires human-participant ethics
  approval** — scope only if time permits.

### 13.4 Ablations

Reference policy (mean / p75 / max) · action types (pass-only vs full menu) · freeze-frame
features on/off · model family (GBM vs FCN) · temporal vs random split (reported to
*demonstrate* the leakage effect).

### 13.5 Error analysis

Stratify by pitch zone, visible-opponent count, action type, score state and position. The
known failure mode from the earlier prototype — **defenders and goalkeepers scoring highest
because safe play is low-variance** — must be analysed and either corrected by
role-conditioned normalisation or reported honestly.

**Never report:** accuracy on imbalanced outcomes; "the model says player X is best" as
validation; or a claim that one model beats another without intervals across matches.

---

## 14. System architecture

Five layers, each with a single responsibility. Nothing is included for decoration.

```mermaid
flowchart TB
    subgraph ACQ["1 · Acquisition (scripts/)"]
        SB["StatsBomb Open Data<br/>425 matches · 360 frames"]
        DFL["DFL/IDSSE<br/>7 matches · 25 Hz tracking"]
        WY["Wyscout/Pappalardo<br/>1,941 matches · 3.25M events"]
        GRF["Google Research Football<br/>simulator"]
    end

    subgraph STORE["2 · Storage"]
        RAW[("data/raw/<br/>immutable")]
        EXT[("data/external/")]
        PROC[("data/processed/<br/>Parquet")]
    end

    subgraph PREP["3 · Preprocessing"]
        SPADL["SPADL conversion<br/>(socceraction)"]
        JOIN["Join 360 frames<br/>on event_uuid · 86.4%"]
        MENU["Feasible action set A(s)<br/>pass / shot / carry / retain"]
        FEAT["Features + visibility covariates"]
    end

    subgraph MODEL["4 · Modelling"]
        XT["xT surface<br/>value iteration"]
        XG["360-aware xG"]
        VAEP["VAEP baseline"]
        SEL["Selection model<br/>pi_ref(a|s)"]
        SUC["Success model<br/>P(succ|s,a)"]
        VAL["Value model<br/>V(s'|s,a)"]
        Q["Q(s,a) estimator"]
        DQ["DQ = Q(s,a) − E[Q(s,a')]"]
    end

    subgraph EVAL["5 · Evaluation"]
        COMP["Component metrics<br/>Brier · AUC · calibration"]
        META["Meta-metrics<br/>discrimination · stability · independence"]
        SIM["Simulator ground truth<br/>rank corr vs true Q"]
        OCC["Occlusion benchmark<br/>full vs 360-equivalent"]
        CROSS["Cross-domain<br/>men ↔ women"]
    end

    subgraph OUT["6 · Outputs"]
        VIZ["Pitch visualisations<br/>mplsoccer"]
        REP["Tables · ablations · error analysis"]
        THESIS["Thesis"]
    end

    SB --> RAW
    DFL --> EXT
    WY --> EXT
    RAW --> SPADL --> JOIN --> MENU --> FEAT --> PROC
    EXT --> PROC
    PROC --> XT & XG & VAEP & SEL & SUC & VAL
    XT --> VAL
    XG --> VAL
    SEL --> DQ
    SUC --> Q
    VAL --> Q
    Q --> DQ
    DQ --> META & CROSS
    SEL & SUC & VAL --> COMP
    GRF --> SIM
    Q --> SIM
    EXT --> OCC
    DQ --> OCC
    VAEP --> META
    COMP & META & SIM & OCC & CROSS --> REP
    DQ --> VIZ
    REP & VIZ --> THESIS
```

### Component responsibilities

| Layer | Responsibility | Why it exists |
|---|---|---|
| **Acquisition** | Idempotent, logged downloads; record failures | Reproducibility; raw data must be re-fetchable |
| **Storage** | `raw/` immutable, `external/` third-party, `processed/` derived | Prevents silent modification of source data |
| **Preprocessing** | SPADL conversion, frame join, action-menu construction | The menu is the research; it is isolated so its design choices can be ablated |
| **Modelling** | Three component models composed into `Q̂`, then `DQ` | Decomposition is what makes each part separately validatable |
| **Evaluation** | Components, meta-metrics, simulator, occlusion, cross-domain | No single evaluation suffices when the target is unobservable |
| **Outputs** | Visualisations and result tables | Interpretability is an explicit project goal |

**No API, database server, frontend, container orchestration or cloud deployment is
proposed.** This is a research prototype. A Streamlit viewer for inspecting individual
decisions is the *only* optional UI, justified solely because visual inspection of
counterfactual menus is a genuine analysis need. Adding a web stack would be complexity
without academic justification.

---

## 15. Technology stack

| Category | Tool | Justification |
|---|---|---|
| Language | Python 3.12 | Ecosystem; matches existing prototype |
| Data | pandas, NumPy, **PyArrow/Parquet** | Parquet because 718k actions × many candidates each is too large for CSV |
| Football-specific | **`socceraction`** (SPADL + VAEP) | Published, open source. Re-implementing VAEP would waste weeks and introduce bugs |
| Tracking I/O | **`kloppy`** | Reads the DFL/Sportec XML and SkillCorner formats; avoids writing three parsers |
| ML | scikit-learn, **XGBoost / LightGBM** | State of the art for tabular data at this scale; CPU-feasible |
| Interpretability | **SHAP** | Interpretability is an explicit project goal, not decoration |
| DL (stretch) | PyTorch | Only for the Tier-3 SoccerMap comparator |
| Simulator | **`gfootball`** | The only environment with observable counterfactuals |
| Stats | statsmodels, SciPy | Calibration, correlation, bootstrap intervals |
| Visualisation | **mplsoccer**, matplotlib | Pitch plots |
| Experiment tracking | **MLflow** *or* a plain CSV log | Many model × split × ablation combinations; manual tracking will fail. A CSV log is acceptable if MLflow is friction |
| Testing | pytest | Leakage controls must be *tested*, not assumed |
| Lint / types | ruff, mypy | Consistent style; catch path and dtype errors early |
| Environment | **`uv`** + `pyproject.toml` + `uv.lock`, Python pinned to 3.12 | Fully reproducible resolution; `uv sync` recreates the environment exactly |
| Version control | Git | Project is its own repo; data gitignored (§22) |

---

## 16. Hardware and computational requirements

| Tier | Requirement | Feasible on a laptop? |
|---|---|---|
| 0–2 (core) | CPU, 16 GB RAM, ~20 GB disk | **Yes** |
| 3 (SoccerMap FCN) | GPU ≥ 8 GB | No — drop if unavailable |
| 4 (simulator) | CPU; `gfootball` build is the friction | Yes, but verify the build in week 1 |

Current disk use: **~15 GB of datasets** `[MEASURED]`. The project is **not compute-bound**
— it is bound by the validation design, which is the right place for a research thesis to
be bound.

---

## 17. Technical challenges

| # | Challenge | Severity | Mitigation |
|---|---|---|---|
| C1 | **Counterfactual has no ground truth** | Critical | Simulator validation (O6) + meta-metrics (O5) |
| C2 | **Covariate shift** — models trained on played actions, applied to unplayed ones | Critical | Support restriction, propensity weighting, simulator measurement |
| C3 | **Partial observability** — 8.0/11 opponents visible | High | Measure it (O7); visibility as covariate, not a silent omission |
| C4 | **Maximisation bias** in the reference | High | Distributional reference; ablate |
| C5 | Action-menu design drives every result | High | Treat as an ablation dimension; document every choice |
| C6 | No velocities in freeze frames | Medium | Scope out motion models; state as a limitation |
| C7 | Data leakage across possessions/matches | Medium | Match-level grouping, temporal splits, **unit tests** |
| C8 | `gfootball` build friction | Medium | Verify week 1; Strategy C minus simulator still works |
| C9 | Role bias — defenders score highest | Medium | Role-conditioned normalisation, or report honestly |
| C10 | Scope overrun | Medium | Tiered ladder; Tiers 0–2 are a complete thesis |

---

## 18. Ethical considerations

1. **No public ranking of named individuals.** Report aggregates and anonymised results;
   named players only in clearly-labelled illustrative case studies.
2. **Measurement validity.** A DQ score reflects a model's view of a *partially observed*
   state. It is not a measure of a player's intelligence or worth, and the thesis must say
   so plainly.
3. **Measured data inequity.** Women's matches have systematically worse freeze-frame
   coverage (**7.11 vs 8.33 opponents visible; 23.7% vs 11.3% of frames below 6**
   `[MEASURED]`). Any metric applied across both will be **differentially noisy**, and
   reporting it as a football difference rather than a data difference would be a real
   harm. This is a finding, not a footnote.
4. **Employment consequences.** Metrics of this kind feed recruitment decisions that affect
   livelihoods. The limitations chapter must address misuse directly.
5. **Human participants.** The desk-based study needs no ethics approval. The optional
   expert-preference test **does**.
6. **Licensing.** StatsBomb attribution is mandatory; CC-BY datasets require citation. See
   `docs/datasets/dataset_metadata.md` §3.

---

## 19. Project limitations

Stated in advance, not discovered at the end:

1. **The counterfactual is never observed on real data.** Simulation validates the
   *estimator*, not the real-football counterfactual.
2. **Partial observability.** 8.0 of 11 opponents on average; 7.0% of frames complete.
3. **No velocities** — a static snapshot cannot capture momentum or pressing intensity.
4. **No off-ball or defensive decisions** — the metric covers on-ball actions only.
5. **Tournament-weighted** — 261 of 425 matches are international tournaments.
6. **Intent is unobservable.** A pass that looks poor may execute a coached instruction.
   The metric measures choices against a population norm, not against a game plan.
7. **The simulator is not football.** GRF validates the estimation machinery under known
   dynamics; it does not transfer conclusions to real matches.
8. **Single-provider annotation.** Results may partly reflect StatsBomb's conventions.
9. **7-match benchmark.** RQ3's answer will have wide intervals unless PFF access is
   granted.

---

## 20. Implementation phases

| Phase | Weeks | Deliverable | Gate |
|---|---|---|---|
| **P0 Research & design** | 1–2 | This document; data acquired | **Supervisor sign-off — current stage** |
| P1 Data pipeline | 3–4 | SPADL + 360 joined, EDA, leakage tests | Reproducible from raw |
| P2 Baselines | 5–6 | Outcome, xT, VAEP with component metrics | Baselines behave as published |
| P3 Core model | 7–9 | Selection/success/value over the full menu; DQ defined | H1 testable |
| P4 Validation | 10–12 | Franks battery, simulator, occlusion benchmark | H2, H3 testable |
| P5 Analysis | 13–14 | Ablations, error analysis, cross-domain, ethics | — |
| P6 Write-up | 15 | Thesis | — |

**Week-1 actions:** submit the PFF FC access request; verify the `gfootball` build; confirm
`socceraction` loads the downloaded corpus.

**Descoping order:** Tier 3 (SoccerMap) first, then the expert test, then O8 (cross-domain).
**Never drop O5** — the validation battery *is* the contribution.

---

## 21. Expected academic contributions

| # | Contribution | Type |
|---|---|---|
| **1** | A decision-quality metric defined over the **full action menu**, not passes alone (G1) | Technical |
| **2** | **A validation methodology for a metric with no ground truth** — meta-metrics plus simulator ground truth plus an occlusion benchmark (G2, G3) | **Methodological — the primary contribution** |
| **3** | The **first measurement of what partial observability costs** a counterfactual football metric, against CC-BY full tracking (G4) | Empirical |
| **4** | A **cross-domain generalisation study** of a decision metric across gender and competition type (G5) | Empirical |
| **5** | A **measured account of data inequity** between men's and women's open football data, with its statistical consequences | Empirical / ethical |
| **6** | A reproducible open pipeline over 425 matches with documented data-quality defects | Engineering |

**Contributions 2 and 3 are what distinguish this from a re-implementation of un-xPass.**

---

## 22. Repository layout and reproducibility

```text
beyond-the-result/
├── CONTEXT.md                  # ← this file: the single source of truth
├── AGENTS.md                   # rules for AI coding agents and contributors
├── PROGRESS.md                 # task log, current status, next steps
├── README.md                   # orientation, install, how to run
├── pyproject.toml              # dependencies + tooling config (uv-managed)
├── uv.lock                     # fully pinned, reproducible resolution
├── .python-version             # 3.12
├── .env.example                # every environment variable, documented
├── .gitignore
│
├── src/beyond_the_result/      # the installable package — all reusable code
│   ├── config.py               # paths + settings; ONLY place that knows the layout
│   ├── data/                   # ingestion: StatsBomb, DFL, Wyscout, Impect; SPADL
│   ├── features/               # feasible action set A(s) + feature extraction
│   ├── models/                 # xT, xG, selection / success / value, DQ
│   ├── evaluation/             # component metrics, meta-metrics, validation
│   └── viz/                    # pitch plots (mplsoccer)
│
├── scripts/                    # thin CLI entry points; no logic lives here
│   ├── fetch_statsbomb_360.py  # idempotent acquisition of the primary corpus
│   ├── profile_datasets.py     # regenerates the measured inventory tables
│   └── measure_visibility.py   # regenerates the partial-observability figures
│
├── data/                       # ~15 GB — gitignored, reproducible
│   ├── raw/statsbomb/          # IMMUTABLE first-party download (4.3 GB)
│   ├── external/               # IMMUTABLE third-party (DFL, Wyscout, Impect,
│   │                           #   SkillCorner, Metrica — 11 GB)
│   ├── interim/                # intermediate artefacts, safe to delete
│   ├── processed/              # analysis-ready Parquet, partitioned by comp-season
│   └── metadata/               # small derived profiles (committed)
│
├── docs/
│   ├── datasets/dataset_metadata.md     # inventory, licences, measured limitations
│   └── research/
│       ├── literature_review.md
│       ├── dataset_analysis.md
│       ├── dataset_discovery_catalogue.md
│       ├── model_comparison.md
│       └── methodology.md
│
├── configs/                    # experiment configuration (YAML), as it accrues
├── notebooks/                  # exploratory analysis only — never the pipeline
├── reports/figures/            # generated figures
└── tests/                      # pytest; leakage controls MUST be tested here
```

### Layout rules

1. **`data/raw/` and `data/external/` are read-only.** Nothing in the codebase writes
   there. Derived data goes to `interim/` (scratch) or `processed/` (analysis-ready).
2. **No module hard-codes a path.** Everything resolves through
   `beyond_the_result.config.paths`, so the layout can change in one place and
   `BTR_DATA_DIR` can relocate 15 GB without touching code.
3. **Logic lives in `src/`, not in `scripts/` or notebooks.** Scripts are thin wrappers so
   that behaviour is importable and testable.
4. **Notebooks are exploratory only.** Anything that produces a thesis number must be a
   module with a test.

### Environment

Managed with **uv**. Python is pinned to 3.12 by `.python-version`; `uv.lock` pins every
transitive dependency, so `uv sync` reproduces the environment exactly.

```bash
uv sync                       # create .venv and install everything (incl. dev tools)
uv run pytest                 # run the test suite
uv run python scripts/...     # run anything inside the environment
```

Optional extras, installed only when needed: `--extra deep` (PyTorch, Tier 3),
`--extra sim` (Google Research Football, objective O6), `--extra notebooks`.

### There is no database — deliberately

Processed data is **Parquet on disk**, partitioned by competition-season, read directly by
pandas/PyArrow. A database server would add operational complexity with no analytical
benefit for a single-user, batch, read-mostly workload. If ad-hoc SQL over the processed
tables becomes useful, the right answer is **DuckDB querying the Parquet files in place** —
an embedded library, no server, no migrations. That is a one-line dependency to add later
if a real need appears; it is not added speculatively.

### Resolved environment issues

- The project is now its own Git repository (previously the enclosing repo was rooted at
  `/home/keen-alise`, which would have tracked the entire home folder).
- Dataset payloads and the three nested clones in `data/external/` are gitignored and
  untracked; they were previously tracked as stale gitlinks with no `.gitmodules`.

### Outstanding

- **The project directory name ends in two trailing spaces** and reads `footall`
  (`Onball footall decision analysis  `). This still causes path quoting bugs across
  tools. Rename it; nothing in the codebase depends on the name.
- `.git` holds unreachable loose objects from pre-`.gitignore` staging; `git gc
  --prune=now` reclaims the space.

---

## 23. Relationship to the original proposal

| Proposal position | Status | Reason |
|---|---|---|
| Problem framing, outcome bias motivation | **Kept** | Sound and well-grounded |
| "No existing model compares against alternatives" | **Corrected** | un-xPass, EPV and Rahimian et al. all do (§6.2) |
| `DQ = V(chosen) − V(best alternative)` | **Changed** | Maximisation bias; use a distributional reference (§12) |
| Data: top-5 European leagues, all five | **Changed** | Open 360 data does not cover five full league seasons. Actual corpus: 425 matches across 12 competition-seasons including women's football |
| Data: event data + FootballData.co.uk odds | **Changed** | Odds add nothing to a decision-level counterfactual; dropped as unjustified complexity |
| Validation: "informally watch match footage" | **Changed** | Replaced with meta-metrics, simulator ground truth and an occlusion benchmark |
| xT, VAEP, SoccerMap as foundations | **Kept** | Correct choices |
| Ethics designed in from the start | **Kept and strengthened** | Now supported by a measured finding (§18.3) |
| Optional SoccerMap-inspired network | **Kept as stretch (Tier 3)** | Must beat the tabular baseline to justify itself |

---

## 24. Verified reference list

1. Baron, J. and Hershey, J.C. (1988) 'Outcome bias in decision evaluation', *J. Personality and Social Psychology*, 54(4), pp. 569–579. DOI: 10.1037/0022-3514.54.4.569
2. Bassek, M., Rein, R., Weber, H. and Memmert, D. (2025) 'An integrated dataset of spatiotemporal and event data in elite soccer', *Scientific Data*, 12, 195. DOI: 10.1038/s41597-025-04505-y
3. Decroos, T., Bransen, L., Van Haaren, J. and Davis, J. (2019) 'Actions speak louder than goals: valuing player actions in soccer', *KDD '19*, pp. 1851–1861. DOI: 10.1145/3292500.3330758
4. Duke, A. (2018) *Thinking in Bets*. New York: Portfolio/Penguin.
5. Fernández, J. and Bornn, L. (2020) 'SoccerMap: a deep learning architecture for visually-interpretable analysis in soccer', *ECML PKDD 2020*, pp. 491–506. DOI: 10.1007/978-3-030-67670-4_30
6. Fernández, J., Bornn, L. and Cervone, D. (2021) 'A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions', *Machine Learning*, 110(6), pp. 1389–1427. DOI: 10.1007/s10994-021-05989-6
7. Franks, A.M., D'Amour, A., Cervone, D. and Bornn, L. (2016) 'Meta-analytics: tools for understanding the statistical properties of sports metrics', *JQAS*, 12(4), pp. 151–165. DOI: 10.1515/jqas-2016-0098
8. Kang, A. and Narasimhan, P. (2026) 'Monte Carlo Pass Search: using trajectory generation for 3D counterfactual pass evaluation in football', *CVPR 2026 CVSports Workshop*. arXiv: 2606.11120
9. Kurach, K. et al. (2020) 'Google Research Football: a novel reinforcement learning environment', *AAAI*, 34(04), pp. 4501–4510. arXiv: 1907.11180
10. Liu, G. and Schulte, O. (2018) 'Deep reinforcement learning in ice hockey for context-aware player evaluation', *IJCAI-18*, pp. 3442–3448. DOI: 10.24963/ijcai.2018/478
11. Pappalardo, L. et al. (2019) 'A public data set of spatio-temporal match events in soccer competitions', *Scientific Data*, 6, 236. DOI: 10.1038/s41597-019-0247-7
12. Rahimian, P., Van Haaren, J., Abzhanova, T. and Toka, L. (2022) 'Beyond action valuation: a deep reinforcement learning framework for optimizing player decisions in soccer', *MIT SSAC 2022*.
13. Rahimian, P., Van Haaren, J. and Toka, L. (2024) 'Towards maximizing expected possession outcome in soccer', *Int. J. Sports Science & Coaching*. DOI: 10.1177/17479541231154494
14. Rahimian, P. et al. (2024) 'In-game soccer outcome prediction with offline reinforcement learning', *Machine Learning*, 113, pp. 7393–7419. DOI: 10.1007/s10994-024-06611-1
15. Robberechts, P., Van Roy, M. and Davis, J. (2023) 'un-xPass: measuring soccer player's creativity', *KDD '23*. DOI: 10.1145/3580305.3599924
16. Singh, K. (2019) 'Introducing Expected Threat (xT)'. <https://karun.in/blog/expected-threat.html>
17. Somers, V. et al. (2024) 'SoccerNet game state reconstruction: end-to-end athlete tracking and identification on a minimap', *CVPR 2024 CVSports Workshop*.
18. Spearman, W. (2018) 'Beyond expected goals', *MIT SSAC 2018*.
19. Van Roy, M., Robberechts, P., Yang, W.-C., De Raedt, L. and Davis, J. (2021) 'Leaving goals on the pitch: evaluating decision making in soccer', *MIT SSAC 2021*. arXiv: 2104.03252
20. Wang, Z. et al. (2024) 'TacticAI: an AI assistant for football tactics', *Nature Communications*, 15, 1906. DOI: 10.1038/s41467-024-45965-x

`[UNVERIFIED]` Davis, J. et al. (2022) 'Evaluating sports analytics models: challenges,
approaches, and lessons learned' — PDF located at KU Leuven, exact venue and pagination not
confirmed from a publisher record.

---

## 25. Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-01 | Document created at v1.0 | Phase 1 research complete |
| 2026-12-03 | **Project restructured.** `datasets/` → `data/` (+`interim/`, `metadata/`); research docs → `docs/research/`; inventory → `docs/datasets/`; `docs/context.md` → root `CONTEXT.md`. Added `src/beyond_the_result/` package with `config.py` as the single path authority, plus `tests/`, `configs/`, `notebooks/`, `reports/`. Environment moved to **uv** (`pyproject.toml` + `uv.lock`, Python 3.12, 134 packages). Added `AGENTS.md`, `PROGRESS.md`, `.env.example`; rewrote `README.md` and `.gitignore`. Untracked dataset payloads and stale gitlinks. | Establish a maintainable, reproducible foundation before any modelling work. No research decision changed. |
| 2026-12-03 | Added Impect Open Data (306 matches, 939,200 events) as a cross-provider / H2 source; corrected SkillCorner from 10 to 20 matches; added `research/dataset_discovery_catalogue.md` | Multi-repository dataset sweep (HF, Zenodo, OpenML, figshare, PwC, Kaggle, curated aggregators). Core strategy unchanged — Impect lacks opponent coordinates so cannot train the core model |

Any change to datasets, models, research questions or evaluation design must be recorded
here with a reason, per the project's working agreement.
