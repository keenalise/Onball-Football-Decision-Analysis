# Research Methodology

**Project:** Beyond the Result — Evaluating the Decision-Making Quality of Football Players
**Version:** 1.0 — 1 December 2026

---

## 1. Problem definition

Let a game-state at the instant player *p* receives or controls the ball be *s*. The player
selects an action *a* from a state-dependent feasible set 𝒜(s) — pass to a teammate,
shoot, carry into space, or retain. Let *V(s)* be the expected value of the state to the
player's team, measured on a goal-probability scale.

Existing metrics score the **realised transition**: VAEP(a) ≈ V(s′) − V(s), where s′ is
the state that actually followed. This conflates two things the thesis wants separated:

- **Decision quality** — was *a* a good selection given 𝒜(s) and what was knowable at *s*?
- **Execution and luck** — did *a* come off?

**Formal statement.** Define an action-value function Q(s,a) = 𝔼[V(s′) | s, a], the
expected value of choosing *a*, taken over execution noise and opponent response. Decision
quality is a functional of Q(s,·) evaluated at the chosen action relative to the
distribution over the feasible set:

> **DQ(s,a) = Q(s,a) − 𝔼_{a′∼π_ref(·|s)}[Q(s,a′)]**

where π_ref is a **reference policy** — what a typical player would do in state *s*.

### 1.1 Why the reference is the mean, not the maximum

The proposal defines decision quality as `V(chosen) − V(best alternative)`. **This is the
wrong estimator and should be changed before any code is written.** Three reasons:

1. **Maximisation bias.** Q̂(s,a′) is a *noisy estimate*. max over a menu of noisy
   estimates is biased upward by roughly the scale of the estimation error, so
   `Q̂(chosen) − max_a′ Q̂(a′)` is systematically negative. The earlier prototype for this
   project observed exactly this: almost all decisions scored negative.
2. **It is not what "a good decision" means.** A decision is good if it beats what a
   reasonable player would have done, not if it is globally optimal. Holding every player
   to the global optimum makes the metric uninformative.
3. **Published precedent.** Kang and Narasimhan (2026) independently reach the same
   conclusion and score against the **mean and percentiles** of the counterfactual
   distribution rather than its maximum.

**Decision.** Report DQ against three references and treat the choice as an ablation:
`mean` (primary), `p75` (ambition-adjusted), and `max` (reported only to demonstrate the
bias, not as the headline metric).

---

## 2. Research questions and objectives

### Research questions

- **RQ1.** Can an action-value function estimated from partially-observed freeze-frame data
  rank the feasible actions in a game-state accurately enough to support a decision-quality
  score?
- **RQ2.** Is the resulting decision-quality metric **statistically distinguishable** from
  existing outcome-anchored metrics (VAEP, xT, goals+assists) in the sense of Franks et al.
  (2016) — i.e. does it carry independent information, and is it discriminative and stable?
- **RQ3.** How much accuracy is lost by estimating the feasible action set from StatsBomb
  360 freeze frames (mean ≈ 18.7 of 22 players visible) rather than from full 25 Hz
  tracking of all 22?
- **RQ4.** Does the metric transfer across domains — trained on men's international
  football, applied to women's football and to domestic league play — or does it encode
  domain-specific style?
- **RQ5.** What ethical risks arise from publishing per-player decision scores, and what
  reporting practices mitigate them?

### Objectives

| # | Objective | Maps to |
|---|---|---|
| O1 | Build a reproducible pipeline from raw StatsBomb event + 360 data to SPADL actions with freeze-frame context | RQ1 |
| O2 | Implement and benchmark baselines: xT, VAEP (via `socceraction`), and a naive outcome metric | RQ2 |
| O3 | Estimate selection, success and value models over the feasible action set, across **all four action types** | RQ1 |
| O4 | Define DQ with a distributional reference; run the reference-choice ablation | RQ1 |
| O5 | Validate with the Franks meta-metric battery: discrimination, stability, independence | RQ2 |
| O6 | Validate the counterfactual estimator in Google Research Football, where counterfactuals are observable | RQ1 |
| O7 | Quantify partial-observability cost against the DFL 25 Hz tracking benchmark | RQ3 |
| O8 | Run cross-domain generalisation tests (men↔women, tournament↔league) | RQ4 |
| O9 | Error analysis, limitations, ethical framework and reporting protocol | RQ5 |

### Hypotheses (restated to be falsifiable)

- **H1.** The distribution of DQ over on-ball actions has non-trivial spread, and DQ is
  **not** recoverable from the realised outcome alone: regressing DQ on realised VAEP
  yields R² < 0.5.
  *Falsified if* DQ is near-deterministic in realised outcome.
- **H2.** At player-season level, |corr(DQ, goals+assists per 90)| < |corr(VAEP, goals+assists per 90)|,
  **and** DQ achieves split-half reliability ≥ 0.5 — i.e. it is different *and* it is
  measuring something real rather than noise.
  *This second clause is essential:* a metric that is pure noise would also be uncorrelated
  with everything, so low correlation on its own proves nothing.
- **H3.** DQ estimated from 360 freeze frames correlates ≥ 0.7 with DQ estimated from full
  tracking on the same decisions in the DFL benchmark matches.
  *Falsified if* partial observability destroys the ranking.

---

## 3. Research design

Quantitative, computational, **desk-based** — all data is secondary, publicly licensed,
and involves no human participants, so no ethics approval beyond the standard institutional
self-assessment is required. Development follows two-week sprints.

The design is **comparative and ablative** rather than single-model: the thesis
contribution rests on the comparison between approaches and on the validation battery, not
on any single model achieving a headline number.

---

## 4. Data strategy

**Strategy C — primary dataset plus supplementary roles.** See `dataset_analysis.md` for
the full justification and the comparison against Strategies A and B.

| Role | Dataset | Use |
|---|---|---|
| **Primary (train + test)** | StatsBomb Open Data, 360 subset — 426 matches | Model fitting, DQ computation, meta-metric validation |
| **Benchmark (RQ3)** | DFL/IDSSE — 7 Bundesliga matches, 25 Hz tracking + synced events, CC-BY 4.0 | Measure error introduced by partial observability |
| **Ground truth (RQ1/O6)** | Google Research Football simulator | Counterfactuals are *observable*; validate the estimator itself |
| **External validity** | StatsBomb non-360 events (3,809 further matches); Pappalardo/Wyscout (1,941 matches, 3.25M events) | Test whether xT/VAEP components transfer; scale checks |
| **Supplementary tracking** | Metrica (3 matches), SkillCorner (10 matches) | Sanity checks, visualisation, alternative tracking formats |

**Not used, and why:** SoccerNet (video) — the computer-vision pipeline to extract
positions from broadcast is a thesis in itself and adds a large error source upstream of
the actual research question. PFF FC 2022 World Cup (64 matches, tracking + events, free on
request) — **flagged as high-value contingency**: if the access request is granted it
would substantially strengthen RQ3 by replacing a 7-match benchmark with a 64-match one.
Submit the request early; do not make the plan depend on it.

---

## 5. Preprocessing pipeline

1. **Ingest** raw StatsBomb JSON verbatim; never modify files in `datasets/raw/`.
2. **Convert to SPADL** using `socceraction` so that actions are provider-independent and
   the VAEP baseline is directly comparable.
3. **Join 360 freeze frames** to events on `event_uuid`. Record, per action, the number of
   visible players and whether the `visible_area` polygon covers the relevant pitch region
   — this becomes a **data-quality covariate**, not something to silently ignore.
4. **Derive the feasible action set 𝒜(s)** per on-ball action:
   - *Pass* candidates: each visible teammate, plus a grid of open-space destinations.
   - *Shot* candidate: always present, valued by the xG model.
   - *Carry* candidates: reachable destinations within a plausible radius.
   - *Retain*: hold possession, value from the state-value function.
5. **Feature extraction** per (state, candidate action): distance and angle to goal, pass
   distance and angle, number of opponents in the passing lane (from the freeze frame),
   distance to nearest opponent at origin and destination, defensive-line position, game
   state (score, period, time), and the visibility covariate from step 3.
6. **Persist** to Parquet in `datasets/processed/`, partitioned by competition-season.

### Leakage control — the critical section

Event data is sequential and heavily autocorrelated within a possession, within a match,
and within a player's season. Naive random k-fold splitting leaks in at least four ways.
Controls:

- **Split by match, never by action.** All actions from one match live in exactly one fold.
- **Temporal split.** Test matches are strictly later than training matches. Within
  tournaments, split by matchday/round.
- **Grouped CV.** Use `GroupKFold` with match ID as the group for hyperparameter search;
  report a final strictly-temporal holdout.
- **No outcome features.** The feature set must contain nothing observed *after* the action
  — including `pass_outcome`, the receiver's identity when the pass failed, or any
  possession-level aggregate computed over the whole possession.
- **Player-identity leakage.** Do **not** include player ID as a feature. A model that
  learns "Kevin De Bruyne passes are good" and then scores De Bruyne's decisions highly is
  circular. Player identity enters only at the aggregation stage.
- **Cross-dataset leakage.** When combining competitions, check for overlapping matches
  (e.g. a World Cup fixture present in two sources) by date + team pair.

---

## 6. Modelling plan

See `model_comparison.md` for the full justification of each choice. Summary of the ladder:

| Tier | Model | Role |
|---|---|---|
| 0 | Realised outcome (goals, assists) | Straw-man baseline |
| 0 | xT grid (value iteration) | Transparent state-value baseline |
| 1 | VAEP via `socceraction` (XGBoost) | Published, reproducible action-value baseline |
| 2 | Gradient-boosted selection / success / value models over the candidate set | Main contribution, interpretable |
| 3 | SoccerMap-style FCN surface (PyTorch) | Advanced comparator; tests whether spatial deep learning beats tabular features |
| 4 | Offline RL / fitted-Q on the simulator | Ground-truth validation only (O6) |

**Not chosen, deliberately:** large language models and transformer sequence models over
event tokens. They are fashionable and there is 2026 work in that direction, but the
research question is about *valuing a counterfactual action*, and a token-level generative
model answers a different question while making interpretability much harder.

---

## 7. Evaluation

### 7.1 Component evaluation (these *do* have ground truth)

| Component | Metric | Why |
|---|---|---|
| Pass success | ROC-AUC, **Brier score**, calibration curve | Probability quality matters more than ranking; a miscalibrated success model corrupts every downstream Q |
| Shot/xG | Log-loss, Brier, calibration | Same |
| Action selection | Top-k accuracy, cross-entropy | Does the reference policy resemble real play? |
| State value | Correlation with realised possession outcome | Sanity |

### 7.2 Metric evaluation (no ground truth — Franks et al. framework)

| Meta-metric | Procedure | Target |
|---|---|---|
| **Discrimination** | Split each player's actions at random into halves, correlate, repeat 20× | DQ split-half r ≥ 0.5 |
| **Stability** | Correlate player DQ between first and second half of a competition, and across seasons where available | Report; no threshold asserted in advance |
| **Independence** | Correlate DQ against VAEP, xT, G+A per 90 | Low — this is H2 |

### 7.3 Counterfactual validation (the novel part)

- **Simulator ground truth (O6).** In Google Research Football, snapshot a state, execute
  each candidate action, roll out *N* times, and measure the empirical value. This gives a
  true Q(s,a). Then run the estimator on the *same* states using only the information a
  360 freeze frame would expose, and measure rank correlation against truth. **This is the
  only way to validate the estimator directly, and it is the strongest methodological
  contribution available.**
- **Partial-observability benchmark (O7).** On the 7 DFL matches, compute DQ twice — once
  from full 25 Hz tracking, once from an artificially occluded view that mimics the 360
  visible area — and report the degradation. This directly measures the cost of the
  project's central data compromise.
- **Expert preference test (optional, following TacticAI).** Present matched pairs of
  decisions with similar outcomes but divergent DQ to football-knowledgeable judges and
  test whether DQ aligns with expert judgement above chance. Requires ethics approval for
  human participants — scope only if time permits.

### 7.4 Ablations

Reference policy (mean / p75 / max) · action types included (pass-only vs full menu) ·
freeze-frame features on/off · model family (GBM vs FCN) · temporal vs random split (to
*demonstrate* the leakage effect, reported as a methodological finding).

### 7.5 Error analysis

Stratify DQ error by: pitch zone, number of visible players, action type, score state, and
player position. The known failure mode from the earlier prototype — **defenders and
goalkeepers scoring highest because safe play is low-variance** — must be explicitly
analysed and either corrected (role-conditioned normalisation) or reported honestly as a
limitation.

---

## 8. Ethical considerations

1. **No public ranking of named individuals.** Report aggregate and anonymised results;
   use player names only for illustrative case studies clearly labelled as such.
2. **Measurement validity.** A DQ score reflects a model's view of a partially-observed
   state. The thesis must state plainly that it is not a measure of a player's intelligence
   or worth.
3. **Bias.** Models fit on men's international tournaments may systematically mis-score
   women's football or different tactical cultures. RQ4 is partly an ethics question, not
   just a technical one.
4. **Employment consequences.** Metrics of this kind feed recruitment. The limitations
   chapter must address misuse directly.
5. **Licensing.** StatsBomb attribution is mandatory; CC-BY 4.0 datasets require
   attribution. Recorded in `datasets/dataset_metadata.md`.

---

## 9. Threats to validity

| Threat | Mitigation |
|---|---|
| Counterfactual unverifiable on real data | Simulator ground truth (O6); meta-metric battery (O5) |
| Partial observability of freeze frames | Measured, not assumed (O7); visibility as covariate |
| Maximisation bias | Distributional reference; ablation |
| Circularity (model learns elite players are good, then rates them good) | No player-ID features |
| Overfitting to tournament football | Cross-domain tests (O8) |
| Scope overrun | Tiered model ladder — Tiers 0–2 constitute a complete thesis; Tiers 3–4 are stretch |

---

## 10. Phased plan

| Phase | Weeks | Deliverable | Gate |
|---|---|---|---|
| P0 Research & design | 1–2 | This document, `context.md`, data acquired | Supervisor sign-off |
| P1 Data pipeline | 3–4 | SPADL + 360 joined, EDA, leakage controls in place | Reproducible from raw |
| P2 Baselines | 5–6 | xT, VAEP, outcome baselines with component metrics | Baselines match published behaviour |
| P3 Core model | 7–9 | Selection/success/value over full action menu; DQ defined | H1 testable |
| P4 Validation | 10–12 | Franks battery, simulator validation, DFL benchmark | H2, H3 testable |
| P5 Analysis | 13–14 | Ablations, error analysis, cross-domain, ethics | — |
| P6 Write-up | 15 | Thesis | — |

**Descoping order if time runs short:** drop Tier 3 (SoccerMap FCN) first, then the expert
preference test, then cross-domain (O8). **Never drop O5** — the validation battery is the
contribution.
