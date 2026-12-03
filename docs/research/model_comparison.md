# Model Comparison and Selection

**Project:** Beyond the Result
**Version:** 1.0 — 1 December 2026

---

## 0. Is machine learning even necessary?

This question deserves a real answer rather than an assumption, because a thesis that
reaches for deep learning without justifying it is weaker, not stronger.

**A purely algorithmic approach is insufficient, but not for the usual reason.** The pitch
geometry part of this problem *is* algorithmic — you can enumerate candidate passes,
compute lanes, and measure distances with trigonometry and no learning at all. What cannot
be done algorithmically is the three quantities that turn a candidate into a *value*:

1. **P(success | state, candidate)** — whether a pass through a given gap arrives. This is
   an empirical regularity about football, not a geometric fact.
2. **P(a typical player selects this | state)** — the reference policy. Definitionally
   learned from data; there is no closed form for "what a normal player would do".
3. **V(resulting state)** — long-run goal probability from a state, which is a learned
   value function.

So: **supervised learning is required for (1) and (3), density/policy estimation for (2),
and dynamic programming (value iteration) sits underneath (3).** Deep learning is
*optional* and must earn its place against a tabular baseline — which is precisely why the
plan below is a ladder with ablations rather than a single architecture.

---

## 1. The model ladder

### Tier 0 — Baselines that must exist

#### 0a. Realised-outcome baseline
- **What:** goals, assists, key passes per 90.
- **Why:** this is the thing the thesis claims to improve on. Without it there is nothing
  to compare against and H2 is untestable.
- **Cost:** trivial.

#### 0b. Expected Threat (xT), grid + value iteration
- **What:** 16×12 zone grid; estimate shoot/move probabilities, shot success, and zone
  transition matrix from event data; solve the value function by iteration.
- **Input:** event data only — no freeze frames.
- **Training:** none in the ML sense; closed-form estimation plus value iteration.
- **Advantages:** fully transparent, fast, reproducible, trivially interpretable as a
  heatmap, no overfitting risk worth speaking of.
- **Limitations:** zone-level, context-free, ignores defenders entirely, attributes all
  value to the ball-carrier.
- **Metric:** correlation of predicted zone value with realised possession outcomes.
- **Role here:** the **state-value function V(s)** underneath everything else, and the
  interpretable fallback if richer value models fail.
- **Reference:** Singh (2019).

#### 0c. VAEP via `socceraction`
- **What:** XGBoost classifiers for P(score) and P(concede) in the next *k* actions, scored
  on SPADL action representations.
- **Why it must be run:** it is the published standard, open-source, and operates on the
  same StatsBomb data. Re-implementing it from scratch would waste weeks and introduce
  bugs; **use the library** and spend the time on the contribution instead.
- **Advantages:** strong published baseline; handles context via features; well understood.
- **Limitations:** values only the action played; no action set.
- **Computational cost:** minutes to low hours on CPU for ~780k actions.
- **Metrics:** ROC-AUC and Brier for the score/concede classifiers; Franks meta-metrics at
  player level.
- **Reference:** Decroos et al. (2019).

---

### Tier 1 — Shot model (xG)

- **What:** gradient-boosted classifier, P(goal | shot features) using distance, angle,
  body part, assist type, and — crucially, available here — **defender and goalkeeper
  positions from the 360 freeze frame**.
- **Why:** the *shoot* option must be valued on the same scale as the pass options,
  otherwise the action menu is incomparable. A 360-aware xG is also a small, clean,
  publishable improvement over event-only xG in its own right.
- **Input:** StatsBomb shots (~22.7 per match `[MEASURED]`, so ≈ 9,700 shots over 426
  matches — adequate for a GBM, thin for a deep net; a further argument for tabular models).
- **Training:** from scratch; stratified temporal split.
- **Metrics:** log-loss, Brier, calibration curve, and calibration-in-the-large against the
  observed conversion rate.
- **Risk:** class imbalance (~10% conversion). Use calibrated probabilities, not raw
  classifier scores; never evaluate with accuracy.

---

### Tier 2 — The core contribution: three models over the action menu

This mirrors the un-xPass decomposition (Robberechts et al., 2023), **extended from passes
to the full action menu**, which is the thesis's primary technical novelty (gap G1).

| Model | Target | Label source | Output |
|---|---|---|---|
| **Selection** π_ref(a\|s) | which action a typical player chooses | the action that actually occurred | distribution over the candidate set |
| **Success** P(succ\|s,a) | does the action complete | observed outcome of the played action | probability per candidate |
| **Value** V(s′\|s,a) | value of the resulting state | xT/VAEP state value of the realised next state | value per candidate |

Then **Q̂(s,a) = P(succ|s,a)·V(s′_success) + (1−P(succ|s,a))·V(s′_failure)**, and
**DQ(s,a) = Q̂(s,a) − 𝔼_{a′∼π_ref}[Q̂(s,a′)]**.

#### 2a. Tabular gradient boosting (XGBoost / LightGBM) — **recommended primary**
- **Why this and not a neural network first:** the dataset is ~780k on-ball actions with
  hand-engineered geometric features; this is squarely GBM territory. GBMs are
  state-of-the-art on tabular data at this scale, train in minutes on CPU, and support
  SHAP-based interpretation, which matters because the thesis explicitly claims
  interpretability as a goal.
- **Hyperparameters:** tuned by `GroupKFold` (group = match) with Optuna or grid search;
  final evaluation on a strictly temporal holdout.
- **Computational cost:** CPU-feasible. No GPU required.
- **Limitations:** requires manual feature engineering of the spatial context; cannot
  naturally produce a continuous value surface over the pitch.

#### 2b. The critical counterfactual-labelling problem
Only the chosen action has a label. The success and value models are trained **only on
played actions**, then applied to **unplayed candidates** — a textbook covariate-shift /
selection-bias problem, because players do not choose actions at random.

**This must be addressed explicitly in the thesis; it is the main internal-validity
threat.** Options, in order of practicality:

1. **Acknowledge and bound it** — restrict candidates to regions of feature space where
   played actions provide support; report the fraction of candidates that fall outside
   support. *Minimum acceptable treatment.*
2. **Propensity weighting** — weight training examples by the inverse of the selection
   model's probability, standard off-policy evaluation practice.
3. **Simulator validation (O6)** — in Google Research Football the unplayed actions *can*
   be played, so the bias can be measured directly rather than argued about. *Strongest
   treatment, and the thesis's distinguishing move.*

---

### Tier 3 — SoccerMap-style fully-convolutional surface (stretch)

- **What:** a fully-convolutional network taking multi-channel pitch rasters (teammate
  locations, opponent locations, ball, velocity where available) and outputting a dense
  probability/value surface over the pitch. Trained with the single-pixel-label trick from
  Fernández and Bornn (2020).
- **Advantages:** no hand-engineered candidate enumeration; produces a genuinely continuous
  option surface; visually compelling for a thesis; the architecture is published and
  un-xPass provides a reference implementation.
- **Limitations and honest risks:**
  - 360 freeze frames give **positions but no velocities**, so the network is missing an
    input the original architecture had.
  - Mean 18.7 of 22 players visible `[MEASURED]` means the raster is incomplete, which a
    CNN handles less gracefully than a feature model with an explicit visibility covariate.
  - Needs a GPU. On CPU-only hardware this tier should be dropped.
- **Decision rule:** attempt Tier 3 **only if** Tier 2 is complete and validated by end of
  week 9, and a GPU is available. It is a comparator, not the contribution.

---

### Tier 4 — Reinforcement learning (validation only, not the product)

- **What:** fitted-Q / offline RL on the simulator to obtain a reference Q(s,a) with
  observable counterfactuals.
- **Why not RL on real football data:** offline RL from observational football data
  requires strong, unverifiable assumptions and the published attempts (Rahimian et al.)
  use *full tracking*. Attempting it on partially-observed freeze frames in a 15-week
  project would produce a result that cannot be defended.
- **Correct use here:** treat the simulator as a *measurement instrument* for validating
  the Tier-2 estimator (O6), not as a model of real football.
- **Reference:** Liu and Schulte (2018) for the formulation; Kurach et al. (2020) for the
  environment.

---

## 2. Explicitly rejected approaches

| Approach | Why rejected |
|---|---|
| **Transformer / LLM over event tokens** | Answers "what happens next" rather than "what was this action worth relative to alternatives"; destroys interpretability; 2026 work exists but it is a different research question |
| **Computer vision from broadcast (SoccerNet)** | Adds a large upstream error source; position extraction is itself a full thesis |
| **Training on all 4,235 StatsBomb matches for the core model** | 3,809 of them have no freeze frames, so the action menu cannot be constructed. Useful for xT/VAEP components only |
| **Single end-to-end "decision quality network"** | Unvalidatable — no labels. The decomposition into selection/success/value exists precisely because each part *is* separately validatable |
| **Combining StatsBomb and Wyscout into one training corpus** | Different annotation standards, coordinate systems and event taxonomies; harmonisation error would be confounded with the research effect. See `dataset_analysis.md` Strategy B |

---

## 3. Evaluation metric summary

| What is being evaluated | Metric | Has ground truth? |
|---|---|---|
| Pass/shot success models | Brier, log-loss, ROC-AUC, calibration curve | Yes |
| Selection model | top-k accuracy, cross-entropy | Yes |
| State value | correlation with realised possession outcome | Yes (noisy) |
| **DQ metric itself** | **discrimination, stability, independence** (Franks et al., 2016) | **No — this is why meta-metrics are used** |
| Counterfactual estimator | Spearman rank correlation against simulator truth | Yes, in simulation |
| Partial observability cost | correlation of DQ under full vs occluded tracking | Yes, on DFL benchmark |

**Never report:** accuracy on imbalanced outcomes; "the model found that player X is the
best decision-maker" as a validation; or any claim that one model is better without the
corresponding interval or significance test across matches.

---

## 4. Hardware

| Tier | Requirement |
|---|---|
| 0–2 | CPU only; 16 GB RAM comfortable. Dataset is ~5 GB raw, Parquet-processed well under that |
| 3 | GPU strongly preferred (any ≥ 8 GB); otherwise drop |
| 4 | CPU for the simulator (slow but feasible); Google Research Football installation is the main friction — budget a full day and verify early |

The project is **not** compute-bound. It is bound by the validation design, which is the
right place for a research thesis to be bound.
