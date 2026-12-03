# Dataset Analysis and Strategy Selection

**Project:** Beyond the Result · **Version:** 1.0 — 1 December 2026

Full per-dataset detail lives in [`docs/datasets/dataset_metadata.md`](../datasets/dataset_metadata.md).
This document answers one question: **given what is actually available, which data strategy
is the most scientifically defensible?**

---

## 1. What the problem demands of the data

The decision-quality metric needs four things from every on-ball action:

| Requirement | Why | Available from |
|---|---|---|
| R1. The action and its outcome | Labels for success/value models | Any event data |
| R2. Ball and actor location | State representation | Any event data |
| R3. **Positions of teammates and opponents at the instant of the action** | **To construct the feasible action set 𝒜(s) at all** | Tracking data, or StatsBomb 360 freeze frames |
| R4. Player velocities | Pitch control, reachability, interception modelling | Tracking data **only** |

**R3 is the binding constraint and it eliminates most of the open football data in
existence.** An event dataset without positional context cannot support this project's
central idea, no matter how many millions of events it contains. This is the single most
important fact in the dataset analysis, and it is why "find the biggest dataset" is the
wrong instinct here.

R4 is unavailable in the primary corpus and that limitation must be carried through the
whole thesis rather than glossed.

---

## 2. Candidate datasets screened

| Dataset | Scale | R3? | R4? | Verdict |
|---|---|---|---|---|
| **StatsBomb Open Data (360 subset)** | 425 matches, 718,275 framed on-ball actions `[MEASURED]` | ✅ partial | ❌ | **Primary** |
| StatsBomb Open Data (non-360) | 3,809 further matches | ❌ | ❌ | Component models only |
| **DFL / IDSSE** | 7 matches, 25 Hz full tracking + events | ✅ complete | ✅ | **Benchmark** |
| **Wyscout / Pappalardo** | 1,941 matches, 3,251,294 events `[MEASURED]` | ❌ | ❌ | External validity only |
| PFF FC 2022 World Cup | 64 matches, tracking + events | ✅ | ✅ | **Contingency — request access** |
| SkillCorner open data | 10 matches, broadcast tracking (MIT) | ✅ partial | ✅ | Robustness check |
| Metrica sample data | 3 matches, tracking + events | ✅ complete | ✅ | Pipeline development |
| SoccerNet | 200×30s clips, video | via CV | via CV | Rejected — CV is a separate thesis |
| Google Research Football | simulator | ✅ perfect | ✅ | **Ground-truth validation** |

### The decisive observation

Wyscout is **4× larger** than the entire StatsBomb 360 corpus in raw events and covers five
full league seasons. It is nonetheless **unusable for the core model**, because it cannot
tell you where the defenders were. This is the textbook case of **size not equalling
suitability**, and it is worth stating explicitly in the thesis.

---

## 3. The three strategies, compared

### Strategy A — single primary dataset (StatsBomb 360 only)

**What it looks like:** everything — training, testing, validation — on the 425-match 360
corpus, with a temporal split.

| Strengths | Weaknesses |
|---|---|
| One schema, one coordinate system, no harmonisation error | **No way to test RQ3.** The partial-observability limitation would be *asserted*, never measured |
| 718,275 framed on-ball actions is ample for GBMs and adequate for a mid-size CNN | No external check on whether results are a StatsBomb annotation artefact |
| Clean, reproducible, low risk | The counterfactual estimator would be validated only indirectly |
| Covers men's and women's, tournament and league | Every number in the thesis would rest on one provider's conventions |

**Verdict:** adequate for a pass, insufficient for a strong thesis. It leaves the project's
most serious methodological weakness — "you never observe the counterfactual, and you only
half-observe the defence" — completely unaddressed.

### Strategy B — merge multiple datasets into one training corpus

**What it looks like:** harmonise StatsBomb + Wyscout (+ others) into a single SPADL corpus
and train on everything.

Concrete obstacles, all real:

1. **R3 is missing from Wyscout.** The merged corpus would be mostly rows on which the
   counterfactual model cannot be computed. You would train the value model on 3.2M events
   and the selection/success models on a 718k subset — which is not a merge, it is
   Strategy C with extra steps and worse bookkeeping.
2. **Coordinate systems differ.** StatsBomb uses 120×80 absolute units; Wyscout uses
   percentage coordinates. Conversion is lossy near the touchlines.
3. **Event taxonomies differ.** Wyscout uses an event-id + tag scheme; StatsBomb uses
   nested typed objects. SPADL exists precisely to bridge this, but the bridge is lossy —
   StatsBomb's `Carry` and `Pressure` events have no clean Wyscout equivalent, and
   StatsBomb records ~3,557 events/match against Wyscout's ~1,675 `[MEASURED]`, meaning the
   two providers define "an event" differently.
4. **Annotation-standard confound.** If a model trained on merged data behaves differently
   from one trained on StatsBomb alone, you cannot tell whether that is a real effect or an
   annotation artefact. The research effect and the harmonisation error become
   inseparable.
5. **Duplicate fixtures.** Euro 2016/WC 2018 (Wyscout) do not overlap the 360 corpus, so
   this particular risk is low here — but it must still be checked by date + team pair.
6. **Temporal drift.** Wyscout is 2017/18; the 360 corpus spans 2020–2025. Tactical norms
   changed.

**Verdict: reject as a training strategy.** Merging would inflate the apparent sample size
while *degrading* internal validity. This is exactly the failure mode the brief warned
against — confusing a large dataset with a good one.

### Strategy C — primary + supplementary roles  ★ **RECOMMENDED**

Each dataset is assigned the role its properties actually support, and nothing is merged.

| Dataset | Role | What it answers |
|---|---|---|
| **StatsBomb 360 (425 matches)** | Train + test the full pipeline; compute DQ; meta-metric validation | RQ1, RQ2, RQ4 |
| **Google Research Football** | Ground truth for the counterfactual estimator | RQ1 — *can the estimator rank unplayed actions at all?* |
| **DFL / IDSSE (7 matches)** | Full-tracking benchmark; occlude to mimic 360 and compare | RQ3 — *what does partial observability cost?* |
| **Wyscout (1,941 matches)** | Fit and stress-test xT; cross-provider transfer of the value model | External validity |
| StatsBomb non-360 (3,809 matches) | Extra data for state-value and xG components only | External validity |
| SkillCorner / Metrica | Second and third tracking formats; pipeline robustness | Robustness |
| **PFF FC (if granted)** | Upgrade the RQ3 benchmark from 7 to 64 matches, on fixtures already in the 360 corpus | RQ3 at scale |

**Why this is the defensible choice:**

1. **It makes the project's weaknesses measurable instead of rhetorical.** The two things an
   examiner will press hardest on — "you can't see the counterfactual" and "you can't see
   the whole pitch" — each get a dedicated dataset and a number.
2. **No harmonisation error contaminates the main result.** Cross-dataset work is confined
   to validation, where a difference is *the finding* rather than a confound.
3. **It is honest about scale.** 718,275 framed actions is the real sample size; the thesis
   says so rather than quoting 3.2M events it cannot use.
4. **It degrades gracefully.** If GRF installation fails, Strategy C minus the simulator is
   still stronger than Strategy A. If PFF access is refused, the 7-match benchmark still
   answers RQ3, just with wider intervals.

---

## 4. Within-primary split design

425 matches across 12 competition-seasons, two genders, tournament and league. This
heterogeneity is an asset — it supports a generalisation test most published work cannot
run — but it must be split deliberately, not randomly.

| Split | Content | Purpose |
|---|---|---|
| **Train** | WC 2022, Euro 2020, La Liga 20/21, Ligue 1 21/22 (men) | Fit all models |
| **Validation** | Ligue 1 22/23 (men) | Hyperparameters, early stopping |
| **Test — in-domain** | Euro 2024, Bundesliga 23/24 (men) | Headline results; strictly later in time |
| **Test — cross-domain** | WWC 2023, Women's Euro 2022 & 2025 | **RQ4 generalisation** |
| Excluded | AFCON 2023 (1 frame), match 3845506 (corrupt), MLS 2023 (6 matches) | Documented in the inventory |

All splits are **by match**, and the in-domain test set is **strictly later in time** than
training. See `methodology.md` §5 for the full leakage controls.

### The confound that must be controlled

Women's matches have measurably worse freeze-frame coverage — **7.11 opponents visible on
average vs 8.33 for men, and 23.7% vs 11.3% of frames showing fewer than 6** `[MEASURED]`.

A naive cross-domain test would therefore find "the model generalises worse to women's
football" when the true cause is **broadcast camera coverage, not football**. The
generalisation test must either match on visibility (compare only frames with comparable
opponent counts) or include visibility as a covariate. **Reporting this disparity is itself
a contribution** — it is a concrete, measured instance of data inequity in sports analytics
and ties directly into the ethics chapter.

---

## 5. Preprocessing burden, honestly stated

| Task | Effort | Risk |
|---|---|---|
| StatsBomb → SPADL | Low — `socceraction` does it | Low |
| Join 360 frames to events on `event_uuid` | Low | Low — 86.4% join rate measured, the gap is documented |
| Build candidate action menus | **High — this is the research** | **High** — design choices here drive every result |
| DFL XML → tracking frames | Medium — `kloppy` supports the Sportec format | Medium — synchronisation to events needs care |
| Occlusion simulation (mimic 360 visible area from full tracking) | Medium | Medium — the realism of the occlusion model determines the validity of RQ3 |
| Wyscout → SPADL | Medium — `socceraction` has a converter | Medium — lossy, used only for component models |
| GRF state extraction | Medium | **High — environment build friction; verify in week 1** |

---

## 6. Recommendation

**Adopt Strategy C.** Use the StatsBomb 360 corpus (425 matches, 718,275 framed on-ball
actions) as the single training and testing corpus; use Google Research Football for
counterfactual ground truth; use the DFL 7-match tracking set to measure the cost of
partial observability; use Wyscout and the non-360 StatsBomb matches for external validity
of the value components only. **Do not merge anything into the training corpus.**

Submit the PFF FC access request in week 1 — it is free, it would substantially strengthen
RQ3, and it overlaps the 2022 World Cup fixtures already held, but the plan must not depend
on it.
