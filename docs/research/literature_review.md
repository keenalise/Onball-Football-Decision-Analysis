# Literature Review — Decision Quality in Football

**Project:** Beyond the Result — Evaluating the Decision-Making Quality of Football Players
**Author:** Prajwal Bhandari (240057), Softwarica College / Coventry University, ST6000CEM
**Review compiled:** 1 December 2026

---

## 0. How to read this document

Every citation below was checked against a primary source (publisher page, arXiv record,
or the authors' own repository) during compilation. Where a fact could **not** be
verified it is marked `[UNVERIFIED]`. Where a number comes from my own measurement of a
downloaded file rather than a publication, it is marked `[MEASURED]`.

The review is organised around a single question: **given that a football player chose
action *a* in game-state *s*, how do we decide whether *a* was a good choice?** Section 1
covers the outcome-bias foundations, Sections 2–4 trace the three generations of answers
the field has produced, Section 5 covers the validation problem, and Section 6 states the
gap this thesis can honestly claim.

---

## 1. The behavioural foundation: outcome bias

**Baron, J. and Hershey, J.C. (1988)** 'Outcome bias in decision evaluation',
*Journal of Personality and Social Psychology*, 54(4), pp. 569–579.
DOI: [10.1037/0022-3514.54.4.569](https://doi.org/10.1037/0022-3514.54.4.569)

- **Contribution.** A sequence of experiments showing people rate *identical* decisions
  more favourably when the outcome happened to be good, even when told the decision-maker
  could not have known the outcome in advance.
- **Relevance.** This is the psychological warrant for the whole project. It establishes
  that outcome-conditioned evaluation is a *measurable cognitive error*, not merely an
  aesthetic preference. It is what licenses the claim that a decision metric and an
  outcome metric should be expected to disagree.
- **Caution.** It is a lab study on human judges. It does **not** establish that football
  *models* are biased, nor that correcting the bias improves any downstream decision
  (recruitment, coaching). That bridge has to be built empirically in this thesis, not
  assumed.

**Duke, A. (2018)** *Thinking in Bets*. New York: Portfolio/Penguin. — Popular-press
source of the term "resulting". Useful for framing; carries no empirical weight. Keep it
in the introduction, not in the methodology.

> **Supervisory note.** The proposal leans on these two sources to motivate the problem,
> which is fine. But motivation is not contribution. The contribution has to be in the
> measurement, and that is where Sections 2–6 matter.

---

## 2. Generation 1 — valuing the action that was played

### 2.1 Expected Threat (xT)

**Singh, K. (2019)** 'Introducing Expected Threat (xT)'.
Available at: <https://karun.in/blog/expected-threat.html>

- **Method.** The pitch is discretised into a grid (commonly 16×12). For each zone the
  model estimates the probability a player shoots versus moves the ball, the probability a
  shot scores, and the transition distribution over destination zones. Zone values are
  solved by value iteration — formally the value function of a Markov chain over pitch
  zones.
- **Why it matters here.** xT is cheap, transparent, needs only event data, and produces a
  *state value* V(s) rather than an action label. A state-value function is exactly the
  object you need to score a hypothetical action: you can evaluate any destination zone
  whether or not the ball ever went there.
- **Limitations.** Zone-level granularity ignores everything about the defensive
  configuration; it is a model of the *average* team in the *average* situation. Two
  possessions in the same zone with completely different defensive shapes receive the same
  value. It also attributes all value to ball movement and none to off-ball play.
- **Status.** Not peer-reviewed. A blog post that became a de facto standard. Cite it as
  such; do not dress it up as a journal article.

### 2.2 VAEP — Valuing Actions by Estimating Probabilities

**Decroos, T., Bransen, L., Van Haaren, J. and Davis, J. (2019)** 'Actions speak louder
than goals: valuing player actions in soccer', in *Proceedings of the 25th ACM SIGKDD
International Conference on Knowledge Discovery and Data Mining*, pp. 1851–1861.
DOI: [10.1145/3292500.3330758](https://doi.org/10.1145/3292500.3330758) ·
arXiv: [1802.07127](https://arxiv.org/abs/1802.07127) ·
Code: <https://github.com/ML-KULeuven/socceraction> (SPADL + VAEP, open source)

- **Method.** Two contributions. **SPADL** is a provider-independent vocabulary for
  on-ball actions, which is what makes event data from StatsBomb, Wyscout and Opta
  comparable. **VAEP** scores each action *a* as the change it causes in the team's
  probability of scoring minus the change in its probability of conceding within the next
  *k* actions (k = 10 in the paper): `VAEP(a) = ΔP(score) − ΔP(concede)`.
- **Relevance.** This is the direct ancestor of the proposed model and the obvious
  baseline. `socceraction` is open source and will load the StatsBomb data this project
  uses, so there is no excuse for not running it as a published baseline.
- **Limitation that this thesis targets.** VAEP is defined *only over the action that
  happened*. It has no notion of the action set. A player who plays the single safe pass
  available and a player who finds the only line-breaking pass through three defenders can
  receive the same VAEP if the resulting state values coincide.

### 2.3 Expected Possession Value (EPV) and SoccerMap

**Fernández, J., Bornn, L. and Cervone, D. (2021)** 'A framework for the fine-grained
evaluation of the instantaneous expected value of soccer possessions', *Machine Learning*,
110(6), pp. 1389–1427. DOI: [10.1007/s10994-021-05989-6](https://doi.org/10.1007/s10994-021-05989-6)
· arXiv: [2011.09426](https://arxiv.org/abs/2011.09426)

**Fernández, J. and Bornn, L. (2020)** 'SoccerMap: a deep learning architecture for
visually-interpretable analysis in soccer', in *Machine Learning and Knowledge Discovery
in Databases: Applied Data Science Track (ECML PKDD 2020)*, pp. 491–506.
DOI: [10.1007/978-3-030-67670-4_30](https://doi.org/10.1007/978-3-030-67670-4_30)

- **Method.** EPV decomposes possession value into pass, drive (carry) and shot
  components, each estimated as a *surface over the whole pitch* conditioned on the
  positions of all 22 players. SoccerMap is the fully-convolutional architecture that
  makes this tractable: it learns a dense probability surface from data where only a
  single pixel (the destination that actually occurred) is labelled.
- **Why this is the most important paper for this project.** EPV already does most of what
  the proposal claims as novel. Because it produces a *surface*, it implicitly values
  every alternative destination, and the paper explicitly discusses identifying the best
  available option. The proposal's claim that "none of the existing literature compares
  the action taken against the alternatives" is **not accurate** and must be corrected.
- **The real limitation.** EPV requires full optical tracking data for all 22 players,
  which is proprietary. That constraint — not the absence of the idea — is the gap this
  project can exploit.
- **Technical note worth stealing.** The SoccerMap single-pixel-label trick is directly
  applicable to StatsBomb 360 freeze frames and is the right architecture if this project
  goes beyond grid-based xT.

---

## 3. Generation 2 — reasoning about the alternatives

This is the body of work the proposal's literature review is missing. **All four of the
papers below already perform some form of alternative-aware evaluation.**

### 3.1 un-xPass — the closest prior art

**Robberechts, P., Van Roy, M. and Davis, J. (2023)** 'un-xPass: measuring soccer player's
creativity', in *Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and
Data Mining*, pp. 4768–4777.
DOI: [10.1145/3580305.3599924](https://doi.org/10.1145/3580305.3599924) ·
Code: <https://github.com/ML-KULeuven/un-xPass> (Apache-2.0)

- **Method.** Three models trained on **StatsBomb 360** data: a **pass-selection** model
  (where would a typical player pass from here?), a **pass-success** model (would it
  arrive?), and a **pass-value** model (what is the destination worth?). Each is
  implemented both as a SoccerMap-style CNN and as an XGBoost feature model. Creativity is
  defined as the combination of **originality** (how far the chosen pass sits from the
  selection model's expectation) and **usefulness** (whether the atypical choice has higher
  expected value than the typical one).
- **Validation data.** StatsBomb 360 event-stream data for the 2021/22 English Premier
  League season.
- **Why this matters enormously.** This is, architecturally, the system the proposal
  describes: same data source, same three-model decomposition, same comparison of the
  chosen action against a modelled distribution of alternatives, and it is open-source
  under a permissive licence. **The proposal's stated gap is substantially closed by this
  paper.** Proceeding without engaging with it would be the single biggest weakness in the
  thesis, and an examiner in this field will know it.
- **What it does *not* do — and this is where the opening is.**
  1. It models **passes only**. The actual decision a player faces includes *shoot*,
     *carry/dribble*, and *retain*. A pass-only model cannot say "he should have shot".
  2. Its target construct is **creativity** (originality × usefulness), not **decision
     quality**. A maximally creative pass and a correct pass are different things; the safe
     obvious pass is often the right decision and un-xPass is designed to score it low.
  3. It makes **no claim about outcome-independence** and does not measure it.

### 3.2 Markov models of team decision policy

**Van Roy, M., Robberechts, P., Yang, W.-C., De Raedt, L. and Davis, J. (2021)** 'Leaving
goals on the pitch: evaluating decision making in soccer', *MIT Sloan Sports Analytics
Conference 2021*. arXiv: [2104.03252](https://arxiv.org/abs/2104.03252)

- **Method.** Learns a Markov Decision Process per team over pitch zones, then performs
  *policy* counterfactuals: what would this team's expected goals be if it shot more often
  from zone *z*?
- **Findings.** Teams would uniformly score more by shooting more often from distance in a
  small number of team-specific locations; adding movement actions tends to *reduce* goal
  probability, especially passes to the flanks.
- **Relevance and distinction.** This is counterfactual reasoning at the level of a
  **team's policy averaged over a season**, not a judgement about an **individual decision
  in a specific game-state**. That distinction is a legitimate and defensible axis of
  novelty for this thesis — but it must be stated explicitly, because a reader who knows
  this paper will otherwise assume the ground is taken.

### 3.3 Deep RL action recommendation

**Rahimian, P., Van Haaren, J., Abzhanova, T. and Toka, L. (2022)** 'Beyond action
valuation: a deep reinforcement learning framework for optimizing player decisions in
soccer', *MIT Sloan Sports Analytics Conference 2022*.

**Rahimian, P., Van Haaren, J. and Toka, L. (2024)** 'Towards maximizing expected
possession outcome in soccer', *International Journal of Sports Science & Coaching*.
DOI: [10.1177/17479541231154494](https://doi.org/10.1177/17479541231154494)

**Rahimian, P. et al. (2024)** 'In-game soccer outcome prediction with offline
reinforcement learning', *Machine Learning*, 113, pp. 7393–7419.
DOI: [10.1007/s10994-024-06611-1](https://doi.org/10.1007/s10994-024-06611-1)

- **Method.** Takes raw tracking data for all 22 players, learns selection and
  success-probability surfaces by deep learning, then applies RL to output an *optimal ball
  destination* over the full pitch surface.
- **Relevance.** Explicitly "beyond action valuation" — prescriptive, not just evaluative.
  This is what the proposal's "suggest the best decision" ambition amounts to, already
  done, on better data.
- **The honest reading.** Prescription ("he should have passed *there*") is a harder claim
  than evaluation ("that choice was below the available alternatives"), and it requires
  tracking data to be credible. A thesis working from 360 freeze frames should be
  **cautious about the prescriptive claim** and lead with the evaluative one.

### 3.4 Generative counterfactual simulation (current frontier)

**Kang, A. and Narasimhan, P. (2026)** 'Monte Carlo Pass Search: using trajectory
generation for 3D counterfactual pass evaluation in football', *CVPR 2026 CVSports
Workshop*. arXiv: [2606.11120](https://arxiv.org/abs/2606.11120)

- **Method.** Recasts pass evaluation as MCTS-style search with three parts: a **policy**
  that proposes counterfactual pass executions, a **world model** that rolls each proposal
  forward as multi-agent trajectories with ball interactions, and a **value model** that
  scores the resulting state. Produces a *distribution* of gained value, and defines
  mean-based and percentile-based "execution-surplus" scores.
- **Data.** Bundesliga tracking with 3D ball trajectories.
- **Directly actionable lesson.** The authors score against the **mean and percentiles of
  the counterfactual distribution, not the maximum.** This independently confirms a defect
  already found in the earlier prototype for this project (scoring against the best
  alternative makes almost every decision look bad, because the max of a noisy estimated
  menu is biased upward). **Adopt distributional scoring from the start.**

**Wang, Z. et al. (2024)** 'TacticAI: an AI assistant for football tactics', *Nature
Communications*, 15, 1906. DOI: [10.1038/s41467-024-45965-x](https://doi.org/10.1038/s41467-024-45965-x)

- Geometric deep learning over 7,176 Liverpool FC corner kicks; predictive **and**
  generative — coaches can sample alternative player setups. Experts preferred TacticAI's
  suggestions to the real setup 90% of the time.
- **Methodological lesson for this thesis:** when ground truth for a counterfactual does
  not exist, **expert preference testing is a legitimate, publishable validation design**.
  This is a realistic evaluation route for a student project and is far stronger than
  "we eyeballed some match footage", which is what the proposal currently promises.

---

## 4. Cross-sport precedent

**Liu, G. and Schulte, O. (2018)** 'Deep reinforcement learning in ice hockey for
context-aware player evaluation', in *Proceedings of IJCAI-18*, pp. 3442–3448.
DOI: [10.24963/ijcai.2018/478](https://doi.org/10.24963/ijcai.2018/478)

- Treats on-ball actions as a Markov game and learns a context-aware action-value function
  Q(s,a). Because Q is defined over *all* actions, the comparison V(s) = max_a Q(s,a)
  against the action actually taken falls out naturally.
- **Relevance.** This is the cleanest formal statement of the object this project wants.
  Framing the thesis in Q-function language (rather than ad-hoc "alternative generation")
  immediately makes the method legible to examiners and connects it to RL theory.

**Spearman, W. (2018)** 'Beyond expected goals', *MIT Sloan Sports Analytics Conference
2018* — Off-Ball Scoring Opportunity (OBSO), combining pitch control, ball-delivery
probability and shot quality. Relevant as the standard way to turn player positions into a
value surface; needs tracking data.

**Kurach, K. et al. (2020)** 'Google Research Football: a novel reinforcement learning
environment', in *Proceedings of the AAAI Conference on Artificial Intelligence*, 34(04),
pp. 4501–4510. arXiv: [1907.11180](https://arxiv.org/abs/1907.11180) ·
Code: <https://github.com/google-research/football>

- A physics-based 3D football simulator built for RL research.
- **Why it belongs in this review.** It is the only environment in which the
  **counterfactual is actually observable** — you can reset to a state, play a different
  action, and measure what happens. That makes it the natural testbed for validating a
  counterfactual estimator before applying it to real data where no ground truth exists.
  No paper I found does this for football decision-quality metrics. **This is the strongest
  single methodological idea available to this thesis.**

---

## 5. The validation problem (the part most student theses get wrong)

A decision-quality score has **no ground truth**. You never observe what would have
happened. So the metric cannot be validated by accuracy against a label. The literature
has an answer, and this thesis must use it.

**Franks, A.M., D'Amour, A., Cervone, D. and Bornn, L. (2016)** 'Meta-analytics: tools for
understanding the statistical properties of sports metrics', *Journal of Quantitative
Analysis in Sports*, 12(4), pp. 151–165.
DOI: [10.1515/jqas-2016-0098](https://doi.org/10.1515/jqas-2016-0098) ·
arXiv: [1609.09830](https://arxiv.org/abs/1609.09830)

Three meta-metrics, each computable for any player metric without ground truth:

| Meta-metric | Question | How to compute here |
|---|---|---|
| **Discrimination** | Does the metric separate real skill differences from chance? | Split-half reliability: randomly halve each player's actions, correlate the two halves, repeat ~20× |
| **Stability** | Does a player's value persist over time? | Correlate player scores between first and second half of season, and across seasons |
| **Independence** | Is the metric telling us something the existing ones don't? | Correlate against VAEP / xT / goals+assists — **low correlation is the desired result here**, and it is exactly hypothesis H2 |

**Davis, J. et al. (2022)** 'Evaluating sports analytics models: challenges, approaches,
and lessons learned', AAAI-22 *Evaluating Beyond Metrics* workshop. PDF:
<https://people.cs.kuleuven.be/~pieter.robberechts/repo/davis-EBeM22-evaluation.pdf>
`[UNVERIFIED: exact workshop name/pagination not confirmed from the publisher]`

**KU Leuven DTAI (n.d.)** 'How do we know a metric is good? A case study on VAEP'.
<https://dtai.cs.kuleuven.be/sports/blog/how-do-we-know-a-metric-is-good-a-case-study-on-vaep/>
— applies the Franks framework to VAEP specifically. This is a worked template for the
evaluation chapter.

> **This is the single most valuable finding in the review.** It converts "I cannot
> validate my counterfactual" from a fatal flaw into a well-defined methodology with
> published precedent. An evaluation chapter built on discrimination / stability /
> independence plus simulator ground truth is a *stronger* contribution than the model
> itself.

---

## 6. Research gap — restated honestly

The proposal's claimed gap ("no model scores a decision relative to the alternatives that
existed") **does not survive this review**. EPV, un-xPass, the Rahimian RL line and MCPS
all do some form of it.

What survives, and what this thesis can legitimately claim:

| # | Defensible gap | Evidence it is open |
|---|---|---|
| **G1** | Alternative-aware evaluation across the **full action menu** (pass / shot / carry / retain), not passes alone | un-xPass is pass-only; EPV decomposes components but is not framed as a choice among action *types* |
| **G2** | **Outcome-independence treated as a measurable property to be tested**, not asserted | No paper found reports the correlation of its metric with realised outcome as a validation target |
| **G3** | **Validating a counterfactual estimator against observable ground truth in simulation** before applying it to real data | Google Research Football makes this possible; no football decision-quality paper found does it |
| **G4** | Quantifying the **cost of partial observability** — 360 freeze frames see ~18.7 of 22 players `[MEASURED]` — by benchmarking against full 25 Hz tracking on the same decisions | The 7-match DFL/IDSSE dataset (Bassek et al., 2025) makes this newly possible; published in 2025, so largely unexploited |
| **G5** | **Cross-domain generalisation** of a decision metric: men's vs women's football, tournament vs league | 426 open 360 matches span both `[MEASURED]`; no decision-quality paper found tests this |

G3 and G4 are the two that would make this a genuine research contribution rather than a
re-implementation. G2 is the cheapest to execute and directly tests the project's own H2.

---

## 7. Reference list

1. Baron, J. and Hershey, J.C. (1988) 'Outcome bias in decision evaluation', *J. Personality and Social Psychology*, 54(4), pp. 569–579. DOI: 10.1037/0022-3514.54.4.569
2. Bassek, M., Rein, R., Weber, H. and Memmert, D. (2025) 'An integrated dataset of spatiotemporal and event data in elite soccer', *Scientific Data*, 12, 195. DOI: 10.1038/s41597-025-04505-y
3. Davis, J. et al. (2022) 'Evaluating sports analytics models: challenges, approaches, and lessons learned'. `[UNVERIFIED venue]`
4. Decroos, T., Bransen, L., Van Haaren, J. and Davis, J. (2019) 'Actions speak louder than goals', *KDD '19*, pp. 1851–1861. DOI: 10.1145/3292500.3330758
5. Duke, A. (2018) *Thinking in Bets*. Portfolio/Penguin.
6. Fernández, J. and Bornn, L. (2020) 'SoccerMap', *ECML PKDD 2020*, pp. 491–506. DOI: 10.1007/978-3-030-67670-4_30
7. Fernández, J., Bornn, L. and Cervone, D. (2021) 'A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions', *Machine Learning*, 110(6), pp. 1389–1427. DOI: 10.1007/s10994-021-05989-6
8. Franks, A.M., D'Amour, A., Cervone, D. and Bornn, L. (2016) 'Meta-analytics', *JQAS*, 12(4), pp. 151–165. DOI: 10.1515/jqas-2016-0098
9. Kang, A. and Narasimhan, P. (2026) 'Monte Carlo Pass Search', *CVPR 2026 CVSports Workshop*. arXiv: 2606.11120
10. Kurach, K. et al. (2020) 'Google Research Football', *AAAI*, 34(04), pp. 4501–4510. arXiv: 1907.11180
11. Liu, G. and Schulte, O. (2018) 'Deep reinforcement learning in ice hockey for context-aware player evaluation', *IJCAI-18*, pp. 3442–3448. DOI: 10.24963/ijcai.2018/478
12. Pappalardo, L. et al. (2019) 'A public data set of spatio-temporal match events in soccer competitions', *Scientific Data*, 6, 236. DOI: 10.1038/s41597-019-0247-7
13. Rahimian, P., Van Haaren, J., Abzhanova, T. and Toka, L. (2022) 'Beyond action valuation', *MIT SSAC 2022*.
14. Rahimian, P., Van Haaren, J. and Toka, L. (2024) 'Towards maximizing expected possession outcome in soccer', *IJSSC*. DOI: 10.1177/17479541231154494
15. Rahimian, P. et al. (2024) 'In-game soccer outcome prediction with offline reinforcement learning', *Machine Learning*, 113, pp. 7393–7419. DOI: 10.1007/s10994-024-06611-1
16. Robberechts, P., Van Roy, M. and Davis, J. (2023) 'un-xPass: measuring soccer player's creativity', *KDD '23*. DOI: 10.1145/3580305.3599924
17. Singh, K. (2019) 'Introducing Expected Threat (xT)'. <https://karun.in/blog/expected-threat.html>
18. Somers, V. et al. (2024) 'SoccerNet game state reconstruction', *CVPR 2024 CVSports Workshop*.
19. Spearman, W. (2018) 'Beyond expected goals', *MIT SSAC 2018*.
20. Van Roy, M., Robberechts, P., Yang, W.-C., De Raedt, L. and Davis, J. (2021) 'Leaving goals on the pitch', *MIT SSAC 2021*. arXiv: 2104.03252
21. Wang, Z. et al. (2024) 'TacticAI: an AI assistant for football tactics', *Nature Communications*, 15, 1906. DOI: 10.1038/s41467-024-45965-x
