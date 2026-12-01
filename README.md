# Beyond the Result

**A Model for Evaluating the Decision-Making Quality of Football Players**

Final-year research project — BSc (Hons) Artificial Intelligence with Computer Science,
Softwarica College / Coventry University (ST6000CEM). Prajwal Bhandari, 240057.

---

## Status: Phase 1 complete — research and planning. No implementation has begun.

The question this project asks is not "did the action work?" but **"was it the right
choice, given the options the player actually had?"** — and, harder, **how do you validate
an answer to that when the counterfactual is never observed?**

**Start here → [`docs/context.md`](docs/context.md)** — the single source of truth for
datasets, models, research questions, architecture and evaluation design.

---

## Documents

| Document | What it contains |
|---|---|
| [`docs/context.md`](docs/context.md) | **Master reference.** Problem, objectives, RQs, datasets, models, architecture, ethics, phases |
| [`research/literature_review.md`](research/literature_review.md) | 21 verified sources; prior art; honest restatement of the research gap |
| [`research/dataset_analysis.md`](research/dataset_analysis.md) | Strategies A / B / C compared; why nothing gets merged |
| [`research/model_comparison.md`](research/model_comparison.md) | Model ladder, Tier 0→4, with justification and rejected approaches |
| [`research/methodology.md`](research/methodology.md) | Research design, leakage controls, evaluation protocol |
| [`datasets/dataset_metadata.md`](datasets/dataset_metadata.md) | Dataset inventory, licences, measured limitations |

## Data acquired (1 December 2026)

| Dataset | Scale | Role | Licence |
|---|---|---|---|
| StatsBomb Open Data (360 subset) | 425 matches · 718,275 framed on-ball actions · 4.59 GB | **Primary** | StatsBomb OD — attribution required |
| DFL / IDSSE | 7 matches · 25 Hz full tracking + events | Partial-observability benchmark | CC-BY 4.0 |
| Wyscout / Pappalardo | 1,941 matches · 3,251,294 events | External validity | CC-BY 4.0 |
| SkillCorner open data | 10 matches broadcast tracking | Robustness | MIT |
| Metrica sample data | 3 matches tracking + events | Pipeline dev | Acknowledge source |

~12 GB total. Every figure above was measured from the files on disk, not quoted from a
paper. Large data is not committed; `scripts/fetch_statsbomb_360.py` reproduces it.

## Reproducing the data and measurements

```bash
python3 scripts/fetch_statsbomb_360.py   # fetch the primary corpus (idempotent, ~4.6 GB)
```

```bash
python3 scripts/profile_datasets.py && python3 scripts/measure_visibility.py
```

## Three findings that shaped the plan

1. **The proposal's research gap was not open.** `un-xPass` (KDD 2023) already builds
   selection / success / value models on StatsBomb 360 data and scores a pass against
   modelled alternatives — open source, Apache-2.0. The gap has been restated around what
   genuinely remains: the full action menu, and **validation**.
2. **Freeze frames see a mean of 8.0 of 11 opponents**; only 7.0% show all eleven. The
   counterfactual menu is built on a partial view of the defence — so the project measures
   that cost against full tracking rather than asserting it is acceptable.
3. **Coverage is systematically worse in women's football** — 7.11 vs 8.33 opponents
   visible, 23.7% vs 11.3% of frames below six. Any cross-gender comparison is confounded
   by broadcast coverage, not football.

## Before Phase 1 begins

- This directory is **not** its own Git repository — the enclosing repo is rooted at
  `/home/keen-alise`. Run `git init` here and add a `.gitignore` for `datasets/`.
- The directory name ends in **two trailing spaces** and reads `footall`. Rename it.
- Submit the **PFF FC 2022 World Cup** data access request (free, by form) — it would
  upgrade the partial-observability benchmark from 7 matches to 64.
- Verify the `gfootball` simulator builds.

## Attribution

Contains StatsBomb Open Data, used under the StatsBomb Open Data Licence. Also uses data
from Bassek et al. (2025) and Pappalardo et al. (2019), both CC-BY 4.0, and SkillCorner
open data (MIT). Full citations in [`datasets/dataset_metadata.md`](datasets/dataset_metadata.md).
