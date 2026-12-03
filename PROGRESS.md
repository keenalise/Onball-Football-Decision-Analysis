# PROGRESS.md — Development Log

**Project:** Beyond the Result · **Thesis due:** July 2026
**Last updated:** 3 December 2026

Running record of what is done, in flight, blocked, and next. Update this at the end of
any session that changes the repository — see [`AGENTS.md`](AGENTS.md) §5.

---

## Current status

> **Phase 0–1 — research complete, foundation built. No modelling code written yet.**
> The environment reproduces with `uv sync`; the test suite passes; ~15 GB of data is
> acquired, measured and documented. Next gate is supervisor sign-off on the research
> direction, then the Phase 1 data pipeline.

| | |
|---|---|
| Phase (CONTEXT.md §20) | P0 complete → P1 ready to start |
| Environment | ✅ uv, Python 3.12, 134 packages, `uv.lock` committed |
| Tests | ✅ 7 passing |
| Datasets | ✅ 6 acquired, ~15 GB, all measured |
| Modelling code | ⬜ none — by design |

---

## Completed

### 2026-12-01 — Research phase

- [x] Analysed the research proposal (`240057_PrajwalBhandari.pdf`, 18 pp).
- [x] Literature review — 21 sources verified against primary records
      (`docs/research/literature_review.md`).
- [x] **Found that the proposal's stated research gap was already closed.** `un-xPass`
      (Robberechts, Van Roy & Davis, KDD 2023) builds selection/success/value models on
      StatsBomb 360 data and scores passes against modelled alternatives — open source,
      Apache-2.0. EPV and Rahimian et al. also do alternative-aware evaluation.
      **Gap restated** around the full action menu (G1) and, principally, **validation of
      an unobservable quantity** (G2–G5).
- [x] Acquired and verified the primary corpus: StatsBomb 360, **1,278 files, 4.59 GB,
      0 download failures**, via `scripts/fetch_statsbomb_360.py`.
- [x] Measured the corpus: **425 usable matches, 1,582,258 events, 831,606 on-ball
      actions, of which 718,275 (86.4%) carry a freeze frame** — the real sample size.
- [x] **Measured partial observability:** mean **8.00 of 11 opponents** visible; only
      **7.0%** of frames show all eleven; **14.6%** show fewer than six.
- [x] **Found a measurable gender disparity in data quality:** women's matches average
      **7.11** opponents visible vs **8.33** for men (23.7% vs 11.3% of frames below six).
      Confounds RQ4; has ethical weight. Now a documented finding, not a footnote.
- [x] **Found an upstream corrupt file:** `three-sixty/3845506.json` (Women's Euro 2022,
      England–Sweden) is malformed in StatsBomb's own repository — whitespace has
      overwritten part of the JSON. Re-downloading reproduces identical bytes. Excluded,
      **not** repaired.
- [x] Acquired DFL/IDSSE (7 matches, 25 Hz full tracking, CC-BY 4.0), Wyscout/Pappalardo
      (1,941 matches, **3,251,294 events** — matches the published figure exactly),
      Metrica (3 matches), SkillCorner (20 matches, MIT).
- [x] Wrote `dataset_analysis.md`, `model_comparison.md`, `methodology.md`, and the master
      context document.
- [x] **Corrected the DQ definition.** The proposal's `V(chosen) − V(best alternative)`
      is biased: `max` over noisy estimates skews nearly every decision negative. Switched
      to a **distributional reference** (mean / p75), with `max` reported only to
      demonstrate the bias. Independently corroborated by Kang & Narasimhan (CVPR 2026).

### 2026-12-03 — Multi-repository dataset sweep

- [x] Swept Hugging Face, Zenodo, OpenML, figshare, Papers With Code, Kaggle, Mendeley and
      two curated aggregators — via each repository's **API** where available
      (`docs/research/dataset_discovery_catalogue.md`).
- [x] **Acquired Impect Open Data** — 3.2 GB, **306 matches (full Bundesliga 2023/24),
      939,200 events**. Verified it does **not** carry opponent coordinates (`opponents` is
      an integer packing count, mean 9.18; `distanceToOpponent` is a banded string), so it
      cannot train the core model. Adopted for three other uses: cross-provider robustness
      on the same competition-season, a **third-party `pxT` metric** for the H2
      independence test, and scale for state-value components.
- [x] **Corrected SkillCorner from 10 to 20 matches** — the earlier figure came from a web
      search; measuring the clone gave 20.
- [x] Screened and rejected: OpenML (24 football datasets, **none** with event or
      positional data), Zenodo (103 title matches, overwhelmingly sports-science),
      SoccerNet (video CV — a separate thesis). Flagged Zenodo
      `10.5281/zenodo.14041931`, titled "Soccer match events", as **mislabelled** — its
      only file is a DBLP co-authorship graph.
- [x] Confirmed FootballData.co.uk (named in the proposal) is match-level only and adds
      nothing to a decision-level counterfactual.

### 2026-12-03 — Project foundation

- [x] **Restructured the repository.** `datasets/` → `data/` with `raw/ external/ interim/
      processed/ metadata/`; research docs → `docs/research/`; inventory →
      `docs/datasets/`; `docs/context.md` → root `CONTEXT.md`.
- [x] Created the `src/beyond_the_result/` package: `config.py` (single path/settings
      authority) plus `data/ features/ models/ evaluation/ viz/` subpackages.
- [x] **Migrated to uv.** `pyproject.toml` + `uv.lock`, Python pinned to 3.12, 134 packages
      resolved. `uv sync` reproduces the environment exactly.
- [x] Rewrote all three acquisition/measurement scripts to resolve paths through
      `config.paths` — no hard-coded directories remain.
- [x] Added `tests/test_config.py` — **7 tests, all passing** — including a guard that
      every setting in `config.py` is documented in `.env.example`, and that
      `ensure_writable()` never creates the immutable `raw/`/`external/` directories.
- [x] Wrote `.env.example` documenting all 8 environment variables (all optional).
- [x] Rewrote `.gitignore`: secrets, ~15 GB of data, the three nested clones in
      `data/external/`, and generated outputs.
- [x] **Untracked dataset payloads and stale gitlinks.** `metrica-sample-data` and
      `skillcorner-opendata` had been committed as gitlink entries with no `.gitmodules`,
      which would give empty directories on a fresh clone.
- [x] Wrote `AGENTS.md` and this file; rewrote `README.md`.

---

## In progress

Nothing. The foundation is complete and awaiting review.

---

## Next steps

### Immediate (week 1)

1. **Get supervisor sign-off** on the restated research gap and the validation-first
   framing. This is the P0 gate — do not start P1 modelling before it.
2. **Submit the PFF FC data request.** Free, by form, 64 elite matches with tracking +
   events, overlapping World Cup fixtures already held. Would upgrade the RQ3 benchmark
   from 7 matches to 64. Highest value per unit effort.
3. **Verify the `gfootball` build** (`uv sync --extra sim`). Objective O6 depends on it and
   build friction is the known risk. If it fails, Strategy C minus the simulator still
   stands — but find out now, not in week 10.
4. **Rename the project directory** — it ends in two trailing spaces and reads `footall`.

### Phase 1 — data pipeline (weeks 3–4)

5. `src/beyond_the_result/data/statsbomb.py` — load events + 360, join on `event_uuid`.
6. SPADL conversion via `socceraction`; persist Parquet to `data/processed/`.
7. Record per-action visibility covariates (visible teammates, visible opponents,
   `visible_area` coverage) — **as data, never silently dropped**.
8. **Write the leakage tests first**: match-level grouping, temporal ordering, no
   post-action features, no player-identity features.
9. EDA notebook → figures in `reports/figures/`.

### Phase 2 — baselines (weeks 5–6)

10. xT grid + value iteration; VAEP via `socceraction`; realised-outcome baseline.
11. Component metrics: Brier, log-loss, calibration curves.

---

## Blocked / waiting

| Item | Blocked on | Impact if unresolved |
|---|---|---|
| PFF FC 2022 World Cup data | Human must submit the access form and accept Terms of Use | RQ3 answered on 7 matches instead of 64 — wide intervals |
| Expert preference test (optional) | Human-participant ethics approval | Drop it; the meta-metric battery still stands |
| SoccerTrack v2 (second RQ3 benchmark) | 145 GB; needs selective download of annotations only | Nice-to-have; DFL is sufficient |

---

## Issues encountered

| # | Issue | Resolution |
|---|---|---|
| 1 | Proposal's research gap already closed by un-xPass (KDD 2023) | Gap restated around the full action menu and validation methodology. Documented in CONTEXT.md §6.2 |
| 2 | `three-sixty/3845506.json` corrupt upstream at StatsBomb | Excluded, not repaired. Re-download reproduces identical bytes — confirmed upstream defect |
| 3 | AFCON 2023 advertises 360 but contains 1 frame | Excluded |
| 4 | A meaningless ratio printed by `profile_datasets.py` (frames ÷ on-ball actions = 166%) | Removed; join rate now computed properly by `event_uuid` → 86.4% |
| 5 | Freeze frames see only 8.0/11 opponents, worse for women | Not a bug — a finding. Became RQ3 and an ethics item |
| 6 | Git repo root was `/home/keen-alise` (entire home folder) | Project re-initialised as its own repository |
| 7 | Nested clones committed as gitlinks with no `.gitmodules` | Untracked; `data/external/` gitignored |
| 8 | SkillCorner reported as 10 matches by web search | Measured: 20. Corrected everywhere |
| 9 | Zenodo record "Soccer match events" is a DBLP co-authorship graph | Documented as a cautionary example — verify files, not titles |
| 10 | `uv` not installed | Installed 0.13.12; project now uv-managed |

### Open technical risks

- **Covariate shift** (CONTEXT.md §12) — success/value models trained on played actions,
  applied to unplayed candidates. The main internal-validity threat. Mitigation is
  layered: support restriction → propensity weighting → simulator measurement.
- **`.git` holds unreachable loose objects** (~1.2 GiB) from pre-`.gitignore` staging.
  `git gc --prune=now` reclaims it. Not yet run — irreversible, so left to the author.

---

## Decision log

Decisions that shape the work. Research decisions also appear in CONTEXT.md §25.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-01 | DQ scored against a **distributional** reference, not the max | Max over noisy estimates is biased; prototype confirmed it |
| 2026-12-01 | **Strategy C** — primary corpus + role-assigned supplements; merge nothing | Merging Wyscout would inflate sample size while destroying internal validity |
| 2026-12-01 | Validation is the contribution, not the model | The metric has no ground truth; a credible validation design is the open problem |
| 2026-12-01 | Use `socceraction` and `kloppy` rather than reimplementing | Weeks saved, fewer bugs, published baseline |
| 2026-12-03 | Impect adopted for cross-provider checks, **not** training | No opponent coordinates — verified, not assumed |
| 2026-12-03 | **No database.** Parquet on disk | Single-user batch read-mostly workload. DuckDB over Parquet if ad-hoc SQL is ever needed |
| 2026-12-03 | **No backend/frontend.** Research prototype only | Complexity without academic justification |
| 2026-12-03 | uv over pip/conda | Lockfile reproducibility; fast, single tool |
| 2026-12-03 | `config.py` is the only module that knows the layout | Lets `BTR_DATA_DIR` relocate 15 GB without code changes |
