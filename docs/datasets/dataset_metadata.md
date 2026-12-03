# Dataset Inventory

**Compiled:** 1 December 2026 · **Project:** Beyond the Result

Every figure marked `[MEASURED]` was computed from the files on disk by
`scripts/profile_datasets.py` and `scripts/measure_visibility.py`. Figures marked
`[PUBLISHED]` come from the dataset's own paper or repository. Nothing here is estimated.

---

## 1. Acquired and verified on disk

### 1.1 StatsBomb Open Data — 360 subset  **[PRIMARY]**

| Field | Value |
|---|---|
| Publisher | StatsBomb (Hudl) |
| Page | <https://github.com/statsbomb/open-data> |
| Local path | `data/raw/statsbomb/` |
| Acquired | 1 Dec 2026 — 1,278 files, 4.59 GB, 0 download failures `[MEASURED]` |
| Licence | StatsBomb Open Data Licence (`data/raw/statsbomb/LICENSE.pdf`). Free for research/education. **Attribution to StatsBomb is mandatory in any published output, including the logo from their media pack.** |
| Access | Public, no registration |
| Maintained | Yes — actively updated |

**Scope of the whole repository** `[MEASURED]`: 4,235 matches with event data (12.8 GB),
426 with 360 freeze frames (3.2 GB), across 80 competition-seasons.

**What was downloaded:** the 426 matches that carry 360 freeze frames, with their events,
lineups and 360 files.

**Measured contents of the downloaded subset:**

| Competition | Season | Gender | Matches | Events | On-ball | Shots | Frames | Mean visible players |
|---|---|---|---|---|---|---|---|---|
| FIFA World Cup | 2022 | M | 64 | 234,637 | 125,566 | 1,494 | 203,882 | 15.1 |
| Women's World Cup | 2023 | F | 64 | 226,118 | 110,393 | 1,678 | 199,526 | 14.1 |
| UEFA Euro | 2020 | M | 51 | 192,664 | 101,385 | 1,289 | 166,871 | 15.2 |
| UEFA Euro | 2024 | M | 51 | 187,924 | 100,674 | 1,340 | 164,530 | 16.4 |
| La Liga | 2020/21 | M | 35 | 139,030 | 75,282 | 839 | 128,840 | 16.9 |
| 1. Bundesliga | 2023/24 | M | 34 | 137,765 | 73,412 | 916 | 118,607 | 16.5 |
| Ligue 1 | 2022/23 | M | 32 | 129,490 | 70,148 | 851 | 111,770 | 17.5 |
| UEFA Women's Euro | 2025 | F | 31 | 105,658 | 53,953 | 913 | 90,559 | 14.7 |
| UEFA Women's Euro | 2022 | F | 30 | 102,046 | 52,429 | 853 | 90,850 | 13.9 |
| Ligue 1 | 2021/22 | M | 26 | 101,766 | 55,201 | 681 | 86,352 | 17.1 |
| Major League Soccer | 2023 | M | 6 | 21,786 | 11,400 | 146 | 19,679 | 13.9 |
| African Cup of Nations | 2023 | M | 1 | 3,374 | 1,763 | 33 | **1** | — |
| **TOTAL** | | | **425** | **1,582,258** | **831,606** | **11,033** | **1,381,467** | |

All `[MEASURED]`.

**Usable training corpus** `[MEASURED]`: **718,275 on-ball actions carry a freeze frame
(86.4% of on-ball actions).** This, not the 831,606 figure, is the real sample size.

**Structure.** Event data is nested JSON (one file per match), SPADL-convertible via
`socceraction`. A 360 file is a list of `{event_uuid, visible_area, freeze_frame}`, where
`freeze_frame` is a list of `{teammate, actor, keeper, location}`. **Positions only — no
velocities, no player identities for the non-actors.**

**Known limitations (measured, not assumed):**

1. **Partial observability.** A frame sees a mean of **8.00 of 11 opponents**; only **7.0%
   of frames see all 11**; **14.6% see fewer than 6**. The counterfactual action menu is
   therefore built on an incomplete view of the defence. This is the project's central
   data constraint.
2. **Systematic gender disparity in data quality.** Women's matches: **7.11 opponents
   visible on average, 23.7% of frames below 6**. Men's matches: **8.33 visible, 11.3%
   below 6**. Any cross-gender comparison is confounded by this and must control for it.
   This has ethical as well as statistical consequences.
3. **One corrupt file.** `three-sixty/3845506.json` (Women's Euro 2022, England–Sweden,
   26 Jul 2022) is malformed in the official repository — a run of whitespace has
   overwritten part of the JSON. Re-downloading reproduces the identical bytes, so it is
   an upstream defect, not a transfer error. **Excluded; not repaired.**
4. **AFCON 2023 is advertised as having 360 but contains 1 frame across 1 match.**
   Effectively unusable; exclude.
5. **No velocities.** Freeze frames are static. Models requiring player motion (pitch
   control, SoccerMap as originally specified) cannot be fully reproduced.
6. **Tournament bias.** 261 of 425 matches are international tournaments, which differ
   tactically from league football.

---

### 1.2 DFL / IDSSE — Bundesliga tracking + synchronised events  **[BENCHMARK]**

| Field | Value |
|---|---|
| Citation | Bassek, M., Rein, R., Weber, H. and Memmert, D. (2025) 'An integrated dataset of spatiotemporal and event data in elite soccer', *Scientific Data*, 12, 195. DOI: [10.1038/s41597-025-04505-y](https://doi.org/10.1038/s41597-025-04505-y) |
| Source | figshare DOI [10.6084/m9.figshare.28196177](https://doi.org/10.6084/m9.figshare.28196177); mirror <https://huggingface.co/datasets/pysport/idsse-data> |
| Local path | `data/external/dfl-idsse/` |
| Acquired | 1 Dec 2026 — 22 XML files, ~2.6 GB `[MEASURED]` |
| Licence | **CC-BY 4.0**, released with DFL authorisation |
| Access | Public, no registration |

**Contents** `[PUBLISHED]`: 7 matches (2 Bundesliga 1st division, 5 second division,
2022/23). Tracking of all players and the ball at **25 Hz** via TRACAB Gen5 (16–20 cameras,
1920×1080). 11,137 events, hierarchically structured. Match IDs: J03WMX, J03WN1, J03WOH,
J03WOY, J03WPY, J03WQQ, J03WR9.

**Why it matters here.** This is the only openly-licensed source with **full 22-player
ground-truth tracking synchronised to events**. It is what makes RQ3 answerable: compute
the decision metric twice on the same actions — once from complete tracking, once from an
artificially occluded view mimicking the 360 visible area — and measure the degradation.

**Limitations.** The authors state plainly that 7 matches "may not allow for generalizable
insights" and position it as an entry-level benchmark. Use it as a **measurement
instrument**, never as a training corpus.

---

### 1.3 Pappalardo et al. — Wyscout public event dataset  **[EXTERNAL VALIDITY]**

| Field | Value |
|---|---|
| Citation | Pappalardo, L. et al. (2019) 'A public data set of spatio-temporal match events in soccer competitions', *Scientific Data*, 6, 236. DOI: [10.1038/s41597-019-0247-7](https://doi.org/10.1038/s41597-019-0247-7) |
| Source | figshare collection [10.6084/m9.figshare.c.4415000](https://doi.org/10.6084/m9.figshare.c.4415000) |
| Local path | `data/external/wyscout-pappalardo/` |
| Acquired | 1 Dec 2026 — 923 MB `[MEASURED]` |
| Licence | **CC-BY 4.0** |

**Verified contents** `[MEASURED]` — these match the published figures exactly:

| File | Events |
|---|---|
| Italy (Serie A) | 647,372 |
| England (Premier League) | 643,150 |
| France (Ligue 1) | 632,807 |
| Spain (La Liga) | 628,659 |
| Germany (Bundesliga) | 519,407 |
| World Cup 2018 | 101,759 |
| Euro 2016 | 78,140 |
| **TOTAL** | **3,251,294** |

1,941 matches, 3,603 player records `[MEASURED]`. Full 2017/18 season of each of the big-5
leagues.

**Role.** This is the **largest** open event corpus but it has **no positional context at
all** beyond the event location — so it cannot support counterfactual action menus. Use it
for: fitting and stress-testing the xT surface on far more data; testing whether value
models transfer across providers; and scale/robustness checks.

**Limitations.** Different event taxonomy and coordinate system from StatsBomb (percentage
coordinates, tag-based annotations). One season only, 2017/18 — now dated. Merging it with
StatsBomb into one training set is **not** recommended (see `dataset_analysis.md`).

---

### 1.4 Impect Open Data — Bundesliga 2023/24, full season  **[CROSS-PROVIDER]**

| Field | Value |
|---|---|
| Source | <https://github.com/ImpectAPI/open-data> |
| Local path | `data/external/impect-opendata/` |
| Acquired | 3 Dec 2026 — 3.2 GB, 1,230 data files `[MEASURED]` |
| Licence | Custom (`LICENSE.pdf`) — **must credit Impect and display their logo** in published work |
| Access | Public, no registration |

**Measured contents** `[MEASURED]`: **306 matches** (complete Bundesliga 2023/24 season),
**939,200 events**. Directories: `events/`, `events_kpis/`, `player_kpis/`, `lineups/`,
`matches/`, `players/`, `squads/`, plus `kpi_definitions.json` and `Documentation.pdf`.

**Event schema** (31 fields): `actionType`, `result`, `start`/`end` each carrying
`{coordinates{x,y}, adjCoordinates, packingZone, pitchPosition, lane}`, plus `phase`,
`pressure`, `opponents`, `distanceToOpponent`, `distanceToGoal`, `pxT`, `formation`,
`setPiece`, `bodyPart`, `duel`, `shot`, `pass`, `pressingPlayerId`, `sequenceIndex`.

**Does NOT satisfy the positional requirement.** Checked directly: `opponents` is an
**integer count** (range 1–11, mean 9.18 `[MEASURED]`) — Impect's *packing* metric, not a
list of positions. `distanceToOpponent` is a **banded string** (e.g.
`MORE_THAN_FOUR_METERS`). So there is rich aggregate defensive context but **no opponent
geometry**, and the counterfactual action menu cannot be built from it.

**Role — three uses, none of them training the core model:**
1. **Cross-provider robustness.** StatsBomb 360 contributes 34 Bundesliga 2023/24 matches;
   Impect covers all 306 of the same season. Overlapping fixtures test whether results are
   an artefact of one provider's annotation conventions.
2. **Third-party value metric for H2.** `pxT` is Impect's own possession-value number,
   computed independently. Testing DQ's independence against a commercial metric is
   stronger than testing only against xT/VAEP, which this project builds itself.
3. **Scale** for state-value components, with pressure and packing context StatsBomb lacks.

**Limitations.** One league, one season. Centred coordinate system (not StatsBomb's 120×80)
— conversion required. Logo/attribution obligation.

---

### 1.5 Metrica Sports sample data  **[SUPPLEMENTARY]**

- Source: <https://github.com/metrica-sports/sample-data> · Local: `data/external/metrica-sample-data/` · 234 MB `[MEASURED]`
- 3 anonymised matches of synchronised tracking + event data. Games 1–2 at 25 Hz; Game 3 in a different (Metrica EPTS) format.
- Licence: no formal licence file. The repository README states only "Please be responsible with the use of this data" and "If you use it for anything public, please acknowledge the source." `[MEASURED from the cloned README]` Treat as *acknowledge-the-source, use responsibly*; it is **not** an OSI/CC licence, so avoid redistributing the files.
- Role: pipeline development, visualisation, a second tracking format for robustness. Too small and anonymised for player-level analysis.

### 1.6 SkillCorner open data  **[SUPPLEMENTARY]**

- Source: <https://github.com/SkillCorner/opendata> · Local: `data/external/skillcorner-opendata/` · 3.6 GB `[MEASURED]`
- **20 matches** of broadcast tracking from the 2024/25 Australian A-League `[MEASURED — corrected 3 Dec 2026; an earlier note said 10]`. Also carries dynamic events (off-ball runs, v3 format), phases of play, season physical/passing aggregates, and 3D body pose for two matches. Clone is current with upstream (`4340d27`, 14 Sep 2026). (The widely-cited original release of 9 big-5 matches from 2019/20 has been superseded.)
- Licence: **MIT** (`LICENSE` in the repository, © 2020 SkillCorner) `[MEASURED from the cloned repo]`
- Role: a *second* example of partially-observed broadcast tracking — conceptually the same limitation as 360 but in continuous time. Useful as a robustness check on RQ3.

---

## 2. Identified but **not** acquired

### 2.1 PFF FC / Gradient Sports — 2022 World Cup  **[HIGH-VALUE CONTINGENCY]**

- All 64 matches of the 2022 men's World Cup: **broadcast tracking + event data + play-by-play grades**.
- Free **on request** via a form; requires agreeing to PFF FC Terms of Use.
- Pages: <https://www.gradientsports.com/blog/enhanced-2022-world-cup-dataset> · loadable via `kloppy`.
- **Not downloaded** — requires a human to complete a registration form and accept terms. That is the student's decision to make, not an automated one.
- **Why it matters:** it would replace a 7-match partial-observability benchmark with a 64-match one, *on the same fixtures already present in the StatsBomb 360 corpus*. That overlap is unusually valuable — the same decisions observed through two different data regimes.
- **Action: submit the access request in week 1.**

### 2.2 SoccerNet — not used

200×30s clips with 2.36M annotated athlete positions (GSR task) `[PUBLISHED]`; many other
tasks. Hosted on Hugging Face. **Excluded by design:** extracting positions from broadcast
video is a separate thesis and would insert a large upstream error source.

### 2.3 Google Research Football — to be installed, not downloaded

<https://github.com/google-research/football> · Kurach et al. (2020), AAAI 34(04)
pp. 4501–4510 · Apache-2.0. A simulator, not a dataset. **The only environment where the
counterfactual is observable**, hence central to the validation design. Install early —
build friction is the main risk.

---

## 3. Licence and attribution obligations

| Dataset | Obligation |
|---|---|
| StatsBomb Open Data | Must state StatsBomb as source and display their logo in published output |
| DFL / IDSSE | CC-BY 4.0 — cite Bassek et al. (2025) |
| Wyscout / Pappalardo | CC-BY 4.0 — cite Pappalardo et al. (2019) |
| Impect | Custom — credit Impect **and display their logo** |
| Metrica | No formal licence; acknowledge source, do not redistribute |
| SkillCorner | MIT — include copyright notice |
| PFF FC | Terms of Use accepted at request time — re-read before publishing |

## 4. Reproducing this inventory

```bash
python3 scripts/fetch_statsbomb_360.py   # re-fetch the primary corpus (idempotent)
python3 scripts/profile_datasets.py      # regenerate the measured tables above
python3 scripts/measure_visibility.py    # regenerate the partial-observability figures
```

Raw files are never modified in place. Derived data belongs in `data/processed/`.
