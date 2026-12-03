# Multi-Source Dataset Discovery Catalogue

**Project:** Beyond the Result · **Sweep date:** 3 December 2026

A systematic sweep of public dataset repositories for football data usable in this project.
This complements [`docs/datasets/dataset_metadata.md`](../datasets/dataset_metadata.md), which
documents only what was acquired; this document records **everything screened, including
what was rejected and why.**

`[MEASURED]` = computed from files downloaded to this machine.
`[VERIFIED]` = confirmed from the publisher's own page or API.
`[UNVERIFIED]` = could not be confirmed from a primary source.

---

## 0. The screening criterion

Every candidate is judged against one binding requirement:

> **R3 — does it give the positions of teammates and opponents at the instant of the
> action?** Without R3 the counterfactual action menu cannot be constructed at all.

A dataset can still be useful without R3 (for state-value models, baselines, or external
validity), but it cannot carry the core contribution. **Most open football data fails R3.**

---

## 1. Repositories searched

| Repository | Method | Outcome |
|---|---|---|
| GitHub | Direct repo inspection | **Primary source of usable data** — 5 datasets acquired |
| Hugging Face Datasets | `huggingface.co/api/datasets` search API | 1 relevant (SoccerTrack v2); rest are video/CV or text |
| figshare | `api.figshare.com` collection + article API | 2 relevant (Wyscout, DFL/IDSSE) — both acquired |
| Zenodo | `zenodo.org/api/records` (4 queries) | 103 title-matching records; **0 usable**; 1 mislabelled |
| OpenML | `openml.org/api/v1` full dataset list | 24 football datasets; **0 with event or positional data** |
| Papers With Code | Web | SoccerNet / SoccerTrack / TeamTrack — all video-CV |
| Harvard Dataverse | API | **HTTP 403 — API blocked**; not screened `[UNVERIFIED]` |
| Mendeley Data | Web | No event/tracking datasets found relevant to this project |
| UCI ML Repository | Web | Nothing football-relevant at event level |
| Kaggle | Web | Mirrors of known sources + match-level tables |
| Curated aggregators | `withqwerty/open-football`, `3zavalam/awesome-soccer-data` | **Most productive single source** — surfaced Impect, Alfheim, Last Row |

---

## 2. Newly acquired in this sweep

### 2.1 Impect Open Data — full Bundesliga 2023/24 season ★ **major find**

| Field | Value |
|---|---|
| Source | <https://github.com/ImpectAPI/open-data> |
| Local path | `data/external/impect-opendata/` |
| Size | **3.2 GB, 1,230 data files** `[MEASURED]` |
| Scale | **306 matches, 939,200 events** `[MEASURED]` |
| Competition | Bundesliga 2023/24 — complete season |
| Licence | Custom (`LICENSE.pdf`). Requires crediting Impect **and displaying their logo** when publishing |

**Event schema** (31 fields) `[MEASURED]`: `actionType`, `result`, `start`/`end` with
`{coordinates{x,y}, adjCoordinates, packingZone, pitchPosition, lane}`, `phase`, `pressure`,
`opponents`, `distanceToOpponent`, `distanceToGoal`, `pxT`, `formation`, `setPiece`,
`bodyPart`, `duel`, `shot`, `pass`, `pressingPlayerId`, `sequenceIndex`.

**Does it satisfy R3? No — and this matters.** I checked directly: `opponents` is an
**integer count** (range 1–11, mean 9.18 `[MEASURED]`), not a list of positions — it is
Impect's *packing* metric, the number of opponents taken out of the game. `distanceToOpponent`
is a **banded string** (e.g. `MORE_THAN_FOUR_METERS`), not a coordinate. So the dataset
carries rich *aggregate* defensive context but **no opponent geometry**, and cannot support
a geometric counterfactual action menu.

**Why it is still valuable — three distinct uses:**

1. **Same-competition cross-provider check.** StatsBomb 360 contributes 34 Bundesliga
   2023/24 matches; Impect covers **all 306 of the same season**. Overlapping fixtures let
   you ask whether conclusions are an artefact of one provider's annotation conventions —
   a check almost no student thesis can run.
2. **An independent third-party possession-value metric.** `pxT` is Impect's own value
   number. The independence test in H2 currently compares DQ against xT/VAEP, which this
   project builds itself. Comparing against a *commercially produced* metric computed by
   someone else is a materially stronger test.
3. **Scale for state-value components.** 939,200 events in one league-season, with
   pressure and packing context that StatsBomb event data lacks.

**Limitations.** One league, one season. Custom licence with a logo requirement — check it
before publishing figures. Coordinate system is centred (`x` ranges negative to positive),
not StatsBomb's 120×80, so conversion is needed.

### 2.2 SkillCorner Open Data — correction to earlier record

My earlier inventory said **10 matches**, taken from a web search. That was wrong.
**Measured: 20 matches** (`data/matches.json` has 20 entries, `data/matches/` has 20
directories) `[MEASURED]`, A-League 2024/25 (e.g. Melbourne Victory v Auckland FC,
17 May 2025). The clone is current with upstream (`4340d27`, 14 Sep 2026).

The repository also carries more than I recorded: **dynamic events (off-ball runs, v3
format), phases of play, season-level physical and passing aggregates, and 3D body pose for
two matches** `[VERIFIED]`. Licence **MIT** `[MEASURED from the clone]`.

`docs/datasets/dataset_metadata.md` has been corrected.

---

## 3. Identified, not acquired — worth knowing about

| Dataset | Scale | R3? | Why not acquired |
|---|---|---|---|
| **SoccerTrack v2** (`atomscott/soccertrack-v2`, HF) | 10 matches / 934 min; pitch coordinates, player IDs, roles, team sides, **12-class ball-action events**, per-frame ball tracking; CC-BY 4.0 | ✅ **Yes** | **145 GB** `[VERIFIED]` and requires accepting HF terms. **Strongest unacquired candidate** — see §5 |
| **PFF FC 2022 World Cup** | 64 matches, broadcast tracking + events + grades | ✅ | Free but requires a human to submit a form and accept Terms of Use |
| **Alfheim / Tromsø IL** (Simula) | 3 matches, player positioning + video, 2013 | ✅ | TLS certificate on `datasets.simula.no` failed verification `[UNVERIFIED]`; old data, low priority |
| **Last Row** (FoTD) | 19 Liverpool goal sequences, 20 fps hand-collected positions | ✅ (tiny) | Too small for anything but visualisation; unlicensed |
| **Dynasty Scouting League 2024** | Event data, lineups, metadata; Apache-2.0 | ❌ | Non-elite competition; no positional context |
| **wosostats** | Hand-logged women's sequences (NWSL/USWNT) | ❌ | Hand-logged from video; no positions |
| **SoccerMon** (Zenodo `10033832`) | Norwegian Toppserien, 2 seasons, GPS + wellness | ❌ | Training-load/physiology, not match decisions |
| **SoccerNet family** (HF, ~28 datasets) | 500+ games video; GSR has 200×30 s clips, 2.36M positions | via CV | Rejected by design — broadcast CV is a separate thesis |
| **European Soccer Database** (Kaggle / Zenodo `18975717`) | 25k matches 2008–16, SQLite, 313 MB, odds + FIFA attributes | ❌ | Match-level only |
| **Open International Soccer Database** | 216,743 matches, 52 leagues | ❌ | Results only |
| **Fjelstul World Cup Database** | 27 tables, men's 1930–2022 + women's 1991–2019 | ❌ | Tournament metadata, no events |
| **football-data.co.uk** | 25+ leagues, results + odds | ❌ | Match-level. *This was in the original proposal — see §6* |
| **openfootball**, **transfermarkt-datasets** | Fixtures / market values | ❌ | Not decision-relevant |

---

## 4. Screened and rejected wholesale

**OpenML** — 24 datasets matching soccer/football/FIFA (`Football_players_Fifa_stats`,
`The-Big-Five-European-soccer-leagues-data`, `Football---Expected-Goals-Match-Statistics`,
`International-football-results`, …). **Every one is a match-level or player-attribute
table.** None contain event-level or positional data. OpenML is not a useful source for
this project.

**Zenodo** — 103 records with "soccer" in the title. The overwhelming majority are
**sports-science** datasets: physiology, injury epidemiology, sprint testing, recovery
protocols, bibliometrics. Three were checked individually:

- `10.5281/zenodo.14041931` "Soccer match events" — **mislabelled.** Its only file is
  `dblp_coauthorship.txt.gz`, a computer-science co-authorship graph (110 MB)
  `[MEASURED via API]`. Nothing to do with football. A useful reminder to verify a record's
  *files*, not its title.
- `10.5281/zenodo.22128359` "Pass-Regime and Possession-Episode Modelling Data" — **derived
  from the Bassek DFL dataset already held.** Confirms that dataset is in active research
  use; useful as related work, not as new data.
- `10.5281/zenodo.10913119` "Women's team soccer positioning data 2023/24", CC-BY-NC-4.0 —
  API request timed out; **unverified**, and the NC clause would need checking.

**Hugging Face** — 80 results across `soccer` and `football` queries. Almost entirely
computer-vision (SoccerNet variants, player detection/segmentation, jersey numbers) or
unrelated text (football news, QA, dialogues, transfer rumours). Only **SoccerTrack v2**
clears the screening bar.

---

## 5. What I would acquire next, and why

**SoccerTrack v2 is the one genuinely new dataset worth the effort.** It is the only
openly-licensed source found that has **full-pitch player coordinates *and* ball-action
events together**, under CC-BY 4.0, for more matches than the DFL benchmark (10 vs 7).

That makes it a **second, independent partial-observability benchmark for RQ3** — and
replication of RQ3 on a second dataset would materially strengthen the result, because
7 matches is thin.

**The caveats are real and should be stated:** it is **university-level football**, not
elite, so tactical norms and decision distributions differ from the StatsBomb corpus; and
at **145 GB** it needs selective download (the game-state annotations, not the panoramic
video). Treat it as a *robustness* benchmark, not a replacement for DFL.

**Priority order for Phase 1:**

1. Submit the **PFF FC** request (free, 64 elite matches, overlaps fixtures already held) — highest value per unit effort.
2. Pull **SoccerTrack v2 annotations only**, skipping video, if PFF access is refused or slow.
3. Leave everything else; the corpus is already sufficient.

---

## 6. A correction to the original proposal

The proposal named **FootballData.co.uk** (results and pre-match odds) as a supporting data
source. This sweep confirms it is **match-level only** — results, goals, and bookmaker odds.

It adds nothing to a decision-level counterfactual: pre-match odds describe the *fixture*,
not the state at the instant a player receives the ball, and the model never conditions on
them. It was dropped in `context.md` §23 and this sweep confirms that was correct.

---

## 7. Tooling found (relevant to implementation, not data)

Worth adopting rather than rebuilding:

| Tool | Use here |
|---|---|
| **`kloppy`** | Reads StatsBomb, Sportec/DFL XML, SkillCorner, PFF and Metrica into one model — avoids writing five parsers |
| **`socceraction`** | SPADL conversion + the VAEP baseline (already planned) |
| **`databallpy`** | Synchronising event and tracking data — directly relevant to the RQ3 occlusion work |
| **`floodlight`** | Tracking/event analysis primitives |
| **`unravelsports`** | Converts raw tracking into graph/GNN-ready formats — relevant only if Tier 3 is attempted |
| **`mplsoccer`** | Pitch visualisation (already planned) |
| **`statsbombpy`** | Official StatsBomb client |

---

## 8. Net effect on the project

| | Before sweep | After sweep |
|---|---|---|
| Datasets held | 5 | **6** (+ Impect) |
| Total data | 12 GB | **~15 GB** `[MEASURED]` |
| Event records available | ~4.8 M | **~5.8 M** |
| Independent value metrics for H2 | xT, VAEP (both self-built) | **+ Impect `pxT`** (third-party) |
| Cross-provider check | none | **Bundesliga 2023/24, 34 StatsBomb vs 306 Impect matches** |
| RQ3 benchmarks | DFL only (7 matches) | DFL + **SoccerTrack v2 candidate** (10 matches) |

**The core strategy does not change.** StatsBomb 360 remains the only acquired source
satisfying R3 at scale, so it stays the primary corpus and Strategy C stands. What the
sweep adds is **a stronger independence test and a cross-provider robustness check** —
both of which strengthen the validation argument that is this thesis's main contribution.
