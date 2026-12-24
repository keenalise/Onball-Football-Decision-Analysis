"""Pick a real decision and see the menu the model weighed."""

from __future__ import annotations

import numpy as np
import streamlit as st

from beyond_the_result.gui import caching as cache
from beyond_the_result.gui import components as ui
from beyond_the_result.gui import inference as infer

st.set_page_config(
    page_title="Decision explorer · Beyond the Result", page_icon="⚽", layout="wide"
)
st.title("Decision explorer")
st.caption(
    "Every number here is a real model output, read from the scored tables the "
    "pipeline wrote. Nothing on this page is simulated."
)

PLAYED_COLUMNS = (
    "match_id",
    "event_id",
    "player_name",
    "position",
    "action_type",
    "p_success",
    "q_value",
    "reference_value",
    "dq",
    "n_visible_opponents",
)

split = st.sidebar.selectbox(
    "Split",
    options=list(cache.loading.SPLITS),
    format_func=lambda s: cache.loading.SPLIT_LABELS[s],
    index=1,
)
played = cache.played(split, PLAYED_COLUMNS)

if played is None:
    st.info(
        "The scored tables have not been built. Run "
        "`uv run python scripts/build_decision_quality.py`."
    )
    st.stop()

matches = cache.match_index()

# --------------------------------------------------------------------------- #
# Choose a decision
# --------------------------------------------------------------------------- #

st.sidebar.subheader("Find a decision")
mode = st.sidebar.radio(
    "Show",
    ["Worst decisions", "Best decisions", "Closest to the reference", "Random"],
    help="Ranked by DQ — how the chosen action compared with the menu average.",
)
sample_size = st.sidebar.slider("Shortlist size", 5, 40, 15)

match_ids = sorted(played["match_id"].unique())
match_choice = st.sidebar.selectbox(
    "Match",
    options=["— any —", *match_ids],
    format_func=lambda m: "— any —" if m == "— any —"
    else (matches[m].label if m in matches else m),
)
pool = played if match_choice == "— any —" else played[played["match_id"] == match_choice]

if mode == "Worst decisions":
    shortlist = pool.nsmallest(sample_size, "dq")
elif mode == "Best decisions":
    shortlist = pool.nlargest(sample_size, "dq")
elif mode == "Closest to the reference":
    shortlist = pool.reindex(pool["dq"].abs().sort_values().index[:sample_size])
else:
    shortlist = pool.sample(min(sample_size, len(pool)), random_state=0)

if shortlist.empty:
    st.info("No decisions match that filter.")
    st.stop()


def _describe(index: int) -> str:
    row = shortlist.loc[index]
    match = matches.get(row["match_id"])
    where = match.label if match else row["match_id"]
    return (
        f"{row['player_name'] or 'unknown'} ({row['position'] or '—'}) · "
        f"{row['action_type']} · DQ {row['dq']:+.5f} · {where}"
    )


selected = st.selectbox(
    "Decision", options=list(shortlist.index), format_func=_describe
)
row = shortlist.loc[selected]

menu = cache.menu(split, row["match_id"], row["event_id"])
frame = cache.player_set(row["match_id"], row["event_id"])
geometry = cache.candidate_features(split, row["match_id"], row["event_id"])

# The scored table holds model outputs; the candidate table holds where each
# option was aimed. The pitch needs both.
if menu is not None and geometry is not None:
    menu = menu.merge(
        geometry[["candidate_index", "target_x", "target_y"]],
        on="candidate_index",
        how="left",
    )

# --------------------------------------------------------------------------- #
# Headline
# --------------------------------------------------------------------------- #

verdict = (
    "better than the reference" if row["dq"] > 0 else "worse than the reference"
)
ui.metric_row(
    st,
    [
        ("Action played", str(row["action_type"]), None),
        (
            "Action value Q",
            f"{row['q_value']:+.5f}",
            "Expected change in goal probability from this action.",
        ),
        (
            "Reference",
            f"{row['reference_value']:+.5f}",
            "What a typical player would have achieved here, averaged over the "
            "menu under the learned policy.",
        ),
        ("DQ", f"{row['dq']:+.5f}", f"Q minus the reference — {verdict}."),
        (
            "Opponents visible",
            f"{int(row['n_visible_opponents'])}",
            "Of 11. The model scored this decision on what the camera caught.",
        ),
    ],
)

st.divider()
left, right = st.columns([3, 2], gap="large")

# --------------------------------------------------------------------------- #
# The pitch
# --------------------------------------------------------------------------- #

with left:
    if frame is None or menu is None:
        st.info("No freeze frame is stored for this decision, so it cannot be drawn.")
    elif "target_x" not in menu:
        st.info(
            "The candidate dataset is not built, so the options cannot be placed "
            "on the pitch. Run `uv run python scripts/build_dataset.py`."
        )
    else:
        st.pyplot(ui.decision_pitch(frame, menu), width="stretch")

# --------------------------------------------------------------------------- #
# The menu
# --------------------------------------------------------------------------- #

with right:
    st.subheader("The menu")
    if menu is None:
        st.info("No scored menu for this decision.")
    else:
        table = menu.sort_values("q_value", ascending=False).copy()
        table["played"] = np.where(table["observed"], "◀ played", "")
        display = table[
            ["action_type", "played", "p_success", "q_value", "pi_ref", "dq"]
        ].rename(
            columns={
                "action_type": "action",
                "p_success": "P(success)",
                "q_value": "Q",
                "pi_ref": "π_ref",
            }
        )
        st.dataframe(
            display.style.format(
                {"P(success)": "{:.3f}", "Q": "{:+.4f}", "π_ref": "{:.3f}", "dq": "{:+.4f}"}
            ),
            hide_index=True,
            width="stretch",
            height=420,
        )
        st.caption(
            "**π_ref** is how likely a typical player was to choose that option. It is "
            "the weight each alternative carries in the reference, which is why an "
            "implausible option cannot drag the comparison down."
        )

st.divider()

# --------------------------------------------------------------------------- #
# Live inference — the only place the GUI runs a model
# --------------------------------------------------------------------------- #

st.subheader("Run the trained model on this decision")
st.caption(
    "The scored tables above come from the gradient-boosting components. This runs "
    "the trained **VCSE** set encoder live, on CPU, over the same freeze frame."
)

checkpoint = cache.load_checkpoint("vcse")
if checkpoint is None:
    st.info(
        "No VCSE checkpoint found. Run `uv run python scripts/train_set_models.py` "
        "(needs the `deep` extra) to enable live inference."
    )
elif frame is None or menu is None:
    st.info("Live inference needs a freeze frame, and this decision has none.")
else:
    stored_passes = menu[menu["action_type"] == "pass"]
    if stored_passes.empty:
        st.info("This menu has no pass candidates for the pass-success model to score.")
    elif st.button("Score the pass options", type="primary"):
        model, scaler, record = checkpoint
        with st.spinner("Running the VCSE…"):
            scored = infer.score_passes_live(
                model, scaler, frame, split, row["match_id"], row["event_id"]
            )
        if scored is None:
            st.warning(
                "Live scoring reads the candidate features from "
                "`data/processed/candidates`, which is not built. The stored "
                "probabilities above still stand."
            )
        else:
            comparison = scored.merge(
                stored_passes[["candidate_index", "p_success"]],
                on="candidate_index",
                how="left",
            )
            comparison["difference"] = (
                comparison["vcse_p_success"] - comparison["p_success"]
            )
            comparison["played"] = np.where(comparison["observed"], "◀ played", "")
            display = comparison[
                ["target_x", "target_y", "played", "p_success", "vcse_p_success", "difference"]
            ].rename(
                columns={
                    "target_x": "target x",
                    "target_y": "target y",
                    "p_success": "stored (GBM)",
                    "vcse_p_success": "live (VCSE)",
                }
            )
            st.dataframe(
                display.style.format(
                    {
                        "target x": "{:.1f}",
                        "target y": "{:.1f}",
                        "stored (GBM)": "{:.4f}",
                        "live (VCSE)": "{:.4f}",
                        "difference": "{:+.4f}",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                f"Model: {record['name']}, {record['n_parameters']:,} parameters, "
                f"best epoch {record['best_epoch']}, run on CPU. The two columns "
                "disagreeing is expected and is the point of the comparison — the "
                "stored one is gradient boosting, and the VCSE beat it by ΔBrier "
                "−0.0034 with the interval clear of zero."
            )

st.divider()
st.caption(
    "Reading a negative DQ: the player chose an option the model valued below what a "
    "typical player would have managed from that position. It is a statement about a "
    "partially-observed model's view, not about the player."
)
