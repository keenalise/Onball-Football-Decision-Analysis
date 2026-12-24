"""Can a metric with no ground truth be validated at all?"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from beyond_the_result.gui import caching as cache
from beyond_the_result.gui import components as ui

st.set_page_config(
    page_title="Evaluation · Beyond the Result", page_icon="⚽", layout="wide"
)
st.title("Evaluation")
st.caption(
    "Nobody can label a decision with its true quality, so DQ cannot be validated "
    "by prediction accuracy against anything. What can be established is whether "
    "it behaves like a measurement."
)

dq = cache.decision_quality()
if not dq.available:
    ui.missing_artefact(st, dq, "The evaluation report")
    st.stop()

split = st.selectbox(
    "Evaluation split",
    options=list(cache.loading.SPLITS),
    format_func=lambda s: cache.loading.SPLIT_LABELS[s],
    index=1,
)
battery = dq.data.get("meta_metrics", {}).get(split, {})
summary = dq.data.get("decision_quality", {}).get(split, {})

st.info(
    "**The Franks et al. (2016) battery.** Three properties a sports metric must "
    "have: it should separate players (**discrimination**), hold steady over time "
    "(**stability**), and not merely restate something we already had "
    "(**independence**). They pull against each other, which is the point — a "
    "metric that is merely stable may be measuring the player's position."
)

tab_discrimination, tab_independence, tab_distribution, tab_errors = st.tabs(
    ["Discrimination", "Independence", "DQ distribution", "Error analysis"]
)

# --------------------------------------------------------------------------- #
# Discrimination
# --------------------------------------------------------------------------- #

with tab_discrimination:
    rows = battery.get("discrimination", [])
    if not rows:
        st.info("No discrimination results for this split.")
    else:
        headline = next((r for r in rows if r["min_actions"] == 50), rows[0])
        ui.metric_row(
            st,
            [
                (
                    "Split-half reliability",
                    f"{headline['mean_correlation']:.3f}",
                    "Each player's actions split at random into halves, averaged, "
                    "and correlated across players. Repeated 20 times.",
                ),
                (
                    "Permutation null",
                    f"{headline['shuffled_mean']:+.3f}",
                    "The same computation with DQ reassigned across players, "
                    "preserving each player's action count.",
                ),
                (
                    "Spearman-Brown",
                    f"{headline['spearman_brown']:.3f}",
                    "Split-half understates full-sample reliability; this is the "
                    "standard correction, reported beside the raw value.",
                ),
                ("Players", f"{headline['n_players']:,}", "With at least 50 actions."),
                (
                    "Target met",
                    "no" if not headline["meets_target_0_5"] else "yes",
                    "The pre-registered target was 0.5.",
                ),
            ],
        )

        frame = pd.DataFrame(rows)
        melted = frame.melt(
            id_vars=["min_actions", "n_players"],
            value_vars=["mean_correlation", "shuffled_mean"],
            var_name="series",
            value_name="correlation",
        )
        melted["series"] = melted["series"].map(
            {"mean_correlation": "DQ", "shuffled_mean": "permutation null"}
        )
        chart = (
            ui.base_chart(melted, height=320)
            .mark_line(point=True, strokeWidth=2)
            .encode(
                x=alt.X("min_actions:Q", title="minimum actions per player"),
                y=alt.Y("correlation:Q", title="split-half correlation"),
                color=alt.Color(
                    "series:N", scale=ui.series_scale(["DQ", "permutation null"]), title=None
                ),
                tooltip=["min_actions", "series", "correlation", "n_players"],
            )
        )
        st.altair_chart(ui.apply_chrome(chart), width="stretch")
        st.markdown(
            """
**Why the null is the number that matters.** Split-half reliability rises with sample
size for *any* metric, including a purely random one — a player with 400 actions will
always look more consistent than one with 40. The null repeats the whole computation with
DQ shuffled *across* players, which destroys the player-value link while preserving every
player's volume. DQ sits clearly above it, so it is measuring something real; it sits
below 0.5, so it is measuring it weakly.

An earlier version of this null shuffled each player's *own* values, which leaves
split-half agreement untouched. It reported 0.954 against a real value of 0.958 and would
have made every genuine result look like noise.
            """
        )

# --------------------------------------------------------------------------- #
# Independence — this is H2
# --------------------------------------------------------------------------- #

with tab_independence:
    rows = battery.get("independence", [])
    if not rows:
        st.info("No independence results for this split.")
    else:
        frame = pd.DataFrame(rows)
        frame["metric"] = frame["against"].map(
            {
                "xt_added": "Threat added (xT)",
                "q_value_metric": "Raw action value Q",
                "goals_assists_per_90": "Goals + assists / 90",
            }
        ).fillna(frame["against"])
        chart = (
            ui.base_chart(frame, height=220)
            .mark_bar(cornerRadiusEnd=4, color=ui.SERIES_ORDER[0])
            .encode(
                x=alt.X(
                    "correlation:Q",
                    title="correlation with player-mean DQ",
                    scale=alt.Scale(domain=[-1, 1]),
                ),
                y=alt.Y("metric:N", sort="-x", title=None),
                tooltip=["metric", "correlation", "n_players"],
            )
        )
        rule = (
            alt.Chart(pd.DataFrame({"x": [0.5, -0.5]}))
            .mark_rule(color="#d03b3b", strokeDash=[4, 3])
            .encode(x="x:Q")
        )
        st.altair_chart(ui.apply_chrome(chart + rule), width="stretch")
        st.dataframe(
            frame[["metric", "correlation", "n_players", "independent_below_0_5"]].rename(
                columns={"independent_below_0_5": "independent"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            """
**This is the project's central claim.** If DQ simply reproduced expected threat, or the
raw action value it is built from, or goal involvement, it would be a reparametrisation
of existing work rather than a new measurement. Every correlation sits well inside the
threshold — so a high score on DQ is **not** just a player who takes part in goals.

Note the direction of the risk: a *high* correlation here would be a negative result for
the thesis, which is why the test is worth running rather than assuming.
            """
        )

# --------------------------------------------------------------------------- #
# Distribution
# --------------------------------------------------------------------------- #

with tab_distribution:
    played = cache.played(split, ("dq", "action_type", "position"))
    if played is None:
        st.info("Scored tables not built.")
    else:
        ui.metric_row(
            st,
            [
                ("Mean DQ", f"{summary.get('dq_mean', 0):+.2e}", "Essentially zero — by construction."),
                ("Standard deviation", f"{summary.get('dq_std', 0):.4f}", None),
                (
                    "Better than reference",
                    f"{summary.get('fraction_positive', 0):.1%}",
                    "Share of played actions scoring above the menu average.",
                ),
            ],
        )
        st.altair_chart(ui.dq_distribution(played["dq"].to_numpy()), width="stretch")
        st.markdown(
            """
**Mean DQ is zero, and that is forced by the definition.** `DQ` subtracts an expectation
taken under a policy *fitted to predict the action being scored*. The better that policy
gets, the closer the reference sits to the played action's own value. Accuracy of `π_ref`
and spread of `DQ` are in direct tension — so a future improvement to the reference policy
should be expected to *shrink* DQ, not grow it. This is a property to report, not a bug
to tune away.
            """
        )

# --------------------------------------------------------------------------- #
# Error analysis
# --------------------------------------------------------------------------- #

with tab_errors:
    errors = dq.data.get("error_analysis", {}).get(split, {})
    bias = (errors or {}).get("position_bias")
    if not bias:
        st.info("No error analysis for this split.")
    else:
        st.subheader("The failure mode this project expected to find")
        st.markdown(
            """
An earlier prototype of this work ranked **defenders and goalkeepers highest**, because
safe play is low-variance: a metric that rewards not losing the ball rewards never trying
anything. The analysis below tests for exactly that.
            """
        )
        strata = pd.DataFrame(bias["strata"])
        strata = strata.rename(columns={"value": "position", "mean": "mean DQ"})
        chart = (
            ui.base_chart(strata, height=260)
            .mark_bar(cornerRadiusEnd=4, color=ui.SERIES_ORDER[0])
            .encode(
                x=alt.X("mean DQ:Q", title="mean DQ of the action played"),
                y=alt.Y("position:N", sort="-x", title=None),
                tooltip=["position", "mean DQ", "n", "fraction_positive"],
            )
        )
        st.altair_chart(ui.apply_chrome(chart), width="stretch")
        st.dataframe(
            strata[["position", "n", "mean DQ", "standard_error", "fraction_positive"]],
            hide_index=True,
            width="stretch",
        )
        if bias["failure_mode_present"]:
            st.error(
                f"**Failure mode present.** Defensive positions score "
                f"{bias['defensive_advantage']:+.5f} above attacking ones "
                f"({bias['advantage_in_standard_errors']:.1f} standard errors). "
                "DQ is partly measuring risk aversion."
            )
        else:
            st.success(
                f"**The failure mode did not reproduce.** The gap runs the other way: "
                f"defensive positions sit {abs(bias['defensive_advantage']):.5f} *below* "
                f"attacking ones ({abs(bias['advantage_in_standard_errors']):.1f} "
                "standard errors). The likely reason is the reference policy itself — a "
                "goalkeeper's safe pass is compared against the options a goalkeeper "
                "actually has, not against a striker's shot."
            )

st.divider()
st.caption(
    "Source: `reports/decision_quality/decision_quality.json`. Accuracy, confusion "
    "matrices and F1 are deliberately absent: 84.8% of passes complete, so those "
    "metrics flatter a model that has learned nothing."
)
