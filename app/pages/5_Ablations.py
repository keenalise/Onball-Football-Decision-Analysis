"""What happens when the definition changes — and the cross-domain test."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from beyond_the_result.gui import caching as cache
from beyond_the_result.gui import components as ui

st.set_page_config(
    page_title="Ablations · Beyond the Result", page_icon="⚽", layout="wide"
)
st.title("Ablations and transfer")
st.caption(
    "Design choices are only defensible if the alternatives were measured. "
    "Two of the settings below exist to demonstrate errors the project avoided."
)

ablations = cache.ablations()
components = cache.component_ablations()
cross = cache.cross_domain()

tab_reference, tab_components, tab_cross = st.tabs(
    ["Reference policy", "Split design & features", "Cross-domain (RQ4)"]
)

# --------------------------------------------------------------------------- #
# The headline ablation
# --------------------------------------------------------------------------- #

with tab_reference:
    if not ablations.available:
        ui.missing_artefact(st, ablations, "The ablation grid")
    else:
        split = st.selectbox(
            "Split",
            options=[s for s in cache.loading.SPLITS if s in ablations.data["splits"]],
            format_func=lambda s: cache.loading.SPLIT_LABELS[s],
            index=1,
            key="ablation_split",
        )
        results = ablations.data["splits"][split]["results"]
        rows = []
        for result in results:
            discrimination = result.get("discrimination") or {}
            dependence = max(
                (abs(i["correlation"]) for i in result.get("independence", [])), default=0.0
            )
            rows.append(
                {
                    "setting": result["setting"]["name"].replace("_", " "),
                    "menu size": result["mean_menu_size"],
                    "DQ mean": result["dq_mean"],
                    "% positive": result["fraction_positive"],
                    "discrimination": discrimination.get("mean_correlation"),
                    "dependence": dependence,
                    "flag": "measures the situation"
                    if result.get("measures_situation_not_choice")
                    else "",
                }
            )
        frame = pd.DataFrame(rows)

        # Settings can land on exactly the same point — `menu no retain` sits on
        # top of `baseline` because the learned policy gives retain no reference
        # mass, which is a finding rather than a plotting accident. Merge their
        # labels so the coincidence is stated instead of overprinted. The thesis
        # figure does the same thing, for the same reason.
        frame["_key"] = list(
            zip(frame["discrimination"].round(4), frame["dependence"].round(4), strict=True)
        )
        merged = (
            frame.groupby("_key", sort=False)
            .agg(
                setting=("setting", " = ".join),
                **{
                    column: (column, "first")
                    for column in ("menu size", "DQ mean", "% positive",
                                   "discrimination", "dependence", "flag")
                },
            )
            .reset_index(drop=True)
        )

        st.subheader("Reliability is bought by giving up independence")
        points = (
            ui.base_chart(merged, height=380)
            .mark_circle(size=170, opacity=0.9)
            .encode(
                x=alt.X(
                    "discrimination:Q",
                    title="discrimination (higher = better)",
                    # Headroom so a label on the right-most point is not clipped.
                    scale=alt.Scale(domain=[0, 1.25]),
                ),
                y=alt.Y(
                    "dependence:Q",
                    title="dependence |r| vs raw action value (lower = better)",
                    scale=alt.Scale(domain=[0, 1]),
                ),
                color=alt.condition(
                    alt.datum.flag == "",
                    alt.value(ui.SERIES_ORDER[0]),
                    alt.value("#d03b3b"),
                ),
                tooltip=["setting", "discrimination", "dependence", "% positive", "flag"],
            )
        )
        labels = points.mark_text(align="left", dx=10, dy=-4, fontSize=11).encode(
            text="setting:N", color=alt.value("#52514e")
        )
        threshold = (
            alt.Chart(pd.DataFrame({"y": [0.5]}))
            .mark_rule(color="#d03b3b", strokeDash=[4, 3])
            .encode(y="y:Q")
        )
        st.altair_chart(ui.apply_chrome(points + labels + threshold), width="stretch")

        st.dataframe(
            frame.drop(columns=["_key"]).style.format(
                {
                    "menu size": "{:.2f}",
                    "DQ mean": "{:+.2e}",
                    "% positive": "{:.3f}",
                    "discrimination": "{:.4f}",
                    "dependence": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

        st.error(
            """
**Discrimination alone would have chosen the worst possible reference.**

Scoring DQ against the *maximum* of the menu — the definition the original project
proposal used — separates players almost perfectly (**0.896**, the highest measured). It
is also the one setting that **fails** the independence test, correlating **−0.91** with
the raw action value. It has become a sign-flipped proxy for *how good the situation
was*, so it is ranking players by the positions they occupy rather than by how they
choose.

That is precisely why all three meta-metrics are reported together. Picking a reference
on reliability — the obvious criterion — would have selected the definition this project
exists to argue against.
            """
        )

        bias = ablations.data["splits"][split].get("max_reference_bias", {})
        if bias.get("available"):
            st.caption(
                f"The same setting scores **{bias['max_reference_fraction_positive']:.3f}** "
                f"of played actions as positive, against "
                f"{bias['mean_reference_fraction_positive']:.3f} under the mean "
                "reference. A maximum over noisy estimates is biased upward, so every "
                "real decision ends up looking negative."
            )

# --------------------------------------------------------------------------- #
# Component-level ablations
# --------------------------------------------------------------------------- #

with tab_components:
    if not components.available:
        ui.missing_artefact(st, components, "The component ablations")
    else:
        data = components.data
        st.subheader("What the 360 freeze-frame data is worth")
        features = data.get("feature_set_summary", {})
        if features.get("available"):
            ui.metric_row(
                st,
                [
                    (
                        "Brier, all 29 features",
                        f"{features['brier_with_freeze_frame']:.5f}",
                        None,
                    ),
                    (
                        "Brier, event data only",
                        f"{features['brier_event_only']:.5f}",
                        "The 21 features that survive without a freeze frame.",
                    ),
                    (
                        "Improvement",
                        f"{features['brier_improvement']:+.5f}",
                        "Large next to every model difference measured in this "
                        "project — it justifies restricting the corpus to the one "
                        "open dataset with opponent positions.",
                    ),
                    (
                        "AUC",
                        f"{features['auc_event_only']:.4f} → "
                        f"{features['auc_with_freeze_frame']:.4f}",
                        None,
                    ),
                ],
            )

        st.subheader("What the leakage controls actually buy")
        contamination = data.get("contamination_summary", {})
        if contamination.get("available"):
            ui.metric_row(
                st,
                [
                    ("Clean split", f"{contamination['clean_brier']:.5f}", None),
                    (
                        "Same-match contamination",
                        f"{contamination['contaminated_brier']:.5f}",
                        "Trained on other actions from the same matches.",
                    ),
                    (
                        "Inflation",
                        f"{contamination['brier_inflation']:+.5f}",
                        f"{contamination['relative_inflation']:+.1%} — identical test "
                        "rows, matched training-set size.",
                    ),
                ],
            )
            st.info(
                """
**A small number, reported honestly.** Same-match contamination inflates Brier by about
**0.1%**. The match-level split discipline is still right — it is cheap and it guards
channels this test does not cover, notably player identity and temporal ordering — but
the thesis states the measured magnitude rather than implying it is large.

A first attempt at this comparison was **confounded** and said so: the leaky designs
scored *worse*, because they differed in which rows were tested and how many were trained
on as well as in leakage. It was replaced by the design above, which holds the test rows
identical and matches the training-set size.
                """
            )

# --------------------------------------------------------------------------- #
# Cross-domain
# --------------------------------------------------------------------------- #

with tab_cross:
    if not cross.available:
        ui.missing_artefact(st, cross, "The cross-domain report")
    else:
        st.subheader("Does the metric transfer to women's football?")
        rows = []
        for metric, entry in cross.data["metrics"].items():
            rows.append(
                {
                    "metric": metric,
                    "raw gap": entry["raw_gap"],
                    "matched gap": entry["matched_gap"],
                    "significant": entry["gap_is_significant"],
                    "verdict": "transfers"
                    if not entry["gap_is_significant"]
                    else ("gap widens when matched" if entry["matching_widens_the_gap"]
                          else "partly explained by coverage"),
                }
            )
        st.dataframe(
            pd.DataFrame(rows).style.format(
                {"raw gap": "{:+.2e}", "matched gap": "{:+.2e}"}
            ),
            hide_index=True,
            width="stretch",
        )

        st.success(
            """
**DQ transfers; its components do not — and the reason is structural.**

DQ's cross-domain gap is **indistinguishable from zero**, with split-half reliability
0.246 against 0.244 in-domain. But the pass-success model underneath it over-predicts
completion by **3.55 percentage points**.

Those are consistent because DQ is a **contrast taken within one decision**: the played
action and every alternative are scored by the same model, so a roughly additive domain
bias shifts both and cancels in the difference. DQ inherits the robustness of a
*difference* rather than the fragility of a *level*.
            """
        )

        entry = cross.data["metrics"].get("p_success")
        if entry and entry["strata"]:
            strata = pd.DataFrame(entry["strata"])
            melted = strata.melt(
                id_vars=["stratum"],
                value_vars=["reference_mean", "target_mean"],
                var_name="domain",
                value_name="P(success)",
            )
            melted["domain"] = melted["domain"].map(
                {"reference_mean": "men's", "target_mean": "women's"}
            )
            chart = (
                ui.base_chart(melted, height=280)
                .mark_circle(size=170)
                .encode(
                    x=alt.X("P(success):Q", scale=alt.Scale(zero=False)),
                    y=alt.Y("stratum:N", title="visible opponents"),
                    color=alt.Color(
                        "domain:N",
                        scale=ui.series_scale(["men's", "women's"]),
                        title=None,
                    ),
                    tooltip=["stratum", "domain", "P(success)"],
                )
            )
            st.altair_chart(ui.apply_chrome(chart), width="stretch")
            st.warning(
                """
**Visibility matching makes the component gap larger, not smaller.** It grows with
coverage — from −0.48 percentage points where the camera saw 0–4 opponents to **−7.23**
where it saw 9–11. So the failure is not "less is seen of women's football"; it is that
what the model learned to do with visible-opponent information does not generalise.

Reading the raw gap as lower decision quality in women's football would have been exactly
the harm the project's ethics section warns about — and a naive reading would have
supported it.
                """
            )

st.divider()
st.caption("Sources: `reports/ablations/`, `reports/cross_domain/`.")
