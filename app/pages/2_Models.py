"""The three components behind DQ, and how well each is calibrated."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from beyond_the_result.gui import caching as cache
from beyond_the_result.gui import components as ui

st.set_page_config(page_title="Models · Beyond the Result", page_icon="⚽", layout="wide")
st.title("Models")
st.caption(
    "DQ is not a learned quantity. It is arithmetic over three components, each "
    "of which can be validated on its own — which is the point of the decomposition."
)

dq = cache.decision_quality()
ladder = cache.set_models()
baselines = cache.baselines()

st.latex(
    r"\hat{Q}(s,a) = \underbrace{P(\text{success}\mid s,a)}_{\text{learned}}"
    r"\cdot \underbrace{V(s'_{\text{succ}})}_{\text{learned}}"
    r" + \big(1 - P\big)\cdot V(s'_{\text{fail}})"
)
st.markdown(
    "A single end-to-end network predicting `DQ` was rejected deliberately: there is "
    "**no label** for decision quality, so such a model could never be validated. "
    "Three separately-checkable parts can be."
)

tab_components, tab_ladder, tab_calibration = st.tabs(
    ["Components", "Set-model ladder", "Calibration"]
)

# --------------------------------------------------------------------------- #
# Components
# --------------------------------------------------------------------------- #

with tab_components:
    if not dq.available:
        ui.missing_artefact(st, dq, "The component report")
    else:
        split = st.selectbox(
            "Evaluation split",
            options=list(cache.loading.SPLITS),
            format_func=lambda s: cache.loading.SPLIT_LABELS[s],
            index=1,
            key="components_split",
        )
        rows = []
        for name, model in dq.data["success"]["models"].items():
            report = model["reports"].get(split)
            if not report:
                continue
            rows.append(
                {
                    "component": name,
                    "training rows": model["n_train"],
                    "base rate": round(model["base_rate"], 4),
                    "Brier": round(report["brier"], 5),
                    "ROC-AUC": round(report["roc_auc"], 4) if report["roc_auc"] else None,
                    "ECE": round(report["ece"], 4),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        retain = dq.data["success"]["retain_policy"]
        st.warning(
            f"""
**`retain` has no training rows at all, and that is not an oversight.**
No StatsBomb event means "keep the ball where it is", so holding possession is a purely
*counterfactual* option: the menu offers it on every decision and the data can never
label it. Its probability is **assumed** — currently `{retain['mode']}`, giving
{dq.data['success']['retention_base_rate']:.4f} — and reported as an assumption
everywhere it is used.

An ablation that removes it entirely moves DQ by **0.3% of one standard deviation**,
because the learned reference policy gives retain essentially no weight. The weakest
assumption in the pipeline turns out not to matter — but only because the policy is
learned rather than uniform.
            """
        )

        st.subheader("The reference policy")
        st.markdown(
            "`π_ref` answers *what would a typical player do here?*. It is a **listwise "
            "conditional logit**: it scores every option on the menu and is trained to "
            "pick out the one actually played, which is exactly the distribution DQ "
            "consumes."
        )
        policy_rows = []
        for name, policy in dq.data["selection"].items():
            report = policy["reports"].get(split)
            if report:
                policy_rows.append(
                    {
                        "policy": name,
                        "cross-entropy": round(report["cross_entropy"], 4),
                        "vs uniform": round(report["uniform_cross_entropy"], 4),
                        "skill": round(report["skill_vs_uniform"], 4),
                        "top-1": round(report["top_k"]["1"], 4),
                        "top-5": round(report["top_k"]["5"], 4),
                    }
                )
        st.dataframe(pd.DataFrame(policy_rows), hide_index=True, width="stretch")
        st.caption(
            f"Selected on validation skill: **{dq.data['selected_policy']}**. "
            "A uniform policy scores top-1 of 0.000 because, with every option equally "
            "likely, ties are resolved pessimistically — it never ranks the played "
            "action first."
        )

# --------------------------------------------------------------------------- #
# The ladder
# --------------------------------------------------------------------------- #

with tab_ladder:
    if not ladder.available:
        ui.missing_artefact(st, ladder, "The set-model ladder")
    else:
        st.markdown(
            """
A freeze frame is a **variable-size, unordered set** of players. Three architectures were
trained on exactly the same data with exactly the same loop, each differing from the one
below it in a single respect, so a difference in score is attributable.
            """
        )
        split = st.selectbox(
            "Evaluation split",
            options=list(cache.loading.SPLITS),
            format_func=lambda s: cache.loading.SPLIT_LABELS[s],
            index=1,
            key="ladder_split",
        )
        rows = []
        for name, model in ladder.data["models"].items():
            report = model["reports"].get(split)
            if report:
                rows.append(
                    {
                        "architecture": name,
                        "parameters": model["n_parameters"],
                        "best epoch": model["best_epoch"],
                        "Brier": round(report["brier"], 5),
                        "ROC-AUC": round(report["roc_auc"], 4) if report["roc_auc"] else None,
                        "ECE": round(report["ece"], 4),
                    }
                )
        baseline_rows = []
        for entry in ladder.data.get("baselines", []):
            report = entry["reports"].get(split)
            if report:
                baseline_rows.append(
                    {
                        "architecture": entry["name"] + "  (baseline)",
                        "parameters": None,
                        "best epoch": None,
                        "Brier": round(report["brier"], 5),
                        "ROC-AUC": round(report["roc_auc"], 4) if report["roc_auc"] else None,
                        "ECE": round(report["ece"], 4),
                    }
                )
        st.dataframe(
            pd.DataFrame(baseline_rows + rows).sort_values("Brier"),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "The **padded MLP sees the same raw players** as the set models and still "
            "loses to gradient boosting. That is what makes the gain attributable to "
            "permutation invariance rather than to having the players at all."
        )

        st.subheader("Training")
        choice = st.radio(
            "Architecture", list(ladder.data["models"]), horizontal=True, key="curve_model"
        )
        history = ladder.data["models"][choice].get("history", [])
        if history:
            st.altair_chart(ui.training_curve(history, choice), width="stretch")
            st.caption(
                "Early stopping watches **validation Brier**, never accuracy or AUC: a "
                "miscalibrated success model corrupts every downstream action value, and "
                "selecting on AUC would select for the metric that hides that failure."
            )

# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #

with tab_calibration:
    st.markdown(
        """
**Why calibration and not accuracy.** 84.8% of passes are completed, so a model that
predicts "completed" every time scores 85% accuracy and is worthless. This project never
reports accuracy, a confusion matrix, or an F1 score on these outcomes — they would
flatter a model that has learned nothing. `Q̂` is a weighted sum of probabilities, so what
matters is whether a stated 80% really happens 80% of the time.
        """
    )
    if not baselines.available:
        ui.missing_artefact(st, baselines, "The baseline report")
    else:
        split = st.selectbox(
            "Evaluation split",
            options=list(cache.loading.SPLITS),
            format_func=lambda s: cache.loading.SPLIT_LABELS[s],
            index=1,
            key="calibration_split",
        )
        curves: dict[str, pd.DataFrame] = {}
        for entry in baselines.data.get("pass_success", []):
            report = entry["reports"].get(split)
            if not report or not report.get("bins"):
                continue
            frame = pd.DataFrame([b for b in report["bins"] if b["count"] > 0])
            if len(frame) > 1:
                curves[entry["name"].replace("_", " ")] = frame
        if curves:
            st.altair_chart(ui.calibration_chart(curves), width="stretch")
            ece_rows = [
                {
                    "model": entry["name"],
                    "ECE": round(entry["reports"][split]["ece"], 5),
                    "calibration-in-the-large": round(
                        entry["reports"][split]["calibration_in_the_large"], 5
                    ),
                    "Brier": round(entry["reports"][split]["brier"], 5),
                }
                for entry in baselines.data.get("pass_success", [])
                if entry["reports"].get(split)
            ]
            st.dataframe(pd.DataFrame(ece_rows), hide_index=True, width="stretch")
            st.caption(
                "Expected calibration error is the mean gap between a stated probability "
                "and what actually happened. Cross-domain it degrades roughly fivefold "
                "while AUC barely moves — ranking survives a domain shift that "
                "calibration does not, which is exactly the failure mode that would "
                "corrupt DQ."
            )
        else:
            st.info("No calibration bins were stored for this split.")

st.divider()
st.caption(
    "Sources: `reports/decision_quality/`, `reports/set_models/`, `reports/baselines/`."
)
