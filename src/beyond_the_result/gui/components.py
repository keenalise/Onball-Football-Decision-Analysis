"""Shared presentation pieces for the demonstration GUI.

Charts are **Altair**, which ships with Streamlit, so interactivity costs no new
dependency and every chart gets hover tooltips by default. Colours come from
:mod:`beyond_the_result.viz.palette` — the same validated palette the thesis
figures use, so the screen and the printed document agree rather than drifting
into two different blues.

The rules inherited from that palette are enforced here, not left to each page:

- **Categorical hues are never cycled.** :func:`series_scale` raises past the
  validated slots instead of generating a ninth colour no colour-blind reader
  could separate from the first.
- **One axis per chart.** Nothing here builds a dual-axis chart; two measures of
  different scale get two charts.
- **Sequential means one hue, light to dark**; diverging means two opposed hues
  about a neutral grey.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.viz import palette as pal

#: Fixed hue order, by entity. Never reassigned by rank.
SERIES_ORDER: tuple[str, ...] = pal.CATEGORICAL


def series_scale(names: list[str]) -> Any:
    """An Altair colour scale binding names to the validated slots in order."""
    import altair as alt

    if len(names) > len(SERIES_ORDER):
        raise ValueError(
            f"{len(names)} series exceeds the {len(SERIES_ORDER)} validated "
            "categorical slots. Fold the tail into 'other' or facet — a ninth "
            "hue is indistinguishable from an existing one under CVD."
        )
    return alt.Scale(domain=names, range=list(SERIES_ORDER[: len(names)]))


def base_chart(data: pd.DataFrame, height: int = 300) -> Any:
    """An unconfigured Altair chart at the project's default height.

    Deliberately **not** configured here. Altair refuses to put a chart carrying
    `.configure_*` inside a layer, so styling a chart at creation makes it
    impossible to add a reference line to later. Chrome goes on the outermost
    chart instead, via :func:`apply_chrome`.
    """
    import altair as alt

    return alt.Chart(data).properties(height=height)


def apply_chrome(chart: Any) -> Any:
    """Apply the project's axis, view and legend styling to a finished chart.

    Call this **last**, on the outermost chart — after any layering or
    concatenation — or Altair raises.
    """
    return (
        chart.configure_axis(
            grid=True,
            gridColor=pal.GRID,
            gridWidth=0.6,
            domainColor=pal.AXIS,
            tickColor=pal.AXIS,
            labelColor=pal.TEXT_SECONDARY,
            titleColor=pal.TEXT_SECONDARY,
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_view(strokeWidth=0)
        .configure_legend(
            labelColor=pal.TEXT_SECONDARY,
            titleColor=pal.TEXT_SECONDARY,
            labelFontSize=11,
        )
    )


# --------------------------------------------------------------------------- #
# Metric presentation
# --------------------------------------------------------------------------- #


def metric_row(st: Any, metrics: list[tuple[str, str, str | None]]) -> None:
    """A row of headline numbers.

    Args:
        metrics: ``(label, value, help)`` triples. ``help`` carries the
            provenance or the caveat — a number on a dashboard with no note is
            a number nobody can check.
    """
    columns = st.columns(len(metrics))
    for column, (label, value, note) in zip(columns, metrics, strict=True):
        column.metric(label, value, help=note)


def status_badge(ready: bool) -> str:
    return "🟢 ready" if ready else "⚪ not built"


def missing_artefact(st: Any, artefact: Any, what: str) -> None:
    """Explain an absent artefact and name the command that makes it.

    Used wherever a panel cannot be drawn. The alternative — showing plausible
    numbers — would make the GUI untrustworthy everywhere, because a reader
    could no longer tell measured from invented.
    """
    st.info(f"**{what} is not available yet.**\n\n{artefact.missing_message()}")


# --------------------------------------------------------------------------- #
# The pitch
# --------------------------------------------------------------------------- #


def decision_pitch(
    player_set: dict[str, Any],
    menu: pd.DataFrame,
    *,
    highlight_index: int | None = None,
    max_candidates: int = 12,
) -> Any:
    """Draw one decision: the freeze frame, and the options considered.

    Shows what the model saw and what it weighed. Candidate actions are drawn as
    arrows from the ball, shaded by their action value, with the action actually
    played picked out. Only players the camera captured are drawn — an unseen
    player is absent rather than guessed at, which is the project's whole
    argument about partial observability made visible.

    ``menu`` must carry ``target_x``/``target_y`` alongside ``q_value``. The
    scored tables hold model outputs only, so the caller joins the candidate
    geometry on first — the alternative, inferring a target from an action type,
    would be drawing something the model never scored.
    """
    required = {"target_x", "target_y", "q_value"}
    missing = required - set(menu.columns)
    if missing:
        raise KeyError(
            f"decision_pitch needs {sorted(required)}; missing {sorted(missing)}. "
            "Join the candidate features from data/processed/candidates first."
        )
    from mplsoccer import Pitch

    pal.apply_style()
    pitch = Pitch(
        pitch_type="statsbomb",
        line_color=pal.TEXT_SECONDARY,
        linewidth=1.0,
        pitch_color=pal.SURFACE,
    )
    fig, ax = pitch.draw(figsize=(8.4, 5.6))

    origin = (float(player_set["origin_x"]), float(player_set["origin_y"]))
    xs = np.asarray(player_set["player_x"], dtype=float)
    ys = np.asarray(player_set["player_y"], dtype=float)
    teammate = np.asarray(player_set["player_teammate"], dtype=bool)
    actor = np.asarray(player_set["player_actor"], dtype=bool)
    keeper = np.asarray(player_set["player_keeper"], dtype=bool)

    # Candidate arrows, drawn under the players.
    shown = menu.nlargest(max_candidates, "q_value") if len(menu) > max_candidates else menu
    if len(shown):
        lo, hi = float(shown["q_value"].min()), float(shown["q_value"].max())
        span = max(hi - lo, 1e-9)
        cmap = pal.sequential_colormap()
        for _, row in shown.iterrows():
            is_played = bool(row.get("observed", False))
            shade = cmap(0.25 + 0.7 * (float(row["q_value"]) - lo) / span)
            ax.annotate(
                "",
                xy=(row["target_x"], row["target_y"]),
                xytext=origin,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": pal.STATUS["critical"] if is_played else shade,
                    "linewidth": 2.4 if is_played else 1.3,
                    "alpha": 1.0 if is_played else 0.75,
                    "shrinkA": 2,
                    "shrinkB": 2,
                },
                zorder=3 if not is_played else 4,
            )

    ax.scatter(
        xs[~teammate], ys[~teammate], s=130, color=pal.series_colour(1),
        edgecolor=pal.SURFACE, linewidth=1.4, zorder=5, label="opponent (visible)",
    )
    ax.scatter(
        xs[teammate & ~actor], ys[teammate & ~actor], s=130, color=pal.series_colour(0),
        edgecolor=pal.SURFACE, linewidth=1.4, zorder=5, label="team-mate (visible)",
    )
    if keeper.any():
        ax.scatter(
            xs[keeper], ys[keeper], s=150, facecolor="none",
            edgecolor=pal.TEXT_PRIMARY, linewidth=1.6, zorder=6, label="goalkeeper",
        )
    ax.scatter(
        [origin[0]], [origin[1]], s=190, marker="*", color=pal.STATUS["critical"],
        edgecolor=pal.SURFACE, linewidth=1.2, zorder=7, label="player on the ball",
    )

    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=4,
        frameon=False, fontsize=9,
    )
    ax.set_title(
        "What the camera saw, and the options on the menu",
        fontsize=11, color=pal.TEXT_PRIMARY, pad=8,
    )
    fig.text(
        0.5, -0.11,
        "Red arrow = the action actually played. Other arrows shaded by action "
        "value. Players the camera missed are absent, not inferred.",
        ha="center", fontsize=8, color=pal.TEXT_MUTED,
    )
    return fig


# --------------------------------------------------------------------------- #
# Chart builders
# --------------------------------------------------------------------------- #


def training_curve(history: list[dict[str, Any]], model: str) -> Any:
    """Train loss and validation Brier across epochs, as two stacked panels.

    Two panels rather than two y-axes: the quantities differ in scale, and
    aligning two scales on one plot invents a relationship between them.
    """
    import altair as alt

    frame = pd.DataFrame(history)
    loss = (
        alt.Chart(frame)
        .mark_line(color=pal.series_colour(0), strokeWidth=2)
        .encode(
            x=alt.X("epoch:Q", title=None),
            y=alt.Y("train_loss:Q", title="training loss", scale=alt.Scale(zero=False)),
            tooltip=["epoch", "train_loss", "validation_brier"],
        )
        .properties(height=140, title=f"{model} — training")
    )
    brier = (
        alt.Chart(frame)
        .mark_line(color=pal.series_colour(1), strokeWidth=2)
        .encode(
            x=alt.X("epoch:Q", title="epoch"),
            y=alt.Y(
                "validation_brier:Q",
                title="validation Brier",
                scale=alt.Scale(zero=False),
            ),
            tooltip=["epoch", "validation_brier"],
        )
        .properties(height=140)
    )
    return apply_chrome(alt.vconcat(loss, brier).resolve_scale(x="shared"))


def calibration_chart(models: dict[str, pd.DataFrame]) -> Any:
    """Reliability curves against the diagonal.

    The project's primary diagnostic: a miscalibrated success model corrupts
    every downstream action value, which is why calibration outranks ranking
    throughout (CONTEXT.md §13.1).
    """
    import altair as alt

    frames = []
    for name, frame in models.items():
        part = frame.copy()
        part["model"] = name
        frames.append(part)
    combined = pd.concat(frames, ignore_index=True)

    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(color=pal.AXIS, strokeDash=[4, 3], strokeWidth=1)
        .encode(x="x:Q", y="y:Q")
    )
    curves = (
        alt.Chart(combined)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("mean_predicted:Q", title="predicted probability",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("observed_rate:Q", title="observed frequency",
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("model:N", scale=series_scale(list(models)), title=None),
            tooltip=["model", "mean_predicted", "observed_rate", "count"],
        )
    )
    return apply_chrome((diagonal + curves).properties(height=340))


def dq_distribution(values: np.ndarray, *, bins: int = 60) -> Any:
    """Histogram of decision quality, with zero marked.

    Zero is the decision boundary — it is where a player matched the reference —
    so the chart marks it rather than leaving the reader to find it.
    """
    import altair as alt

    counts, edges = np.histogram(np.asarray(values, dtype=float), bins=bins)
    frame = pd.DataFrame(
        {
            "dq": (edges[:-1] + edges[1:]) / 2,
            "count": counts,
            "side": np.where((edges[:-1] + edges[1:]) / 2 >= 0, "better", "worse"),
        }
    )
    bars = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("dq:Q", title="DQ  (positive = better than the reference)"),
            y=alt.Y("count:Q", title="decisions"),
            color=alt.Color(
                "side:N",
                scale=alt.Scale(
                    domain=["worse", "better"],
                    range=[pal.DIVERGING_BLUE_RED[2], pal.DIVERGING_BLUE_RED[0]],
                ),
                title=None,
            ),
            tooltip=["dq", "count"],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [0.0]}))
        .mark_rule(color=pal.TEXT_SECONDARY, strokeWidth=1)
        .encode(x="x:Q")
    )
    return apply_chrome((bars + rule).properties(height=280))
