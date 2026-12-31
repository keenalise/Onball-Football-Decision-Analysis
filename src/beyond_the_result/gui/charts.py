"""The pitch picture and the result charts.

Colours come from the project's validated palette. Every chart carries its
values as text, so nothing depends on telling two colours apart.
"""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
from matplotlib.figure import Figure
from mplsoccer import Pitch

from beyond_the_result.viz import palette

BLUE, ORANGE = palette.CATEGORICAL[:2]
TEAMMATE, OPPONENT = BLUE, palette.TEXT_MUTED

#: How many alternatives are numbered on the pitch.
N_ALTERNATIVES = 5


def alternatives(options: pd.DataFrame, limit: int = N_ALTERNATIVES) -> pd.DataFrame:
    """The unplayed options a typical player would most likely have taken.

    Ordered by likelihood, not by value: the highest of many noisy estimates is
    usually an overestimate, so a "best option" would mislead (CONTEXT.md §12).
    """
    chosen = options[~options["observed"]].nlargest(limit, "pi_ref").copy()
    chosen.insert(0, "number", range(1, len(chosen) + 1))
    return chosen


def pitch_figure(
    played: pd.Series, others: pd.DataFrame, players: list[dict[str, Any]]
) -> Figure:
    """One decision: who stood where, what was played, what else was likely."""
    figure = Figure(figsize=(9, 6.3), facecolor=palette.SURFACE)
    ax = figure.subplots()
    figure.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.07)
    pitch = Pitch(
        pitch_type="statsbomb", pitch_color=palette.SURFACE, line_color=palette.AXIS, linewidth=1.2
    )
    pitch.draw(ax=ax)

    for mate, colour, marker, name in (
        (True, TEAMMATE, "o", "Team-mate"),
        (False, OPPONENT, "s", "Opponent"),
    ):
        spots = [p["location"] for p in players if p["teammate"] is mate and not p["actor"]]
        if spots:
            ax.scatter(
                [s[0] for s in spots], [s[1] for s in spots], s=110, c=colour, marker=marker,
                edgecolors=palette.SURFACE, linewidths=1.5, zorder=3, label=name,
            )

    x, y = float(played["origin_x"]), float(played["origin_y"])
    for option in others[["number", "target_x", "target_y"]].to_dict("records"):
        tx, ty = float(option["target_x"]), float(option["target_y"])
        ax.plot([x, tx], [y, ty], color=palette.AXIS, lw=1.5, ls="--", zorder=2)
        ax.text(
            tx, ty - 3.2, str(option["number"]), ha="center", va="center",
            fontsize=11, fontweight="bold", color=palette.TEXT_PRIMARY, zorder=6,
            bbox={"boxstyle": "circle,pad=0.2", "fc": palette.SURFACE, "ec": palette.TEXT_SECONDARY},
        )
    ax.annotate(
        "", xy=(played["target_x"], played["target_y"]), xytext=(x, y), zorder=4,
        arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 3, "mutation_scale": 20},
    )
    ax.scatter([x], [y], s=190, c=ORANGE, marker="o", edgecolors=palette.TEXT_PRIMARY,
               linewidths=1.5, zorder=5, label="Player on the ball")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False,
              fontsize=11, labelcolor=palette.TEXT_PRIMARY)
    ax.annotate("Attacking this way →", (60, 3), ha="center", fontsize=10,
                color=palette.TEXT_SECONDARY)
    return figure


def bars(
    data: pd.DataFrame, *, label: str, value: str, highlight: str | None = None,
    axis_title: str, value_format: str = ".3f", target: float | None = None,
    target_label: str = "", domain: tuple[float, float] | None = None,
) -> Any:
    """Horizontal bars with the value written at the end of each."""
    colour: Any = alt.value(BLUE)
    if highlight is not None:
        colour = alt.condition(
            alt.datum[label] == highlight, alt.value(BLUE), alt.value(palette.AXIS)
        )
    scale = alt.Scale(domain=list(domain)) if domain else alt.Undefined
    base = alt.Chart(data.assign(label_x=data[value].clip(lower=0))).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X(f"{value}:Q", title=axis_title, scale=scale),
        tooltip=[alt.Tooltip(f"{label}:N", title="Item"),
                 alt.Tooltip(f"{value}:Q", title=axis_title, format=value_format)],
    )
    layers: list[Any] = [
        base.mark_bar(height=20, cornerRadiusEnd=4).encode(color=colour),
        base.mark_text(align="left", dx=6, color=palette.TEXT_PRIMARY, fontSize=13).encode(
            # A label at the tip of a negative bar would sit on top of the bar.
            x=alt.X("label_x:Q"), text=alt.Text(f"{value}:Q", format=value_format)
        ),
    ]
    if target is not None:
        line = alt.Chart(pd.DataFrame({"x": [target], "text": [target_label]}))
        layers += [
            line.mark_rule(color=palette.TEXT_PRIMARY, strokeDash=[5, 4]).encode(x="x:Q"),
            line.mark_text(align="right", dx=-6, color=palette.TEXT_PRIMARY, fontSize=13).encode(
                x="x:Q", y=alt.value(8), text="text:N"
            ),
        ]
    return alt.layer(*layers).properties(height=38 * len(data) + 80)


def training_chart(rows: list[dict[str, Any]]) -> alt.Chart:
    """Validation error of the model being trained now."""
    data = pd.DataFrame(rows)
    data = data[data["model"] == data["model"].max()]
    return (
        alt.Chart(data)
        .mark_line(point=alt.OverlayMarkDef(size=60), color=BLUE, strokeWidth=2)
        .encode(
            x=alt.X("epoch:Q", title="Training round (epoch)", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("error:Q", title="Error", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("epoch:Q", title="Round"),
                     alt.Tooltip("error:Q", title="Error", format=".5f")],
        )
        .properties(height=220)
    )
