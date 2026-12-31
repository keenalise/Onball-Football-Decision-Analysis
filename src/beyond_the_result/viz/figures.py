"""Thesis figures, each built from a saved report rather than from live state.

Every function here takes already-measured numbers and returns a matplotlib
``Figure``. None of them fit a model or touch the corpus: a figure that can only
be produced by re-running a 25-minute pipeline is a figure nobody checks.

**Form is chosen before colour, per figure.** The notes on each function say what
the data's job is and why that job picks that chart type. Two choices are worth
stating up front because they are the ones most often got wrong:

- :func:`ablation_frontier` plots discrimination against dependence as a
  **scatter with emphasis** -- one hue plus grey, every point directly labelled --
  rather than seven categorical hues. The story is one point among many
  (``reference_max`` is the outlier), and seven hues would spend the colour
  channel on identity the labels already carry. It also could not be validated:
  only three categorical slots clear the all-pairs floors that scatter requires.
- Nothing here uses a **second y-axis**. Where two quantities of different scale
  matter, they get two panels. A dual axis invents a correlation by choosing how
  the scales line up.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from beyond_the_result.viz import palette as pal


def _finish(fig: Any, caption: str | None = None) -> Any:
    """Shared last step: a source note, so a figure carries its own provenance.

    The caption sits a fixed *physical* distance below the axes rather than a
    fixed fraction of the figure height. A fraction collides with the x-axis
    label on short figures -- which is exactly what happened to the paired
    comparison plot, where three rows make a 2.5-inch figure.
    """
    if not caption:
        return fig
    height = fig.get_figheight()
    # ~0.42 inch of clearance, expressed as a fraction of this figure's height.
    fig.text(
        0.0,
        -(0.42 / height),
        caption,
        fontsize=7,
        color=pal.TEXT_MUTED,
        ha="left",
        va="top",
    )
    return fig


# --------------------------------------------------------------------------- #
# 1. The value surface
# --------------------------------------------------------------------------- #


def xt_surface(grid: np.ndarray, *, caption: str | None = None) -> Any:
    """Expected Threat over the pitch.

    Job: **magnitude over space**. That is a sequential encoding, so it gets one
    hue light-to-dark with a scale legend -- never a rainbow, which would invent
    boundaries the data does not have.

    Args:
        grid: ``(n_x, n_y)`` fitted value surface, attacking towards +x.
    """
    from mplsoccer import Pitch

    pal.apply_style()
    pitch = Pitch(
        pitch_type="statsbomb",
        line_color=pal.TEXT_SECONDARY,
        linewidth=1.0,
        pitch_color=pal.SURFACE,
    )
    fig, ax = pitch.draw(figsize=(7.2, 4.8))

    # Grid is (x, y); imshow wants (row, col) = (y, x).
    image = ax.imshow(
        np.asarray(grid).T,
        extent=(0, 120, 0, 80),
        origin="lower",
        cmap=pal.sequential_colormap(),
        alpha=0.85,
        aspect="auto",
        zorder=0.5,
    )
    bar = fig.colorbar(image, ax=ax, fraction=0.030, pad=0.015)
    bar.set_label("P(possession ends in a goal)", fontsize=8, color=pal.TEXT_SECONDARY)
    bar.outline.set_edgecolor(pal.AXIS)
    bar.ax.tick_params(labelsize=7, colors=pal.TEXT_SECONDARY)
    ax.set_title("Expected Threat by pitch zone", pad=8)
    ax.annotate(
        "attacking direction →",
        xy=(0.5, -0.045),
        xycoords="axes fraction",
        ha="center",
        fontsize=8,
        color=pal.TEXT_MUTED,
    )
    return _finish(fig, caption)


# --------------------------------------------------------------------------- #
# 2. Calibration
# --------------------------------------------------------------------------- #


def reliability_diagram(
    models: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    caption: str | None = None,
) -> Any:
    """Predicted probability against observed frequency.

    Job: **agreement with a reference line**, which is why the diagonal is drawn
    first and in muted ink -- it is the thing being compared against, not a
    series. CONTEXT.md §13.1 asks for this explicitly: a miscalibrated success
    model corrupts every downstream action value, so calibration is reported
    ahead of ranking throughout this project.

    Args:
        models: ``name -> (predicted, observed)`` bin midpoints and rates.
    """
    import matplotlib.pyplot as plt

    if len(models) > len(pal.CATEGORICAL):
        raise ValueError(
            f"{len(models)} series exceeds the {len(pal.CATEGORICAL)} validated "
            "categorical slots; facet into small multiples instead"
        )
    pal.apply_style()
    fig, ax = plt.subplots(figsize=(4.6, 4.4))

    ax.plot(
        [0, 1], [0, 1], color=pal.AXIS, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1
    )
    ax.annotate(
        "perfect calibration",
        xy=(0.62, 0.62),
        rotation=45,
        rotation_mode="anchor",
        fontsize=7,
        color=pal.TEXT_MUTED,
        ha="left",
        va="bottom",
    )

    for i, (name, (predicted, observed)) in enumerate(models.items()):
        colour = pal.series_colour(i)
        ax.plot(
            predicted,
            observed,
            color=colour,
            marker="o",
            markersize=4,
            markeredgecolor=pal.SURFACE,
            markeredgewidth=0.8,
            zorder=3 + i,
            label=name,
        )
        # Every series is directly labelled, which also discharges the relief
        # rule for the low-contrast slots.
        pal.label_series_directly(ax, predicted[-1], observed[-1], name, colour)

    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title("Reliability of the pass-success models", pad=8)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal", adjustable="box")
    return _finish(fig, caption)


# --------------------------------------------------------------------------- #
# 3. The headline: reliability bought at the cost of independence
# --------------------------------------------------------------------------- #


def ablation_frontier(
    settings: list[dict[str, Any]],
    *,
    highlight: str = "reference_max",
    baseline: str = "baseline",
    caption: str | None = None,
) -> Any:
    """Discrimination against dependence, one point per ablation setting.

    Job: **a relationship between two measures across a handful of named cases**,
    with one case being the point of the chart. A scatter shows the trade-off as
    a frontier; emphasis (one hue plus grey) carries the story without spending
    seven hues on identity that direct labels already give. The shaded band marks
    the region where a setting stops being independent -- a setting that lands
    there is measuring the situation a player was in, not the choice they made.

    Args:
        settings: dicts with ``name``, ``discrimination``, ``dependence``
            (absolute correlation against raw action value).
        highlight: the setting to emphasise.
        baseline: the setting treated as the project's primary configuration.
    """
    import matplotlib.pyplot as plt

    pal.apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.6))

    ax.axhspan(0.5, 1.0, color=pal.STATUS["critical"], alpha=0.06, zorder=0)
    ax.axhline(0.5, color=pal.STATUS["critical"], linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(
        "fails independence (|r| ≥ 0.5)",
        xy=(0.02, 0.515),
        fontsize=7.5,
        color=pal.STATUS["critical"],
        va="bottom",
    )

    # Settings can land on exactly the same point -- `menu_no_retain` coincides
    # with `baseline` because the learned reference policy gives retain no mass,
    # which is a finding rather than a plotting accident. Merge their labels
    # instead of overprinting two names on one marker.
    merged: dict[tuple[float, float], list[str]] = {}
    for setting in settings:
        key = (round(float(setting["discrimination"]), 4), round(float(setting["dependence"]), 4))
        merged.setdefault(key, []).append(str(setting["name"]))

    for (x, y), names in merged.items():
        name = " = ".join(n.replace("_", " ") for n in names)
        is_highlight = highlight in names
        is_baseline = baseline in names
        if is_highlight:
            colour, size, weight = pal.STATUS["critical"], 90, "bold"
        elif is_baseline:
            colour, size, weight = pal.series_colour(0), 90, "bold"
        else:
            colour, size, weight = pal.MUTED_MARK, 55, "normal"
        ax.scatter(
            x,
            y,
            s=size,
            color=colour,
            edgecolor=pal.SURFACE,
            linewidth=1.2,
            zorder=4 if weight == "bold" else 3,
        )
        ax.annotate(
            name,
            xy=(x, y),
            xytext=(9, -3),
            textcoords="offset points",
            fontsize=7.5,
            fontweight=weight,
            color=pal.TEXT_PRIMARY if weight == "bold" else pal.TEXT_SECONDARY,
        )

    ax.set_xlabel("discrimination  (split-half reliability, higher = better)")
    ax.set_ylabel("dependence  |r| vs raw action value  (lower = better)")
    ax.set_title(
        "Reliability and independence pull against each other", pad=8
    )
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    return _finish(fig, caption)


# --------------------------------------------------------------------------- #
# 4. Degradation under falling visibility
# --------------------------------------------------------------------------- #


def visibility_strata(
    models: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    caption: str | None = None,
    ylabel: str = "skill vs the stratum's own base rate",
    title: str = "Performance by how much the camera saw",
) -> Any:
    """One line per model across visibility bands.

    Job: **change across an ordered dimension**, so a line. The x-axis is ordered
    (visible opponents), which is why this is not a bar chart.

    The measured curve is **U-shaped**, not monotonic, which is why no trend line
    is fitted: a least-squares slope through a U summarises nothing, and an
    earlier version of this analysis reported one whose sign flipped between
    splits.
    """
    import matplotlib.pyplot as plt

    if len(models) > len(pal.CATEGORICAL):
        raise ValueError(
            f"{len(models)} series exceeds the validated categorical slots; facet instead"
        )
    pal.apply_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.2))

    for i, (name, (x, y)) in enumerate(models.items()):
        colour = pal.series_colour(i)
        ax.plot(
            x,
            y,
            color=colour,
            marker="o",
            markersize=4.5,
            markeredgecolor=pal.SURFACE,
            markeredgewidth=0.8,
            label=name,
            zorder=3 + i,
        )
        pal.label_series_directly(ax, x[-1], y[-1], name, colour)

    ax.set_xlabel("visible opponents (mean of the band)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    ax.margins(x=0.16)
    return _finish(fig, caption)


# --------------------------------------------------------------------------- #
# 5. Reliability against volume
# --------------------------------------------------------------------------- #


def discrimination_curve(
    thresholds: np.ndarray,
    observed: np.ndarray,
    null: np.ndarray,
    *,
    target: float = 0.5,
    n_players: np.ndarray | None = None,
    caption: str | None = None,
) -> Any:
    """Split-half reliability against the minimum-actions threshold.

    Job: **a measure against an ordered parameter, with a reference**. Two series
    only -- the metric and its permutation null -- because the null is the thing
    that separates signal from the fact that reliability rises with sample size
    for any metric whatsoever.

    The player count at each threshold is annotated rather than plotted on a
    second axis: a dual axis here would imply the two scales line up.
    """
    import matplotlib.pyplot as plt

    pal.apply_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.2))

    ax.axhline(target, color=pal.AXIS, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(
        f"target r = {target}",
        xy=(thresholds[0], target),
        xytext=(0, 4),
        textcoords="offset points",
        fontsize=7.5,
        color=pal.TEXT_MUTED,
    )

    ax.plot(
        thresholds,
        observed,
        color=pal.series_colour(0),
        marker="o",
        markeredgecolor=pal.SURFACE,
        markeredgewidth=0.8,
        label="DQ",
        zorder=4,
    )
    ax.plot(
        thresholds,
        null,
        color=pal.MUTED_MARK,
        marker="o",
        markersize=4,
        markeredgecolor=pal.SURFACE,
        markeredgewidth=0.8,
        label="permutation null",
        zorder=3,
    )
    pal.label_series_directly(ax, thresholds[-1], observed[-1], "DQ", pal.series_colour(0))
    pal.label_series_directly(ax, thresholds[-1], null[-1], "null", pal.MUTED_MARK)

    if n_players is not None:
        for x, y, n in zip(thresholds, observed, n_players, strict=True):
            ax.annotate(
                f"n={int(n)}",
                xy=(x, y),
                xytext=(0, -13),
                textcoords="offset points",
                ha="center",
                fontsize=6.5,
                color=pal.TEXT_MUTED,
            )

    ax.set_xlabel("minimum actions per player")
    ax.set_ylabel("split-half correlation")
    ax.set_title("Reliability rises with volume — so the null is what matters", pad=8)
    ax.set_ylim(min(-0.08, float(np.min(null)) - 0.04), max(0.58, float(np.max(observed)) + 0.08))
    ax.margins(x=0.14)
    return _finish(fig, caption)


# --------------------------------------------------------------------------- #
# 6. Cross-domain, visibility-matched
# --------------------------------------------------------------------------- #


def cross_domain_dumbbell(
    bands: list[str],
    reference: np.ndarray,
    target: np.ndarray,
    *,
    reference_label: str = "men's",
    target_label: str = "women's",
    xlabel: str = "P(pass completed)",
    title: str = "Domain gap by visibility band",
    caption: str | None = None,
) -> Any:
    """Paired values per visibility band, joined by a connector.

    Job: **a paired comparison across a few ordered categories**. A dumbbell
    shows both the levels and the gap in one mark; grouped bars would show the
    levels and leave the gap to be eyeballed, which is the quantity that matters
    here.

    Two series only, so both clear the all-pairs colour floors.
    """
    import matplotlib.pyplot as plt

    pal.apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    y = np.arange(len(bands))

    for i, (lo, hi) in enumerate(zip(reference, target, strict=True)):
        ax.plot(
            [lo, hi],
            [y[i], y[i]],
            color=pal.AXIS,
            linewidth=2.0,
            solid_capstyle="round",
            zorder=2,
        )
    ax.scatter(
        reference, y, s=70, color=pal.series_colour(0), edgecolor=pal.SURFACE,
        linewidth=1.2, zorder=4, label=reference_label,
    )
    ax.scatter(
        target, y, s=70, color=pal.series_colour(1), edgecolor=pal.SURFACE,
        linewidth=1.2, zorder=4, label=target_label,
    )
    for i in range(len(bands)):
        ax.annotate(
            f"{target[i] - reference[i]:+.3f}",
            xy=(max(reference[i], target[i]), y[i]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
            color=pal.TEXT_SECONDARY,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(bands)
    ax.set_ylabel("visible opponents")
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", ncols=2)
    ax.margins(x=0.18)
    return _finish(fig, caption)


# --------------------------------------------------------------------------- #
# 7. Paired model comparisons
# --------------------------------------------------------------------------- #


def paired_intervals(
    comparisons: list[dict[str, Any]],
    *,
    xlabel: str = "Δ Brier vs gradient boosting  (negative favours the challenger)",
    title: str = "Paired match-level comparisons",
    caption: str | None = None,
) -> Any:
    """Point estimates with confidence intervals, one row per comparison.

    Job: **an estimate and its uncertainty across named comparisons**. A dot with
    whiskers, never a bar: a bar implies a magnitude measured from zero, while
    what matters here is whether the interval clears zero. The zero line is drawn
    because that is the decision boundary.

    Colour is by *outcome*, which is a genuine status, not identity -- and each
    row is labelled, so the status never travels by colour alone.
    """
    import matplotlib.pyplot as plt

    pal.apply_style()
    height = max(2.0, 0.55 * len(comparisons) + 1.0)
    fig, ax = plt.subplots(figsize=(6.6, height))
    y = np.arange(len(comparisons))

    ax.axvline(0.0, color=pal.TEXT_SECONDARY, linewidth=1.0, zorder=2)

    for i, row in enumerate(comparisons):
        low, high = float(row["ci_low"]), float(row["ci_high"])
        delta = float(row["delta"])
        wins = high < 0.0
        loses = low > 0.0
        colour = (
            pal.STATUS["good"] if wins else pal.STATUS["critical"] if loses else pal.MUTED_MARK
        )
        ax.plot([low, high], [y[i], y[i]], color=colour, linewidth=2.0,
                solid_capstyle="round", zorder=3)
        ax.scatter([delta], [y[i]], s=60, color=colour, edgecolor=pal.SURFACE,
                   linewidth=1.2, zorder=4)
        verdict = "wins" if wins else "loses" if loses else "inconclusive"
        ax.annotate(
            verdict,
            xy=(high if delta >= 0 else low, y[i]),
            xytext=(10 if delta >= 0 else -10, 0),
            textcoords="offset points",
            va="center",
            ha="left" if delta >= 0 else "right",
            fontsize=7,
            color=pal.TEXT_SECONDARY,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([str(r["label"]) for r in comparisons])
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=8)
    # Explicit limits: the default margins spread a handful of rows across the
    # whole panel, which reads as missing data rather than as three results.
    ax.set_ylim(len(comparisons) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.22)
    return _finish(fig, caption)
