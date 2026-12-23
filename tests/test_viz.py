"""Tests for the thesis figures.

A figure is an argument made visually, so the properties worth testing are the
ones that would make it argue something false:

1. **No dual axis.** Two y-scales on one plot invent a correlation by choosing
   how the scales line up. No figure here may produce a twinned axis.
2. **Categorical hues are never cycled.** A ninth slot is indistinguishable from
   an existing one under colour-vision deficiency, so asking for one must raise
   rather than wrap around.
3. **Coincident points merge their labels.** `baseline` and `menu_no_retain`
   land on exactly the same coordinates — that is the finding that the learned
   reference policy gives retain no mass — and overprinting two names on one
   marker would hide it.
"""

from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from beyond_the_result.viz import figures as fig_mod  # noqa: E402
from beyond_the_result.viz import palette as pal  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def _data_axes(fig) -> list:
    """Axes that carry data, excluding colorbars."""
    return [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]


# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #


def test_the_palette_is_the_validated_order() -> None:
    """Slots are fixed. Reordering them silently repaints every past figure."""
    assert pal.CATEGORICAL[:2] == ("#2a78d6", "#eb6834")
    assert len(pal.CATEGORICAL) == 4


def test_low_contrast_slots_are_flagged_for_relief() -> None:
    """aqua and yellow fall below 3:1 on the light surface, so any series drawn
    in them owes the reader a visible direct label."""
    assert {"#1baf7a", "#eda100"} == pal.NEEDS_RELIEF
    assert set(pal.CATEGORICAL) >= pal.NEEDS_RELIEF


def test_asking_past_the_last_slot_raises_rather_than_cycling() -> None:
    assert pal.series_colour(0) == pal.CATEGORICAL[0]
    with pytest.raises(IndexError, match=r"fold the tail|facet"):
        pal.series_colour(len(pal.CATEGORICAL))


def test_the_scatter_cap_is_below_the_categorical_count() -> None:
    """Only the first three slots clear the all-pairs floors a scatter needs."""
    assert pal.MAX_SCATTER_SERIES == 3
    assert len(pal.CATEGORICAL) > pal.MAX_SCATTER_SERIES


def test_the_sequential_ramp_is_one_hue_and_monotone() -> None:
    """A rainbow ramp on magnitude invents boundaries the data has not got."""
    from matplotlib.colors import to_rgb

    lightness = [sum(to_rgb(c)) / 3 for c in pal.SEQUENTIAL_BLUE]
    assert lightness == sorted(lightness, reverse=True), "ramp is not light → dark"


def test_the_diverging_pair_is_warm_against_cool_with_a_neutral_middle() -> None:
    from matplotlib.colors import to_rgb

    cool, middle, warm = (to_rgb(c) for c in pal.DIVERGING_BLUE_RED)
    assert cool[2] > cool[0], "the cool pole should be blue-dominant"
    assert warm[0] > warm[2], "the warm pole should be red-dominant"
    assert max(middle) - min(middle) < 0.05, "the midpoint must read as neutral"


def test_status_colours_are_separate_from_the_categorical_slots() -> None:
    """Status means state; reusing a status colour as 'series 5' destroys that."""
    assert not set(pal.STATUS.values()) & set(pal.CATEGORICAL)


# --------------------------------------------------------------------------- #
# The dual-axis ban
# --------------------------------------------------------------------------- #


def _simple_series(n: int = 3) -> dict:
    x = np.linspace(0.1, 0.9, 6)
    return {f"model {i}": (x, x * (0.8 + 0.1 * i)) for i in range(n)}


@pytest.mark.parametrize(
    "build",
    [
        lambda: fig_mod.reliability_diagram(_simple_series(2)),
        lambda: fig_mod.visibility_strata(_simple_series(3)),
        lambda: fig_mod.discrimination_curve(
            np.array([20, 50, 100]), np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0, 0.0])
        ),
        lambda: fig_mod.cross_domain_dumbbell(
            ["0-4", "5-6"], np.array([0.9, 0.91]), np.array([0.88, 0.89])
        ),
        lambda: fig_mod.paired_intervals(
            [{"label": "a vs b", "delta": -0.002, "ci_low": -0.003, "ci_high": -0.001}]
        ),
    ],
)
def test_no_figure_creates_a_second_y_scale(build) -> None:
    fig = build()
    assert len(_data_axes(fig)) == 1, "a twinned axis would be a dual-axis chart"


def test_the_xt_surface_has_exactly_one_colourbar() -> None:
    """Its legend is the scale; a sequential encoding without one is unreadable."""
    fig = fig_mod.xt_surface(np.random.default_rng(0).random((16, 12)))
    assert len(_data_axes(fig)) == 1
    assert len(fig.axes) == 2, "expected the pitch plus a colourbar"


# --------------------------------------------------------------------------- #
# Series limits
# --------------------------------------------------------------------------- #


def test_too_many_series_raises_rather_than_cycling_hues() -> None:
    too_many = _simple_series(len(pal.CATEGORICAL) + 1)
    with pytest.raises(ValueError, match="facet"):
        fig_mod.reliability_diagram(too_many)
    with pytest.raises(ValueError, match="facet"):
        fig_mod.visibility_strata(too_many)


def test_every_series_gets_a_direct_label() -> None:
    """Identity must not travel by colour alone — the relief rule."""
    series = _simple_series(3)
    fig = fig_mod.visibility_strata(series)
    ax = _data_axes(fig)[0]
    rendered = {t.get_text() for t in ax.texts}
    for name in series:
        assert name in rendered, f"{name} has no direct label"


# --------------------------------------------------------------------------- #
# The ablation frontier
# --------------------------------------------------------------------------- #


def _settings() -> list[dict]:
    return [
        {"name": "baseline", "discrimination": 0.2438, "dependence": 0.175},
        {"name": "menu_no_retain", "discrimination": 0.2438, "dependence": 0.175},
        {"name": "reference_max", "discrimination": 0.8955, "dependence": 0.908},
        {"name": "reference_p75", "discrimination": 0.4304, "dependence": 0.403},
    ]


def test_coincident_settings_share_one_merged_label() -> None:
    """`baseline` and `menu_no_retain` are the same point. Two names on one
    marker would overprint and hide that they coincide."""
    fig = fig_mod.ablation_frontier(_settings())
    ax = _data_axes(fig)[0]
    labels = [t.get_text() for t in ax.texts]
    assert "baseline = menu no retain" in labels
    assert "baseline" not in labels


def test_every_distinct_setting_is_plotted_once() -> None:
    fig = fig_mod.ablation_frontier(_settings())
    ax = _data_axes(fig)[0]
    # Four settings, three distinct coordinates.
    assert len(ax.collections) == 3


def test_the_failing_setting_is_emphasised_in_a_status_colour() -> None:
    """Emphasis, not eight hues: the story is one point among many."""
    fig = fig_mod.ablation_frontier(_settings())
    ax = _data_axes(fig)[0]
    colours = {
        matplotlib.colors.to_hex(c.get_facecolor()[0]).lower() for c in ax.collections
    }
    assert pal.STATUS["critical"] in colours
    assert pal.MUTED_MARK in colours, "non-story points should be de-emphasised"


def test_the_independence_threshold_is_drawn() -> None:
    fig = fig_mod.ablation_frontier(_settings())
    ax = _data_axes(fig)[0]
    assert any("independence" in t.get_text() for t in ax.texts)


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #


def test_a_caption_is_rendered_when_given() -> None:
    """A figure that cannot say where its numbers came from is not checkable."""
    fig = fig_mod.visibility_strata(_simple_series(2), caption="Source: somewhere")
    assert any("Source: somewhere" in t.get_text() for t in fig.texts)


def test_the_caption_clears_the_axis_label_on_a_short_figure() -> None:
    """The regression: a fixed figure-fraction offset collided with the x-label
    when three rows made a 2.5-inch figure."""
    fig = fig_mod.paired_intervals(
        [{"label": "a vs b", "delta": -0.002, "ci_low": -0.003, "ci_high": -0.001}],
        caption="Source: x",
    )
    caption = next(t for t in fig.texts if "Source" in t.get_text())
    # Scaled by height, so a short figure pushes the caption further down.
    assert caption.get_position()[1] < -0.1


def test_paired_intervals_label_the_verdict_not_just_the_colour() -> None:
    rows = [
        {"label": "wins", "delta": -0.003, "ci_low": -0.004, "ci_high": -0.002},
        {"label": "loses", "delta": 0.003, "ci_low": 0.002, "ci_high": 0.004},
        {"label": "unclear", "delta": 0.000, "ci_low": -0.002, "ci_high": 0.002},
    ]
    fig = fig_mod.paired_intervals(rows)
    ax = _data_axes(fig)[0]
    verdicts = {t.get_text() for t in ax.texts}
    assert {"wins", "loses", "inconclusive"} <= verdicts
