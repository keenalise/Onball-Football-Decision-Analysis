"""Colour and style constants for thesis figures.

**Single mode, by design.** A thesis is read on paper and in a PDF, so every
figure is built for a light surface. There is no dark variant; adding one would
be two palettes to keep validated for no reader.

**The palette is validated, not chosen by eye.** The categorical slots below were
checked with the data-visualisation skill's `validate_palette.js` against the
light surface `#fcfcfb`:

- lightness band: all four inside L 0.43-0.77 — PASS
- chroma floor: all four >= 0.1 — PASS
- CVD separation: worst adjacent pair yellow<->aqua, Delta-E 9.1 (protan) — PASS
  (target >= 8 on OKLab x100)
- normal-vision floor: worst adjacent 22.9 — PASS (floor 15)
- contrast vs surface: aqua (2.74) and yellow (2.11) fall below 3:1 — **WARN**

That last one is not dismissable. It triggers the **relief rule**: any series
drawn in aqua or yellow must carry a *visible direct label*, not identity by
colour alone. :func:`label_series_directly` exists so that obligation is met by
construction rather than remembered.

Two further rules this module enforces by only offering the right constants:

- **Sequential means one hue, light to dark** (:data:`SEQUENTIAL_BLUE`). A
  rainbow ramp on magnitude invents structure; the xT surface uses this.
- **Diverging means two opposed hues around a neutral grey**
  (:data:`DIVERGING_BLUE_RED`). Blue<->aqua was rejected upstream because both
  read cool, so the midpoint stops reading as "nothing".
"""

from __future__ import annotations

from typing import Any

#: Chart surface. Figures are saved on this rather than pure white so the
#: recessive grid and axis ink sit correctly against it.
SURFACE: str = "#fcfcfb"

#: Text ink. Series colour never carries text; labels and values wear these.
TEXT_PRIMARY: str = "#0b0b0b"
TEXT_SECONDARY: str = "#52514e"
TEXT_MUTED: str = "#8a8880"

#: Recessive chrome.
GRID: str = "#e5e4e0"
AXIS: str = "#c3c2b7"

#: Categorical slots **in fixed order**. Assigned by entity, never cycled and
#: never reordered by rank: a reader who learned "Deep Sets is aqua" must not be
#: shown aqua meaning something else after a filter.
CATEGORICAL: tuple[str, ...] = (
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua      - below 3:1, needs a direct label
    "#eda100",  # 4 yellow    - below 3:1, needs a direct label
)

#: Slots whose contrast against the surface is under 3:1. Drawing a series in one
#: of these obliges a visible direct label (the relief rule).
NEEDS_RELIEF: frozenset[str] = frozenset({"#1baf7a", "#eda100"})

#: Only the first three slots clear the **all-pairs** floors, which is the
#: pairlist that applies to scatter and bubble charts. Past three, a scatter
#: must use emphasis or facet rather than a fourth hue.
MAX_SCATTER_SERIES: int = 3

#: Sequential ramp for continuous magnitude: one hue, light to dark. The lightest
#: step means "near zero".
SEQUENTIAL_BLUE: tuple[str, ...] = (
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)

#: Diverging poles plus a neutral midpoint, for signed quantities.
DIVERGING_BLUE_RED: tuple[str, str, str] = ("#2a78d6", "#f0efec", "#d03b3b")

#: Status colours are reserved for state and never reused as "series 5". They
#: always ship with a label, never colour alone.
STATUS: dict[str, str] = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

#: Grey for de-emphasised marks, used by the emphasis pattern: when the story is
#: one point among many, highlight it and grey the rest rather than spending
#: eight hues on identity the labels already carry.
MUTED_MARK: str = "#b9b8b1"


def sequential_colormap(name: str = "btr_blue") -> Any:
    """A matplotlib colormap from :data:`SEQUENTIAL_BLUE`.

    Built from the ramp's own steps so the figure and any HTML rendering of the
    same data agree, rather than matplotlib's own blues approximating them.
    """
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, list(SEQUENTIAL_BLUE))


def diverging_colormap(name: str = "btr_blue_red") -> Any:
    """A matplotlib colormap from :data:`DIVERGING_BLUE_RED`."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, list(DIVERGING_BLUE_RED))


def series_colour(index: int) -> str:
    """Colour for categorical slot ``index`` (0-based), in fixed order.

    Raises rather than cycling: a ninth hue is indistinguishable from an existing
    slot under colour-vision deficiency, so the answer is to fold the tail into
    "other" or to facet, never to generate one.
    """
    if not 0 <= index < len(CATEGORICAL):
        raise IndexError(
            f"categorical slot {index} is out of range; {len(CATEGORICAL)} slots "
            "are defined. Fold the tail into 'other' or facet into small "
            "multiples rather than cycling hues."
        )
    return CATEGORICAL[index]


def apply_style() -> None:
    """Set the matplotlib defaults every figure in this project shares.

    Thin marks, recessive chrome, text in text ink. Called by each figure
    function so a figure drawn in a notebook matches one drawn by the script.
    """
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "font.size": 9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def label_series_directly(
    ax: Any, x: float, y: float, text: str, colour: str, **kwargs: Any
) -> None:
    """Place a direct label beside a series end point.

    The relief rule's mechanism: identity reaches the reader through this label,
    so a low-contrast slot is still legible. The label itself is drawn in text
    ink, not in the series colour -- a colour-blind reader gets the name either
    way, and the coloured mark beside it carries the association.
    """
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=8,
        color=TEXT_SECONDARY,
        **kwargs,
    )
