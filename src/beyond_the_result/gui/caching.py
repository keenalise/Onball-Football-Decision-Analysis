"""Streamlit-cached wrappers around :mod:`beyond_the_result.gui.loading`.

The split is deliberate. ``loading`` is plain Python and is unit-tested without
Streamlit in the process; this module adds the caching and nothing else. That
keeps the readers testable and keeps the cache policy in one reviewable place.

**Why caching is a correctness concern here, not an optimisation.** The scored
tables total 239 MB and the cross-domain one alone holds 3.58M rows. Streamlit
re-executes a page top to bottom on every widget interaction, so an uncached
read would re-parse those files each time a selector moved. The requirement that
"expensive model operations must not block the interface" is met by making the
expensive things happen exactly once per process.

Two decorators, used deliberately:

``@st.cache_data``
    for values that are *data* — reports, dataframes. Streamlit hashes the
    arguments and stores a copy, so a page mutating the result cannot corrupt
    the cache for the next caller.
``@st.cache_resource``
    for things that must **not** be copied — the torch model. A checkpoint is
    loaded once and shared; copying it per call would defeat the purpose.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from beyond_the_result.gui import loading

#: Reports are small and change only when a script is re-run. An hour is long
#: enough for a demonstration and short enough that a re-run during one shows up.
REPORT_TTL: int = 3600


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def system_status() -> loading.SystemStatus:
    return loading.system_status()


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def baselines() -> loading.Artefact:
    return loading.load_baselines()


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def xt_grid() -> loading.Artefact:
    return loading.load_xt_grid()


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def set_models() -> loading.Artefact:
    return loading.load_set_models()


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def decision_quality() -> loading.Artefact:
    return loading.load_decision_quality()


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def ablations() -> loading.Artefact:
    return loading.load_ablations()


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def component_ablations() -> loading.Artefact:
    return loading.load_component_ablations()


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def cross_domain() -> loading.Artefact:
    return loading.load_cross_domain()


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def build_manifest(name: str) -> loading.Artefact:
    return loading.load_build_manifest(name)


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def match_index() -> dict[str, loading.MatchRow]:
    return loading.load_match_index()


@st.cache_data(ttl=REPORT_TTL, show_spinner="Loading scored decisions…")
def played(split: str, columns: tuple[str, ...] | None = None) -> pd.DataFrame | None:
    """Played actions for one split.

    ``columns`` is a tuple rather than a list because Streamlit hashes the
    arguments to key the cache, and a list is unhashable.
    """
    return loading.load_played(split, list(columns) if columns else None)


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def menu(split: str, match_id: str, event_id: str) -> pd.DataFrame | None:
    """One decision's full candidate menu. Filtered at the Parquet layer."""
    return loading.load_menu(split, match_id, event_id)


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def player_set(match_id: str, event_id: str) -> dict[str, Any] | None:
    return loading.load_player_set(match_id, event_id)


@st.cache_data(ttl=REPORT_TTL, show_spinner=False)
def candidate_features(split: str, match_id: str, event_id: str) -> pd.DataFrame | None:
    """Feature rows for one decision's candidates.

    The scored tables carry model *outputs* only, so the candidate geometry the
    pitch view draws — and the context vector live inference consumes — has to
    come from `data/processed/candidates`.
    """
    from beyond_the_result.gui import inference

    return inference.load_candidate_features(split, match_id, event_id)


# --------------------------------------------------------------------------- #
# Live inference
# --------------------------------------------------------------------------- #


@st.cache_resource(show_spinner="Loading the trained model…")
def load_checkpoint(name: str = "vcse") -> tuple[Any, Any, dict[str, Any]] | None:
    """A trained set-model checkpoint, loaded once per process.

    ``cache_resource`` rather than ``cache_data``: a torch module must be shared,
    not copied. Returns None when the checkpoint is absent, so the page can say
    the model has not been trained rather than failing.

    This is the only place the GUI touches a model at all, and it only runs
    inference — never training.
    """
    from beyond_the_result.config import paths

    path = paths.models_dir / "set_models" / f"{name}.pt"
    if not path.is_file():
        return None
    try:
        from beyond_the_result.models import training
    except ImportError:
        # torch is an optional extra; without it the GUI still shows every
        # saved result, just not live inference.
        return None
    model, scaler, record = training.load_checkpoint(path, device="cpu")
    return model, scaler, record


def clear_all() -> None:
    """Drop every cache. Wired to a sidebar control so a demonstrator can pick
    up a pipeline re-run without restarting the app."""
    st.cache_data.clear()
    st.cache_resource.clear()
