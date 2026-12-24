"""Live inference for the decision explorer.

The one place the GUI runs a model. It runs **inference only** — never training,
never fitting — and it reuses the project's own tokeniser and checkpoint loader
rather than reimplementing either, so what the interface computes is what the
pipeline computes.

**Why it reads the candidate table rather than the scored one.** The scored
tables carry model *outputs* (`p_success`, `q_value`, `dq`) but not the 25
context features a set encoder consumes. Those live in
``data/processed/candidates``. Reading them back by key is what makes this
genuine inference on real features instead of a replay of a stored number.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.config import paths
from beyond_the_result.models import tokens as tok


class FeaturesUnavailableError(RuntimeError):
    """The candidate dataset is absent, so live scoring has no input."""


def load_candidate_features(
    split: str, match_id: str, event_id: str
) -> pd.DataFrame | None:
    """Feature rows for one decision's candidates, filtered at the Parquet layer."""
    root = paths.processed / "candidates"
    if not root.exists():
        return None
    import pyarrow.dataset as ds

    from beyond_the_result.features.extraction import ALL_COLUMNS

    dataset = ds.dataset(root, format="parquet", partitioning="hive")
    table = dataset.filter(
        (ds.field("split") == split)
        & (ds.field("match_id") == match_id)
        & (ds.field("event_id") == event_id)
    ).to_table(columns=list(ALL_COLUMNS))
    return table.to_pandas() if table.num_rows else None


def score_candidates(
    model: Any,
    scaler: Any,
    player_set: dict[str, Any],
    features: pd.DataFrame,
    *,
    token_config: tok.TokenConfig | None = None,
) -> np.ndarray:
    """Run a trained set encoder over one decision's candidates.

    Builds exactly the tensors ``models/dataset.py`` builds during evaluation:
    candidate-relative player tokens, a mask, and the context vector scaled by
    the **training** statistics carried in the checkpoint. Using the checkpoint's
    own scaler matters — standardising with this decision's statistics would
    give a different answer from the one the model was validated at.
    """
    import torch

    n = len(features)
    xs = np.asarray(player_set["player_x"], dtype=float)
    ys = np.asarray(player_set["player_y"], dtype=float)
    teammate = np.asarray(player_set["player_teammate"], dtype=bool)
    actor = np.asarray(player_set["player_actor"], dtype=bool)
    keeper = np.asarray(player_set["player_keeper"], dtype=bool)
    width = max(len(xs), 1)

    # One padded row per candidate: the same players, tokenised relative to each
    # candidate's own target.
    padded = {
        "player_x": np.tile(xs, (n, 1)) if len(xs) else np.zeros((n, 1)),
        "player_y": np.tile(ys, (n, 1)) if len(ys) else np.zeros((n, 1)),
        "player_teammate": np.tile(teammate, (n, 1)) if len(xs) else np.zeros((n, 1)),
        "player_actor": np.tile(actor, (n, 1)) if len(xs) else np.zeros((n, 1)),
        "player_keeper": np.tile(keeper, (n, 1)) if len(xs) else np.zeros((n, 1)),
    }
    mask = np.ones((n, width), dtype=bool) if len(xs) else np.zeros((n, 1), dtype=bool)

    token_array, token_mask = tok.tokenise_batch(
        **padded,
        mask=mask,
        origin=features[["origin_x", "origin_y"]].to_numpy(dtype=np.float64),
        target=features[["target_x", "target_y"]].to_numpy(dtype=np.float64),
        config=token_config,
    )
    context = features[list(tok.CONTEXT_COLUMNS)].to_numpy(dtype=np.float32)
    scaled = scaler.transform(context)

    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(token_array),
            torch.from_numpy(token_mask),
            torch.from_numpy(scaled),
        )
        return torch.sigmoid(logits).cpu().numpy()


def score_passes_live(
    model: Any,
    scaler: Any,
    player_set: dict[str, Any],
    split: str,
    match_id: str,
    event_id: str,
) -> pd.DataFrame | None:
    """Score one decision's pass candidates with a trained set encoder.

    Returns a frame aligned to the candidate rows, or None when the candidate
    dataset is absent — in which case the caller shows the stored probabilities
    and says why, rather than inventing a comparison.
    """
    features = load_candidate_features(split, match_id, event_id)
    if features is None or features.empty:
        return None
    passes = features[features["action_type_pass"]].reset_index(drop=True)
    if passes.empty:
        return None
    probabilities = score_candidates(model, scaler, player_set, passes)
    return pd.DataFrame(
        {
            "candidate_index": passes["candidate_index"].to_numpy(),
            "target_x": passes["target_x"].to_numpy(),
            "target_y": passes["target_y"].to_numpy(),
            "observed": passes["observed"].to_numpy(),
            "vcse_p_success": probabilities,
        }
    )
