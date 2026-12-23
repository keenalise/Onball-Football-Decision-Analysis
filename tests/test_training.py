"""Tests for the training loop and the tensor assembly contract.

The loop is shared by all three architectures, so a bug here would bias the
whole §12.2 ladder in the same direction and be invisible in the comparison.
What is pinned down:

- early stopping selects on **Brier**, and restores the best epoch rather than
  the last;
- the context scaler is fitted on training data only;
- a learnable signal is actually learned (a loop that silently does nothing
  would otherwise look like "the architecture did not help").
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="requires the `deep` extra")

from beyond_the_result.models import neural, training  # noqa: E402
from beyond_the_result.models.dataset import (  # noqa: E402
    MAX_PLAYERS,
    ContextScaler,
    SplitBundles,
    TensorBundle,
)
from beyond_the_result.models.tokens import CONTEXT_DIM, TOKEN_DIM  # noqa: E402


def _bundle(n: int = 256, n_matches: int = 8, seed: int = 0, signal: bool = True) -> TensorBundle:
    """A synthetic split whose label depends on one token dimension.

    With ``signal=True`` the label is a deterministic function of how close the
    nearest player is to the lane, so a working model must beat the base rate.
    """
    rng = np.random.default_rng(seed)
    counts = rng.integers(1, MAX_PLAYERS, size=n)
    tokens = np.zeros((n, MAX_PLAYERS, TOKEN_DIM), dtype=np.float32)
    mask = np.zeros((n, MAX_PLAYERS), dtype=bool)
    for i, c in enumerate(counts):
        mask[i, :c] = True
        tokens[i, :c] = rng.normal(0, 0.3, (c, TOKEN_DIM)).astype(np.float32)
    lane = np.where(mask, tokens[:, :, 8], np.inf).min(axis=1)
    context = rng.normal(0, 1, (n, CONTEXT_DIM)).astype(np.float32)
    if signal:
        labels = (lane > np.median(lane)).astype(np.float32)
    else:
        labels = (rng.random(n) < 0.85).astype(np.float32)
    return TensorBundle(
        tokens=tokens,
        mask=mask,
        context=context,
        labels=labels,
        match_id=np.array([f"m{i % n_matches}" for i in range(n)]),
        aggregates=np.zeros((n, 4), dtype=np.float32),
        n_rows_before_frame_filter=n,
    )


def _bundles(seed: int = 0, signal: bool = True) -> SplitBundles:
    train = _bundle(256, seed=seed, signal=signal)
    return SplitBundles(
        train=train,
        evaluation={
            "validation": _bundle(128, seed=seed + 100, signal=signal),
            "test_in_domain": _bundle(128, seed=seed + 200, signal=signal),
        },
        scaler=ContextScaler.fit(train.context),
    )


def _config(**kw) -> training.TrainConfig:
    base = {"epochs": 4, "batch_size": 64, "device": "cpu", "patience": 10}
    base.update(kw)
    return training.TrainConfig(**base)


# --------------------------------------------------------------------------- #
# The scaler
# --------------------------------------------------------------------------- #


def test_scaler_standardises_training_data() -> None:
    x = np.random.default_rng(0).normal(5.0, 3.0, (500, CONTEXT_DIM)).astype(np.float32)
    scaler = ContextScaler.fit(x)
    out = scaler.transform(x)
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(out.std(axis=0), 1.0, atol=1e-3)


def test_scaler_survives_a_constant_column() -> None:
    """has_frame is constant once frameless rows are filtered out; dividing by a
    zero spread would make the whole column NaN."""
    x = np.ones((50, CONTEXT_DIM), dtype=np.float32)
    x[:, 0] = np.arange(50)
    out = ContextScaler.fit(x).transform(x)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[:, 1], 0.0)


def test_scaler_applies_training_statistics_to_other_splits() -> None:
    """An evaluation split must not be standardised by its own statistics; that
    would leak its distribution into the model's input."""
    rng = np.random.default_rng(1)
    train = rng.normal(0.0, 1.0, (400, CONTEXT_DIM)).astype(np.float32)
    shifted = rng.normal(10.0, 1.0, (400, CONTEXT_DIM)).astype(np.float32)
    scaler = ContextScaler.fit(train)
    out = scaler.transform(shifted)
    # The shift must survive: if it were re-centred, the model would never see it.
    assert out.mean() > 5.0


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["padded_mlp", "deep_sets", "vcse"])
def test_every_architecture_trains_without_error(name: str) -> None:
    bundles = _bundles()
    result = training.train(name, neural.build(name), bundles, _config(), progress=None)
    assert len(result.history) == 4
    assert result.n_train_rows == 256
    assert np.isfinite(result.best_validation_brier)


def test_training_actually_learns_a_learnable_signal() -> None:
    """Guards against a loop that runs but updates nothing."""
    bundles = _bundles(signal=True)
    result = training.train(
        "deep_sets", neural.build("deep_sets"), bundles, _config(epochs=30), progress=None
    )
    base_rate = bundles.evaluation["validation"].labels.mean()
    floor = base_rate * (1 - base_rate)
    assert result.best_validation_brier < floor, (
        f"Brier {result.best_validation_brier:.4f} did not beat the base-rate "
        f"floor {floor:.4f}; the loop may not be updating weights"
    )


def test_weights_change_during_training() -> None:
    bundles = _bundles()
    model = neural.build("deep_sets")
    before = [p.detach().clone() for p in model.parameters()]
    training.train("deep_sets", model, bundles, _config(), progress=None)
    after = list(model.parameters())
    assert any(not torch.allclose(b, a) for b, a in zip(before, after, strict=True))


def test_early_stopping_restores_the_best_epoch_not_the_last() -> None:
    """Reporting the final epoch after patience expired would report a model
    past its own optimum."""
    bundles = _bundles()
    result = training.train(
        "deep_sets",
        neural.build("deep_sets"),
        bundles,
        _config(epochs=40, patience=3),
        progress=None,
    )
    briers = [h.validation_brier for h in result.history]
    assert result.best_validation_brier == pytest.approx(min(briers))
    assert result.best_epoch == briers.index(min(briers)) + 1
    # The restored weights must reproduce the best score, not the last one.
    probabilities = training.predict(
        result.model, bundles.evaluation["validation"], result.scaler, device=torch.device("cpu")
    )
    from beyond_the_result.evaluation.metrics import brier_score

    assert brier_score(bundles.evaluation["validation"].labels, probabilities) == pytest.approx(
        result.best_validation_brier, abs=1e-6
    )


def test_early_stopping_triggers_on_patience() -> None:
    bundles = _bundles()
    result = training.train(
        "deep_sets",
        neural.build("deep_sets"),
        bundles,
        _config(epochs=100, patience=2),
        progress=None,
    )
    assert result.stopped_early
    assert len(result.history) < 100


def test_training_is_reproducible_for_a_fixed_seed() -> None:
    """Same seed, same curve -- initialisation included.

    `train` can only seed what happens after the model exists, so the seed has
    to reach `build` as well. Without that, two "identical" runs differ by
    initialisation luck and no comparison in the ladder is reproducible.
    """
    curves = []
    for _ in range(2):
        result = training.train(
            "deep_sets",
            neural.build("deep_sets", seed=7),
            _bundles(),
            _config(seed=7),
            progress=None,
        )
        curves.append([h.validation_brier for h in result.history])
    assert curves[0] == pytest.approx(curves[1])


def test_seeding_the_build_is_what_makes_initialisation_reproducible() -> None:
    """Pins the actual mechanism, so a refactor cannot quietly drop it."""
    first = neural.build("deep_sets", seed=11)
    second = neural.build("deep_sets", seed=11)
    assert all(
        torch.allclose(a, b)
        for a, b in zip(first.parameters(), second.parameters(), strict=True)
    )
    different = neural.build("deep_sets", seed=12)
    assert not all(
        torch.allclose(a, b)
        for a, b in zip(first.parameters(), different.parameters(), strict=True)
    )


def test_missing_validation_bundle_raises() -> None:
    train_bundle = _bundle(64)
    bundles = SplitBundles(
        train=train_bundle, evaluation={}, scaler=ContextScaler.fit(train_bundle.context)
    )
    with pytest.raises(ValueError, match="validation"):
        training.train("deep_sets", neural.build("deep_sets"), bundles, _config())


def test_unfitted_scaler_raises_rather_than_training_on_raw_context() -> None:
    bundles = _bundles()
    bundles.scaler = None
    with pytest.raises(ValueError, match="scaler"):
        training.train("deep_sets", neural.build("deep_sets"), bundles, _config())


# --------------------------------------------------------------------------- #
# Prediction and evaluation
# --------------------------------------------------------------------------- #


def test_predictions_are_probabilities_in_row_order() -> None:
    bundles = _bundles()
    result = training.train("deep_sets", neural.build("deep_sets"), bundles, _config())
    bundle = bundles.evaluation["validation"]
    probabilities = training.predict(result.model, bundle, result.scaler, device=torch.device("cpu"))
    assert probabilities.shape == (len(bundle),)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_batched_prediction_matches_a_single_batch() -> None:
    """Row order must survive batching, or every join downstream is wrong."""
    bundles = _bundles()
    result = training.train("deep_sets", neural.build("deep_sets"), bundles, _config())
    bundle = bundles.evaluation["validation"]
    small = training.predict(
        result.model, bundle, result.scaler, device=torch.device("cpu"), batch_size=7
    )
    large = training.predict(
        result.model, bundle, result.scaler, device=torch.device("cpu"), batch_size=10_000
    )
    assert np.allclose(small, large, atol=1e-6)


def test_evaluation_uses_the_training_base_rate_as_the_reference() -> None:
    bundles = _bundles()
    result = training.train("deep_sets", neural.build("deep_sets"), bundles, _config())
    training.evaluate(result, bundles)
    assert set(result.reports) == {"validation", "test_in_domain"}
    for report in result.reports.values():
        assert report.brier_baseline > 0.0


def test_the_record_is_serialisable() -> None:
    bundles = _bundles()
    result = training.train("deep_sets", neural.build("deep_sets"), bundles, _config())
    training.evaluate(result, bundles)
    d = result.as_dict()
    assert d["name"] == "deep_sets"
    assert d["n_parameters"] > 0
    assert len(d["history"]) == len(result.history)
    assert "validation" in d["reports"]


def test_bundle_summary_reports_empty_sets() -> None:
    bundle = _bundle(32)
    bundle.mask[0] = False
    assert bundle.summary()["rows_with_empty_set"] == 1
    assert bundle.summary()["rows"] == 32


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #


def test_a_checkpoint_round_trips_to_identical_predictions(tmp_path) -> None:
    """Phase 4 scores saved models rather than retraining them, so a restored
    checkpoint must predict exactly what the fitted model predicted."""
    bundles = _bundles()
    result = training.train("deep_sets", neural.build("deep_sets", seed=1), bundles, _config())
    bundle = bundles.evaluation["validation"]
    before = training.predict(
        result.model, bundle, result.scaler, device=torch.device("cpu")
    )

    path = training.save_checkpoint(result, tmp_path / "deep_sets.pt")
    model, scaler, record = training.load_checkpoint(path, device="cpu")
    after = training.predict(model, bundle, scaler, device=torch.device("cpu"))

    assert np.allclose(before, after, atol=1e-6)
    assert record["name"] == "deep_sets"


def test_a_checkpoint_carries_the_context_scaler(tmp_path) -> None:
    """The scaler is part of the input contract. A checkpoint restored without
    it would silently receive unscaled features and score nonsense."""
    bundles = _bundles()
    result = training.train("deep_sets", neural.build("deep_sets", seed=2), bundles, _config())
    path = training.save_checkpoint(result, tmp_path / "m.pt")
    _, scaler, _ = training.load_checkpoint(path, device="cpu")
    assert np.allclose(scaler.mean, result.scaler.mean)
    assert np.allclose(scaler.std, result.scaler.std)


def test_a_checkpoint_rebuilds_its_own_architecture(tmp_path) -> None:
    """The name travels with the weights, so a checkpoint cannot be loaded into
    the wrong architecture."""
    bundles = _bundles()
    result = training.train("vcse", neural.build("vcse", seed=3), bundles, _config(epochs=2))
    path = training.save_checkpoint(result, tmp_path / "vcse.pt")
    model, _, _ = training.load_checkpoint(path, device="cpu")
    assert isinstance(model, neural.VCSE)


def test_a_restored_checkpoint_is_in_eval_mode(tmp_path) -> None:
    """Left in training mode, dropout would make every scored prediction random."""
    bundles = _bundles()
    result = training.train("deep_sets", neural.build("deep_sets", seed=4), bundles, _config())
    path = training.save_checkpoint(result, tmp_path / "m.pt")
    model, _, _ = training.load_checkpoint(path, device="cpu")
    assert not model.training


def test_a_checkpoint_round_trips_a_non_default_architecture(tmp_path) -> None:
    """The name alone does not determine the shape: `n_blocks=0` is still a
    "vcse", and rebuilding it from defaults yields a module whose state_dict
    does not match. The config has to travel with the weights."""
    bundles = _bundles()
    config = neural.ModelConfig(n_blocks=0, embed_dim=32)
    result = training.train(
        "vcse", neural.build("vcse", config, seed=5), bundles, _config(epochs=2)
    )
    bundle = bundles.evaluation["validation"]
    before = training.predict(
        result.model, bundle, result.scaler, device=torch.device("cpu")
    )

    path = training.save_checkpoint(result, tmp_path / "ablated.pt")
    model, scaler, _ = training.load_checkpoint(path, device="cpu")

    assert model.config.n_blocks == 0
    assert model.config.embed_dim == 32
    after = training.predict(model, bundle, scaler, device=torch.device("cpu"))
    assert np.allclose(before, after, atol=1e-6)
