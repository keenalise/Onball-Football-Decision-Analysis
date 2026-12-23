"""Tests for the set-based architectures.

Three properties are load-bearing for the thesis's argument and are tested
directly rather than assumed:

1. **Deep Sets and VCSE are exactly permutation-invariant.** If they are not,
   they are not set encoders and §8.3-8.4's whole justification collapses.
2. **PaddedMLP is *not* permutation-invariant.** It is the control; a control
   that accidentally became invariant would measure nothing.
3. **An empty player set produces a finite output.** 12.8% of decisions have no
   360 freeze frame `[MEASURED]`, and max-pooling an empty set naturally yields
   ``-inf``. A NaN loss here would silently wreck a training run.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="requires the `deep` extra")

from beyond_the_result.models import neural  # noqa: E402
from beyond_the_result.models.tokens import CONTEXT_DIM, TOKEN_DIM  # noqa: E402

SET_MODELS = ("deep_sets", "vcse")
ALL_MODELS = ("padded_mlp", "deep_sets", "vcse")


def _batch(
    batch: int = 4, n: int = 6, seed: int = 0, empty_rows: tuple[int, ...] = ()
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(batch, n, TOKEN_DIM, generator=g)
    mask = torch.ones(batch, n, dtype=torch.bool)
    for r in empty_rows:
        mask[r] = False
    context = torch.randn(batch, CONTEXT_DIM, generator=g)
    return tokens, mask, context


def _eval(name: str, seed: int = 0) -> torch.nn.Module:
    """A model in eval mode: dropout off, so outputs are deterministic."""
    torch.manual_seed(seed)
    model = neural.build(name)
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Masked pooling
# --------------------------------------------------------------------------- #


def test_pooling_ignores_padded_positions() -> None:
    """Padding must be invisible: the same real players pool identically however
    much padding follows them."""
    x = torch.randn(2, 3, 5, generator=torch.Generator().manual_seed(1))
    mask = torch.ones(2, 3, dtype=torch.bool)
    tight = neural.masked_pool(x, mask)

    padded_x = torch.cat([x, torch.randn(2, 4, 5) * 100], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(2, 4, dtype=torch.bool)], dim=1)
    loose = neural.masked_pool(padded_x, padded_mask)

    assert torch.allclose(tight, loose, atol=1e-6)


def test_pooling_an_empty_set_returns_zero_not_negative_infinity() -> None:
    """The trap: `max` over an all-padded row is -inf, which becomes NaN loss."""
    x = torch.randn(3, 5, 8)
    mask = torch.zeros(3, 5, dtype=torch.bool)
    pooled = neural.masked_pool(x, mask)
    assert torch.all(torch.isfinite(pooled))
    assert torch.all(pooled == 0.0)


def test_pooling_mixes_empty_and_populated_rows_correctly() -> None:
    x = torch.ones(2, 4, 3)
    mask = torch.tensor([[True, True, False, False], [False, False, False, False]])
    pooled = neural.masked_pool(x, mask)
    dim = 3
    # row 0: sum 2, mean 1, max 1 | row 1: all zero
    assert torch.allclose(pooled[0, :dim], torch.full((dim,), 2.0))
    assert torch.allclose(pooled[0, dim : 2 * dim], torch.ones(dim))
    assert torch.allclose(pooled[0, 2 * dim :], torch.ones(dim))
    assert torch.all(pooled[1] == 0.0)


def test_pooling_is_order_invariant() -> None:
    x = torch.randn(1, 6, 4, generator=torch.Generator().manual_seed(2))
    mask = torch.ones(1, 6, dtype=torch.bool)
    order = torch.randperm(6, generator=torch.Generator().manual_seed(3))
    assert torch.allclose(
        neural.masked_pool(x, mask), neural.masked_pool(x[:, order], mask), atol=1e-6
    )


def test_pooling_provides_a_max_channel_so_minima_are_recoverable() -> None:
    """Two GBM aggregates are minima; sum-pooling alone could not match them."""
    assert "max" in neural.POOLING
    assert "sum" in neural.POOLING


# --------------------------------------------------------------------------- #
# Permutation invariance -- the defining property
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", SET_MODELS)
def test_set_models_are_permutation_invariant(name: str) -> None:
    model = _eval(name)
    tokens, mask, context = _batch(batch=3, n=8, seed=5)
    order = torch.randperm(8, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        a = model(tokens, mask, context)
        b = model(tokens[:, order], mask[:, order], context)
    assert torch.allclose(a, b, atol=1e-5), f"{name} is not permutation-invariant"


def test_the_padded_mlp_control_is_not_permutation_invariant() -> None:
    """If the control were invariant too, the comparison would measure nothing."""
    model = _eval("padded_mlp")
    tokens, mask, context = _batch(batch=3, n=8, seed=5)
    order = torch.randperm(8, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        a = model(tokens, mask, context)
        b = model(tokens[:, order], mask[:, order], context)
    assert not torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("name", SET_MODELS)
def test_set_models_ignore_trailing_padding(name: str) -> None:
    """A batch's width is an artefact of the widest member, so the narrow and
    wide forms of the same decision must score identically."""
    model = _eval(name)
    tokens, mask, context = _batch(batch=2, n=5, seed=11)
    wide_tokens = torch.cat([tokens, torch.randn(2, 7, TOKEN_DIM) * 50], dim=1)
    wide_mask = torch.cat([mask, torch.zeros(2, 7, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        a = model(tokens, mask, context)
        b = model(wide_tokens, wide_mask, context)
    assert torch.allclose(a, b, atol=1e-5)


# --------------------------------------------------------------------------- #
# Empty sets -- 12.8% of decisions have no freeze frame
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ALL_MODELS)
def test_an_all_empty_batch_produces_finite_output(name: str) -> None:
    model = _eval(name)
    tokens, mask, context = _batch(batch=4, n=6, empty_rows=(0, 1, 2, 3))
    with torch.no_grad():
        out = model(tokens, mask, context)
    assert torch.all(torch.isfinite(out)), f"{name} emitted NaN/inf on an empty set"


@pytest.mark.parametrize("name", ALL_MODELS)
def test_a_mixed_batch_produces_finite_output(name: str) -> None:
    model = _eval(name)
    tokens, mask, context = _batch(batch=4, n=6, empty_rows=(1, 3))
    with torch.no_grad():
        out = model(tokens, mask, context)
    assert torch.all(torch.isfinite(out))


@pytest.mark.parametrize("name", ALL_MODELS)
def test_gradients_are_finite_on_a_mixed_batch(name: str) -> None:
    """A NaN gradient from an empty row would poison every shared weight."""
    torch.manual_seed(0)
    model = neural.build(name)
    tokens, mask, context = _batch(batch=6, n=5, empty_rows=(0, 4))
    target = torch.randint(0, 2, (6,)).float()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(tokens, mask, context), target
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, f"{name} produced no gradients"
    assert all(torch.all(torch.isfinite(g)) for g in grads)


@pytest.mark.parametrize("name", ALL_MODELS)
def test_an_empty_set_still_uses_the_context(name: str) -> None:
    """With no players the model must fall back on context, not emit a constant."""
    model = _eval(name)
    tokens, mask, _ = _batch(batch=2, n=4, empty_rows=(0, 1))
    g = torch.Generator().manual_seed(21)
    out_a = model(tokens, mask, torch.randn(2, CONTEXT_DIM, generator=g))
    out_b = model(tokens, mask, torch.randn(2, CONTEXT_DIM, generator=g))
    assert not torch.allclose(out_a, out_b, atol=1e-4)


# --------------------------------------------------------------------------- #
# Shape, size and the registry
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ALL_MODELS)
def test_output_is_one_logit_per_row(name: str) -> None:
    model = _eval(name)
    tokens, mask, context = _batch(batch=7, n=9)
    with torch.no_grad():
        out = model(tokens, mask, context)
    assert out.shape == (7,)


@pytest.mark.parametrize("name", ALL_MODELS)
def test_models_stay_within_the_size_the_data_supports(name: str) -> None:
    """MODEL_RESEARCH.md §11.2: ~194k training rows support a few-million-
    parameter model and no more."""
    n = neural.count_parameters(neural.build(name))
    assert 0 < n < 5_000_000, f"{name} has {n:,} parameters"


def test_vcse_exposes_attention_weights_over_the_players() -> None:
    """The interpretability claim in §11.2.4 depends on these being readable."""
    model = _eval("vcse")
    tokens, mask, context = _batch(batch=3, n=7)
    with torch.no_grad():
        model(tokens, mask, context)
    weights = model.last_attention
    assert weights is not None
    assert weights.shape == (3, 7)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3), atol=1e-4)


def test_vcse_attention_puts_no_weight_on_padding() -> None:
    model = _eval("vcse")
    tokens, mask, context = _batch(batch=2, n=8)
    mask[:, 5:] = False
    with torch.no_grad():
        model(tokens, mask, context)
    assert model.last_attention is not None
    assert torch.all(model.last_attention[:, 5:] < 1e-6)


def test_an_unknown_architecture_name_raises() -> None:
    with pytest.raises(KeyError, match="unknown architecture"):
        neural.build("transformer_xl")


def test_the_registry_covers_the_declared_ladder() -> None:
    assert set(neural.ARCHITECTURES) == set(ALL_MODELS)
