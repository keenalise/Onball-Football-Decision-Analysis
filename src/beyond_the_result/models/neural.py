"""Neural architectures over the player set (MODEL_RESEARCH.md §8.2-8.4).

Three rungs of a ladder, in the order §12.2 prescribes. Each differs from the one
below it in exactly one respect, so a difference in score is attributable:

1. :class:`PaddedMLP` (§8.2) -- the players in fixed slots, flattened. **Not**
   permutation-invariant. The control: it receives the same raw players as the
   set models, so beating it isolates the value of permutation invariance
   specifically, rather than the value of seeing players at all.
2. :class:`DeepSets` (§8.3) -- ``rho(pool(phi(x_i)))``. Permutation-invariant by
   construction (Zaheer et al., 2017).
3. :class:`VCSE` (§8.4) -- self-attention among players, then cross-attention
   from the candidate. Adds *pairwise* interaction to rung 2.

All three emit a single logit for ``P(success)``, take identical inputs, and are
trained by identical code, so the comparison is between model families and
nothing else.

**Masked pooling is the correctness-critical part of this module.** 15.5% of
training passes have no 360 freeze frame `[MEASURED]`, i.e. a genuinely empty
set. Max-pooling an empty set returns ``-inf``, which becomes a NaN loss and
silently destroys a training run. Every pooling path here is therefore written
to return exactly zero for an empty set, and ``tests/test_neural.py`` asserts it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from beyond_the_result.models.tokens import CONTEXT_DIM, TOKEN_DIM

#: Pooling functions applied in parallel and concatenated. Sum alone cannot
#: represent a minimum, and two of the aggregates the GBM gets for free
#: (`nearest_opponent_at_origin`, `nearest_opponent_at_target`) are minima. With
#: max-pooling present they are recoverable, so a loss by Deep Sets is a loss of
#: representation, not an artefact of the pooling choice (Corso et al., 2020).
POOLING: tuple[str, ...] = ("sum", "mean", "max")


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters. Defaults sized for ~194k training rows.

    Deliberately small: MODEL_RESEARCH.md §11.2 notes the data supports a
    few-million-parameter model and no more.
    """

    token_dim: int = TOKEN_DIM
    context_dim: int = CONTEXT_DIM
    #: Width of the per-player embedding phi.
    embed_dim: int = 64
    #: Width of the head that maps the pooled set + context to a logit.
    hidden_dim: int = 128
    dropout: float = 0.1
    #: VCSE only.
    n_heads: int = 4
    n_blocks: int = 2
    #: PaddedMLP only: how many fixed slots the players are poured into.
    max_players: int = 22


def masked_pool(x: Tensor, mask: Tensor) -> Tensor:
    """Permutation-invariant pooling over a padded set.

    Args:
        x: ``(batch, n, dim)`` per-element embeddings.
        mask: ``(batch, n)`` True where an element is real.

    Returns:
        ``(batch, dim * len(POOLING))``.

    An empty set pools to exactly zero in every channel -- including max, which
    would otherwise return ``-inf`` and poison the loss.
    """
    m = mask.unsqueeze(-1).to(x.dtype)
    masked = x * m
    count = m.sum(dim=1)

    total = masked.sum(dim=1)
    mean = total / count.clamp(min=1.0)
    # Fill padded positions with the dtype minimum so they never win the max,
    # then zero out rows that had nothing to choose between.
    filled = x.masked_fill(~mask.unsqueeze(-1), torch.finfo(x.dtype).min)
    maximum = filled.max(dim=1).values
    maximum = torch.where(count > 0, maximum, torch.zeros_like(maximum))

    return torch.cat([total, mean, maximum], dim=-1)


def _mlp(sizes: list[int], dropout: float) -> nn.Sequential:
    """A plain MLP with GELU activations; no activation on the final layer."""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class PaddedMLP(nn.Module):
    """Rung 1: players in fixed slots, flattened. Not permutation-invariant.

    The point of this rung is to be a *fair* control: it sees the identical raw
    player tokens the set models see. If it matches them, permutation invariance
    bought nothing and the thesis should say so.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        flat = cfg.max_players * cfg.token_dim
        self.net = _mlp(
            [flat + cfg.context_dim, cfg.hidden_dim, cfg.hidden_dim, 1], cfg.dropout
        )

    def forward(self, tokens: Tensor, mask: Tensor, context: Tensor) -> Tensor:
        batch, n, dim = tokens.shape
        cfg = self.config
        # Zero the padding, then pour into fixed slots of a constant width so the
        # flattened vector has the same meaning for every batch.
        zeroed = tokens * mask.unsqueeze(-1).to(tokens.dtype)
        if n < cfg.max_players:
            pad = torch.zeros(batch, cfg.max_players - n, dim, dtype=tokens.dtype, device=tokens.device)
            zeroed = torch.cat([zeroed, pad], dim=1)
        else:
            zeroed = zeroed[:, : cfg.max_players]
        flat = zeroed.reshape(batch, -1)
        return self.net(torch.cat([flat, context], dim=-1)).squeeze(-1)


class DeepSets(nn.Module):
    """Rung 2: ``rho(pool(phi(x_i)))`` -- permutation-invariant by construction.

    Zaheer et al. (2017) prove this family universally approximates
    permutation-invariant functions. Pairwise structure is not represented: the
    pooled summary cannot say "defender A is between the actor and teammate B",
    only how many defenders there are and how close the nearest one is. Rung 3
    exists to measure what that costs.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        self.phi = _mlp([cfg.token_dim, cfg.embed_dim, cfg.embed_dim], cfg.dropout)
        pooled = cfg.embed_dim * len(POOLING)
        self.rho = _mlp(
            [pooled + cfg.context_dim, cfg.hidden_dim, cfg.hidden_dim, 1], cfg.dropout
        )

    def forward(self, tokens: Tensor, mask: Tensor, context: Tensor) -> Tensor:
        embedded = self.phi(tokens)
        pooled = masked_pool(embedded, mask)
        return self.rho(torch.cat([pooled, context], dim=-1)).squeeze(-1)


class VCSE(nn.Module):
    """Rung 3: the Visibility-Conditioned Set Encoder (MODEL_RESEARCH.md §11).

    Self-attention blocks let players attend to each other, then one
    cross-attention block lets a query built from the candidate's own context
    read out the players that matter *for this action*. The cross-attention
    weights are the interpretable artefact: "which defender did the model look
    at for this pass".

    The visibility conditioning is not decoration. ``context`` carries
    ``has_frame`` and the visible-player counts, and the query is built from it,
    so the model can learn to discount its own set-derived evidence exactly when
    the camera saw little. A raster model cannot express that, because an unseen
    region and an empty region are the same pixels (§6.3).
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        self.embed = nn.Linear(cfg.token_dim, cfg.embed_dim)
        self.blocks = nn.ModuleList(
            [_SelfAttentionBlock(cfg) for _ in range(cfg.n_blocks)]
        )
        self.query = _mlp([cfg.context_dim, cfg.embed_dim, cfg.embed_dim], cfg.dropout)
        self.cross = nn.MultiheadAttention(
            cfg.embed_dim, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        # The pooled set is concatenated alongside the attention read-out: with
        # an empty set the read-out is zero, and the head still has the context.
        self.head = _mlp(
            [cfg.embed_dim * (1 + len(POOLING)) + cfg.context_dim, cfg.hidden_dim, cfg.hidden_dim, 1],
            cfg.dropout,
        )
        self.last_attention: Tensor | None = None

    def forward(self, tokens: Tensor, mask: Tensor, context: Tensor) -> Tensor:
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, mask)

        query = self.query(context).unsqueeze(1)  # (batch, 1, embed)
        # A row with no visible players has nothing to attend over.
        # `key_padding_mask` on an all-padded row makes softmax produce NaN, so
        # such rows are attended with a permissive mask and zeroed afterwards.
        empty = ~mask.any(dim=1)
        safe_mask = mask.clone()
        safe_mask[empty] = True
        attended, weights = self.cross(
            query, x, x, key_padding_mask=~safe_mask, need_weights=True
        )
        attended = attended.squeeze(1)
        attended = torch.where(empty.unsqueeze(-1), torch.zeros_like(attended), attended)
        self.last_attention = weights.detach().squeeze(1)

        pooled = masked_pool(x, mask)
        merged = torch.cat([self.norm(attended), pooled, context], dim=-1)
        return self.head(merged).squeeze(-1)


class _SelfAttentionBlock(nn.Module):
    """Pre-norm self-attention over the player set, with padding masked out."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.embed_dim)
        self.attention = nn.MultiheadAttention(
            cfg.embed_dim, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(cfg.embed_dim)
        self.feedforward = _mlp(
            [cfg.embed_dim, cfg.embed_dim * 2, cfg.embed_dim], cfg.dropout
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        empty = ~mask.any(dim=1)
        safe_mask = mask.clone()
        safe_mask[empty] = True
        normed = self.norm1(x)
        attended, _ = self.attention(
            normed, normed, normed, key_padding_mask=~safe_mask, need_weights=False
        )
        x = x + attended
        x = x + self.feedforward(self.norm2(x))
        # Keep padded positions at zero so a later pooling cannot pick them up.
        return x * mask.unsqueeze(-1).to(x.dtype)


#: Registry so scripts and reports name architectures by string.
ARCHITECTURES: dict[str, type[nn.Module]] = {
    "padded_mlp": PaddedMLP,
    "deep_sets": DeepSets,
    "vcse": VCSE,
}


def build(
    name: str, config: ModelConfig | None = None, *, seed: int | None = None
) -> nn.Module:
    """Instantiate an architecture by name.

    Args:
        seed: Seed the global RNG immediately before construction, making weight
            initialisation reproducible. Without it two runs of the "same" seed
            differ by initialisation luck, which would confound every comparison
            in the §12.2 ladder -- ``train`` can only seed what happens *after*
            the model already exists.
    """
    try:
        cls = ARCHITECTURES[name]
    except KeyError:
        raise KeyError(
            f"unknown architecture {name!r}; choose from {sorted(ARCHITECTURES)}"
        ) from None
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    return cls(config)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
