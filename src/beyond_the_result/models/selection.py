"""The reference policy ``pi_ref(a | s)`` -- what a typical player would do here.

`DQ` scores a chosen action against the *expectation* of the menu under this
policy, so `pi_ref` decides what "typical" means. CONTEXT.md §25 records the
governing decision: **`pi_ref` must be learned, never uniform.** A uniform
average over a menu that contains implausible options (a 40-metre pass into
three defenders) drags the reference down and inflates every `DQ`.

**Why a listwise model and not a per-candidate classifier.** The quantity needed
is a *distribution over one decision's menu*, and menus vary in size (mean 16.69
candidates `[MEASURED]`). Scoring each candidate independently with a binary
"was this chosen?" classifier and normalising afterwards is the convenient
approximation, but it trains against the wrong objective: it asks "is this
action plausible in isolation?" when the question is "which of *these* actions
was taken?". A conditional logit -- score every candidate, softmax within the
decision, cross-entropy on the index actually played -- optimises the quantity
being used. Both are implemented, because the comparison is itself informative.

**Metrics.** CONTEXT.md §13.1 asks for top-k accuracy and cross-entropy. Top-k
accuracy is legitimate here, unlike on the imbalanced binary outcomes AGENTS.md
§2.5 bans it for: this is a multiclass choice among ~17 options where chance is
about 6%. Cross-entropy is still the primary number, because `DQ` consumes the
probabilities themselves rather than the arg-max.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.config import settings
from beyond_the_result.features.extraction import FEATURE_COLUMNS

#: Ranks reported as top-k recall. Menus average 16.69 candidates, so k=1 is a
#: hard target and k=5 is the useful "did it make the shortlist" number.
TOP_K: tuple[int, ...] = (1, 3, 5)

#: Probability floor applied to every candidate before normalisation. Without
#: it a candidate the model is certain about takes the entire reference mass,
#: and one implausible-looking true option can make `DQ` explode.
PROBABILITY_FLOOR: float = 1e-6


class NoObservedActionError(RuntimeError):
    """A decision's menu contains no candidate marked as played."""


@dataclass
class SelectionReport:
    """How well a reference policy predicts the action actually chosen."""

    name: str
    n_decisions: int = 0
    mean_menu_size: float = 0.0
    #: Mean negative log-probability of the played action. Primary metric.
    cross_entropy: float = 0.0
    #: Cross-entropy of a uniform policy over the same menus -- the thing any
    #: learned policy must beat to have earned its place.
    uniform_cross_entropy: float = 0.0
    top_k: dict[int, float] = field(default_factory=dict)
    mean_reciprocal_rank: float = 0.0

    @property
    def skill(self) -> float:
        """Fraction of the uniform policy's cross-entropy removed."""
        if self.uniform_cross_entropy <= 0:
            return 0.0
        return 1.0 - self.cross_entropy / self.uniform_cross_entropy

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_decisions": self.n_decisions,
            "mean_menu_size": round(self.mean_menu_size, 3),
            "cross_entropy": round(self.cross_entropy, 6),
            "uniform_cross_entropy": round(self.uniform_cross_entropy, 6),
            "skill_vs_uniform": round(self.skill, 6),
            "top_k": {str(k): round(v, 6) for k, v in sorted(self.top_k.items())},
            "mean_reciprocal_rank": round(self.mean_reciprocal_rank, 6),
        }


def decision_groups(frame: pd.DataFrame) -> dict[Any, Any]:
    """Row indices of each decision's menu, keyed by ``(match_id, event_id)``."""
    return dict(frame.groupby(["match_id", "event_id"], sort=False).indices)


def softmax_by_group(scores: np.ndarray, groups: dict[Any, Any]) -> np.ndarray:
    """Softmax applied within each decision's menu.

    A floor is applied and the result renormalised, so no candidate is assigned
    exactly zero reference mass.
    """
    out = np.empty(len(scores), dtype=np.float64)
    for index in groups.values():
        block = scores[index]
        shifted = block - block.max()  # numerically safe; softmax is shift-invariant
        exponentiated = np.exp(shifted) + PROBABILITY_FLOOR
        out[index] = exponentiated / exponentiated.sum()
    return out


def evaluate_selection(
    name: str, frame: pd.DataFrame, probabilities: np.ndarray
) -> SelectionReport:
    """Score a reference policy against the actions actually played."""
    groups = decision_groups(frame)
    observed = frame["observed"].to_numpy(dtype=bool)
    report = SelectionReport(name=name)

    log_probabilities: list[float] = []
    uniform: list[float] = []
    ranks: list[int] = []
    sizes: list[int] = []

    for index in groups.values():
        chosen = np.flatnonzero(observed[index])
        if chosen.size == 0:
            # 68 decisions corpus-wide have no candidate matching the played
            # action (PROGRESS.md). They carry no selection label; skipping is
            # correct, inventing one would not be.
            continue
        position = int(chosen[0])
        block = probabilities[index]
        sizes.append(len(index))
        log_probabilities.append(-float(np.log(max(block[position], PROBABILITY_FLOOR))))
        uniform.append(float(np.log(len(index))))
        # Rank 1 = highest probability, ties resolved **pessimistically**: a
        # candidate tied with k others ranks below all of them. Counting only
        # strictly-greater candidates would be optimistic and would hand a
        # uniform policy a top-1 of 100%, since nothing is strictly greater
        # when everything is equal.
        ranks.append(int((block >= block[position]).sum()))

    if not log_probabilities:
        raise NoObservedActionError("no decision in this frame has a played action")

    report.n_decisions = len(log_probabilities)
    report.mean_menu_size = float(np.mean(sizes))
    report.cross_entropy = float(np.mean(log_probabilities))
    report.uniform_cross_entropy = float(np.mean(uniform))
    rank_array = np.array(ranks)
    report.top_k = {k: float((rank_array <= k).mean()) for k in TOP_K}
    report.mean_reciprocal_rank = float(np.mean(1.0 / rank_array))
    return report


@dataclass
class SelectionModel:
    """A fitted reference policy."""

    name: str
    estimator: Any = None
    listwise: bool = False
    n_train_decisions: int = 0
    reports: dict[str, SelectionReport] = field(default_factory=dict)

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Unnormalised per-candidate scores."""
        x = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        if self.estimator is None:
            return np.zeros(len(frame), dtype=np.float64)
        if self.listwise:
            return np.asarray(self.estimator(x), dtype=np.float64)
        # Binary-relevance variant: use the log-odds as the score, so the
        # subsequent softmax is a proper recalibration rather than a squashing
        # of already-normalised probabilities.
        probability = np.clip(
            self.estimator.predict_proba(x)[:, 1], PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR
        )
        return np.log(probability / (1 - probability))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """``pi_ref`` for every candidate row, normalised within each decision."""
        if frame.empty:
            return np.zeros(0, dtype=np.float64)
        return softmax_by_group(self.score(frame), decision_groups(frame))

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "listwise": self.listwise,
            "n_train_decisions": self.n_train_decisions,
            "reports": {k: v.as_dict() for k, v in self.reports.items()},
        }


def train_binary_relevance_selection(
    train: pd.DataFrame, evaluation_sets: dict[str, pd.DataFrame]
) -> SelectionModel:
    """The convenient approximation: "was this candidate chosen?" per row.

    Included as the comparator for the listwise model, because the difference
    between the two is a claim worth measuring rather than asserting.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    x = train[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    y = train["observed"].to_numpy(dtype=int)
    estimator = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.1,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=settings.random_seed,
    )
    estimator.fit(x, y)
    model = SelectionModel(
        name="binary_relevance",
        estimator=estimator,
        listwise=False,
        n_train_decisions=train.groupby(["match_id", "event_id"], sort=False).ngroups,
    )
    for name, frame in evaluation_sets.items():
        model.reports[name] = evaluate_selection(
            f"binary_relevance/{name}", frame, model.predict(frame)
        )
    return model


def uniform_selection(evaluation_sets: dict[str, pd.DataFrame]) -> SelectionModel:
    """The policy CONTEXT.md §25 forbids as a headline, kept to demonstrate why."""
    model = SelectionModel(name="uniform", estimator=None, listwise=False)
    for name, frame in evaluation_sets.items():
        model.reports[name] = evaluate_selection(
            f"uniform/{name}", frame, model.predict(frame)
        )
    return model


# --------------------------------------------------------------------------- #
# Listwise conditional logit
# --------------------------------------------------------------------------- #
#
# Scores every candidate, softmaxes within the decision, and maximises the log
# probability of the action actually played. That is exactly the objective
# `DQ` consumes, which the binary-relevance variant above only approximates.
#
# Menus are ragged (mean 16.69 candidates), so the implementation pads to the
# widest menu in a batch and masks, the same pattern as the set encoders. The
# mask matters for the identical reason: a softmax over padded slots would leak
# probability mass onto candidates that do not exist.


@dataclass(frozen=True)
class ListwiseConfig:
    """Optimisation settings for the conditional logit."""

    hidden_dim: int = 96
    dropout: float = 0.1
    epochs: int = 30
    #: Decisions per batch, not candidates.
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 5
    seed: int = settings.random_seed
    device: str = "auto"


def _listwise_network(n_features: int, hidden_dim: int, dropout: float) -> Any:
    """The per-candidate scoring network, before any weights are loaded."""
    from torch import nn

    return nn.Sequential(
        nn.Linear(n_features, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


@dataclass
class ListwiseScorer:
    """The fitted network with the standardisation it was trained under.

    The two are kept together because the weights are meaningless on
    unstandardised features. A class rather than a closure so it can be saved.
    """

    network: Any
    mean: np.ndarray
    std: np.ndarray
    device: Any
    hidden_dim: int
    dropout: float

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Unnormalised scores for raw feature rows."""
        import torch

        standardised = ((x - self.mean) / self.std).astype(np.float32)
        return _score_chunked(self.network, standardised, self.device, torch)

    def state(self) -> dict[str, Any]:
        """Everything needed to rebuild the scorer, as plain arrays."""
        return {
            "weights": {
                k: v.detach().cpu().numpy() for k, v in self.network.state_dict().items()
            },
            "mean": self.mean,
            "std": self.std,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], *, device: str = "cpu") -> ListwiseScorer:
        """Rebuild a scorer from :meth:`state`, ready for inference."""
        import torch

        network = _listwise_network(len(state["mean"]), state["hidden_dim"], state["dropout"])
        network.load_state_dict({k: torch.from_numpy(v) for k, v in state["weights"].items()})
        target = torch.device(device)
        return cls(
            network=network.to(target).eval(),
            mean=state["mean"],
            std=state["std"],
            device=target,
            hidden_dim=state["hidden_dim"],
            dropout=state["dropout"],
        )


def pad_menus(
    frame: pd.DataFrame, groups: dict[Any, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack ragged menus into ``(features, mask, chosen)`` arrays.

    Returns:
        features: ``(n_decisions, max_menu, n_features)``
        mask: ``(n_decisions, max_menu)`` True where a candidate exists
        chosen: ``(n_decisions,)`` index of the played candidate, -1 when the
            decision has none (those rows are dropped by the caller).
    """
    x = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    observed = frame["observed"].to_numpy(dtype=bool)
    index_lists = list(groups.values())
    widest = max((len(i) for i in index_lists), default=1)

    features = np.zeros((len(index_lists), widest, x.shape[1]), dtype=np.float32)
    mask = np.zeros((len(index_lists), widest), dtype=bool)
    chosen = np.full(len(index_lists), -1, dtype=np.int64)
    for row, index in enumerate(index_lists):
        n = len(index)
        features[row, :n] = x[index]
        mask[row, :n] = True
        picked = np.flatnonzero(observed[index])
        if picked.size:
            chosen[row] = int(picked[0])
    return features, mask, chosen


def train_listwise_selection(
    train: pd.DataFrame,
    evaluation_sets: dict[str, pd.DataFrame],
    config: ListwiseConfig | None = None,
    *,
    progress: Any = None,
) -> SelectionModel:
    """Fit the conditional logit and score it on every split.

    Early stopping watches **validation cross-entropy**, the same quantity
    reported, so the selected epoch is the one that is best at the job.
    """
    import torch
    from torch import nn

    cfg = config or ListwiseConfig()
    say = progress or (lambda _m: None)
    device = torch.device(
        "cuda" if cfg.device == "auto" and torch.cuda.is_available() else
        ("cpu" if cfg.device == "auto" else cfg.device)
    )
    torch.manual_seed(cfg.seed)

    features, mask, chosen = pad_menus(train, decision_groups(train))
    labelled = chosen >= 0
    features, mask, chosen = features[labelled], mask[labelled], chosen[labelled]

    # Standardise on training candidates only -- the real ones, not the padding,
    # which would otherwise drag every mean towards zero.
    flat = features[mask]
    mean = flat.mean(axis=0)
    std = np.where(flat.std(axis=0) < 1e-8, 1.0, flat.std(axis=0))

    scorer = _listwise_network(features.shape[2], cfg.hidden_dim, cfg.dropout).to(device)
    optimiser = torch.optim.AdamW(
        scorer.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    def forward(block: np.ndarray, block_mask: np.ndarray) -> Any:
        standardised = (block - mean) / std
        tensor = torch.from_numpy(standardised).to(device)
        mask_tensor = torch.from_numpy(block_mask).to(device)
        logits = scorer(tensor).squeeze(-1)
        return logits.masked_fill(~mask_tensor, float("-inf"))

    validation = evaluation_sets.get("validation")
    best_state: dict[str, Any] | None = None
    best_score = float("inf")
    since_improvement = 0
    n = len(features)
    generator = np.random.default_rng(cfg.seed)

    model = SelectionModel(
        name="listwise_conditional_logit", listwise=False, n_train_decisions=n
    )

    for epoch in range(1, cfg.epochs + 1):
        scorer.train()
        order = generator.permutation(n)
        total = 0.0
        batches = 0
        for start in range(0, n, cfg.batch_size):
            index = order[start : start + cfg.batch_size]
            logits = forward(features[index], mask[index])
            target = torch.from_numpy(chosen[index]).to(device)
            loss = nn.functional.cross_entropy(logits, target)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += float(loss.detach())
            batches += 1

        if validation is None:
            continue
        scorer.eval()
        with torch.no_grad():
            probabilities = _listwise_predict(
                scorer, validation, mean, std, device, torch
            )
        report = evaluate_selection("validation", validation, probabilities)
        say(
            f"  epoch {epoch:3d}  train CE {total / max(batches, 1):.5f}  "
            f"val CE {report.cross_entropy:.5f}  top-1 {report.top_k[1]:.4f}"
        )
        if report.cross_entropy < best_score - 1e-5:
            best_score = report.cross_entropy
            best_state = {k: v.detach().clone() for k, v in scorer.state_dict().items()}
            since_improvement = 0
        else:
            since_improvement += 1
            if since_improvement >= cfg.patience:
                say(f"  early stop at epoch {epoch}")
                break

    if best_state is not None:
        scorer.load_state_dict(best_state)
    scorer.eval()
    # Scoring every split follows immediately and is the memory high-water
    # mark; hand back what training reserved first.
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # A plain callable, so SelectionModel stays torch-agnostic.
    model.estimator = ListwiseScorer(
        network=scorer,
        mean=mean,
        std=std,
        device=device,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    )
    model.listwise = True
    for name, frame in evaluation_sets.items():
        model.reports[name] = evaluate_selection(
            f"listwise/{name}", frame, model.predict(frame)
        )
    return model


#: Candidate rows scored per forward pass at inference time.
#:
#: Training batches by decision, but scoring a whole split used to push every
#: candidate through the net in one tensor. The cross-domain split is ~2.5M
#: candidates, and at a hidden width of 96 the GELU activation alone wants
#: well over a gigabyte -- more than the 4 GB card has spare after the model
#: and the training tensors. Chunking makes peak memory independent of split
#: size. It changes no result: the network is in eval mode under `no_grad`,
#: every row is independent, and the softmax is applied afterwards over the
#: reassembled scores.
INFERENCE_CHUNK_ROWS = 200_000


def _score_chunked(
    scorer: Any,
    standardised: np.ndarray,
    device: Any,
    torch: Any,
    chunk: int = INFERENCE_CHUNK_ROWS,
) -> np.ndarray:
    """Raw scores for pre-standardised rows, a chunk at a time."""
    out = np.empty(len(standardised), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(standardised), chunk):
            stop = start + chunk
            block = torch.from_numpy(standardised[start:stop]).to(device)
            out[start:stop] = scorer(block).squeeze(-1).cpu().numpy()
            del block
    return out


def _listwise_predict(
    scorer: Any,
    frame: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    device: Any,
    torch: Any,
) -> np.ndarray:
    """Per-candidate probabilities for one split, in row order."""
    x = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    standardised = ((x - mean) / std).astype(np.float32)
    scores = _score_chunked(scorer, standardised, device, torch)
    return softmax_by_group(scores, decision_groups(frame))
