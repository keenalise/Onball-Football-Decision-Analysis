"""Training loop for the set-based success models.

One loop trains all three architectures. They differ only in the module passed
in, so a difference in score cannot be an artefact of different training code --
which is the whole point of the §12.2 ladder.

Three decisions here are research decisions, not engineering ones:

1. **Early stopping watches validation Brier, never accuracy or AUC.** A
   miscalibrated success model corrupts every downstream ``Q̂`` (AGENTS.md §2.5),
   and the Phase 2 cross-domain result showed ranking surviving a domain shift
   that calibration did not. Selecting on AUC would select for the metric that
   hides the failure.
2. **The best checkpoint is restored, not the last.** Stopping on patience and
   then reporting the final epoch would report a model past its own optimum.
3. **No class weighting by default.** Pass completion is 84.9%, which is
   imbalanced, but reweighting deliberately distorts predicted probabilities and
   this model's output *is* a probability. Weighting stays available as
   experiment E9 rather than a silent default.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from beyond_the_result.evaluation.metrics import ProbabilisticReport, evaluate_probabilistic
from beyond_the_result.models.dataset import ContextScaler, SplitBundles, TensorBundle


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation hyperparameters.

    Tuned on the validation split only; the test splits are never consulted.
    """

    epochs: int = 40
    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    #: Epochs without a validation-Brier improvement before stopping.
    patience: int = 6
    #: An improvement smaller than this does not reset the patience counter.
    min_delta: float = 1e-5
    #: Positive-class weight for the loss. None means unweighted; see §3 above.
    positive_weight: float | None = None
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"
    #: Guards against a silently diverged run.
    max_batches_per_epoch: int | None = None


def resolve_device(requested: str = "auto") -> torch.device:
    """Pick a device, preferring CUDA when it is actually usable."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class EpochRecord:
    """One epoch's numbers, kept so the training curve can be reported."""

    epoch: int
    train_loss: float
    validation_brier: float
    validation_log_loss: float
    seconds: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": round(self.train_loss, 6),
            "validation_brier": round(self.validation_brier, 6),
            "validation_log_loss": round(self.validation_log_loss, 6),
            "seconds": round(self.seconds, 1),
        }


@dataclass
class TrainedModel:
    """A fitted model and the full record of how it got there."""

    name: str
    model: nn.Module
    scaler: ContextScaler
    config: TrainConfig
    history: list[EpochRecord] = field(default_factory=list)
    best_epoch: int = 0
    best_validation_brier: float = math.inf
    n_parameters: int = 0
    n_train_rows: int = 0
    train_base_rate: float = 0.0
    device: str = "cpu"
    stopped_early: bool = False
    reports: dict[str, ProbabilisticReport] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_parameters": self.n_parameters,
            "n_train_rows": self.n_train_rows,
            "train_base_rate": round(self.train_base_rate, 6),
            "device": self.device,
            "best_epoch": self.best_epoch,
            "best_validation_brier": round(self.best_validation_brier, 6),
            "epochs_run": len(self.history),
            "stopped_early": self.stopped_early,
            "config": {
                "epochs": self.config.epochs,
                "batch_size": self.config.batch_size,
                "learning_rate": self.config.learning_rate,
                "weight_decay": self.config.weight_decay,
                "patience": self.config.patience,
                "positive_weight": self.config.positive_weight,
                "seed": self.config.seed,
            },
            "history": [h.as_dict() for h in self.history],
            "reports": {k: v.as_dict() for k, v in self.reports.items()},
        }


def _tensors(
    bundle: TensorBundle, scaler: ContextScaler, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Move one split onto the device as four tensors.

    The whole split is resident at once: the largest is ~194k x 22 x 16 float32,
    about 273 MB, which fits the 4 GB budget recorded in MODEL_RESEARCH.md §14
    and avoids a host-to-device copy every batch.
    """
    return (
        torch.from_numpy(bundle.tokens).to(device),
        torch.from_numpy(bundle.mask).to(device),
        torch.from_numpy(bundle.scaled_context(scaler)).to(device),
        torch.from_numpy(bundle.labels).to(device),
    )


@torch.no_grad()
def predict(
    model: nn.Module,
    bundle: TensorBundle,
    scaler: ContextScaler,
    *,
    device: torch.device | None = None,
    batch_size: int = 4096,
) -> np.ndarray:
    """Predicted success probabilities for one split, in row order."""
    dev = device or next(model.parameters()).device
    model.eval()
    tokens, mask, context, _ = _tensors(bundle, scaler, dev)
    out = torch.empty(len(bundle), dtype=torch.float32, device=dev)
    for start in range(0, len(bundle), batch_size):
        stop = start + batch_size
        logits = model(tokens[start:stop], mask[start:stop], context[start:stop])
        out[start:stop] = torch.sigmoid(logits)
    return out.detach().cpu().numpy()


def train(
    name: str,
    model: nn.Module,
    bundles: SplitBundles,
    config: TrainConfig | None = None,
    *,
    progress: Any = None,
) -> TrainedModel:
    """Fit one architecture, selecting the epoch with the best validation Brier.

    Args:
        name: Architecture name, used in reports.
        model: An instantiated architecture from ``models.neural``.
        bundles: Assembled splits; ``bundles.scaler`` must already be fitted on
            training data.
        config: Optimisation hyperparameters.
        progress: Optional callable taking a status string.
    """
    cfg = config or TrainConfig()
    say = progress or (lambda _m: None)
    if bundles.scaler is None:
        raise ValueError("bundles.scaler is unset; call load_all_splits first")
    if "validation" not in bundles.evaluation:
        raise ValueError("early stopping needs a 'validation' bundle")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = resolve_device(cfg.device)
    model = model.to(device)

    scaler = bundles.scaler
    train_tokens, train_mask, train_context, train_labels = _tensors(
        bundles.train, scaler, device
    )
    validation = bundles.evaluation["validation"]

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    pos_weight = (
        torch.tensor([cfg.positive_weight], device=device)
        if cfg.positive_weight is not None
        else None
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    n = len(bundles.train)
    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
    best_state: dict[str, Tensor] | None = None
    result = TrainedModel(
        name=name,
        model=model,
        scaler=scaler,
        config=cfg,
        n_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        n_train_rows=n,
        train_base_rate=bundles.train.base_rate,
        device=str(device),
    )
    since_improvement = 0

    for epoch in range(1, cfg.epochs + 1):
        started = time.time()
        model.train()
        order = torch.randperm(n, generator=generator).to(device)
        total_loss = 0.0
        batches = 0

        for start in range(0, n, cfg.batch_size):
            if cfg.max_batches_per_epoch and batches >= cfg.max_batches_per_epoch:
                break
            idx = order[start : start + cfg.batch_size]
            logits = model(train_tokens[idx], train_mask[idx], train_context[idx])
            loss = criterion(logits, train_labels[idx])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimiser.step()
            total_loss += float(loss.detach())
            batches += 1

        if not math.isfinite(total_loss):
            raise RuntimeError(
                f"{name}: training loss became non-finite at epoch {epoch}. "
                "A NaN here is almost always an empty player set reaching an "
                "unmasked pooling path; see models.neural.masked_pool."
            )

        probabilities = predict(model, validation, scaler, device=device)
        report = evaluate_probabilistic(
            f"{name}/validation", validation.labels, probabilities
        )
        record = EpochRecord(
            epoch=epoch,
            train_loss=total_loss / max(batches, 1),
            validation_brier=report.brier,
            validation_log_loss=report.log_loss,
            seconds=time.time() - started,
        )
        result.history.append(record)
        say(
            f"  epoch {epoch:3d}  loss {record.train_loss:.5f}  "
            f"val Brier {record.validation_brier:.6f}  ({record.seconds:.1f}s)"
        )

        if report.brier < result.best_validation_brier - cfg.min_delta:
            result.best_validation_brier = report.brier
            result.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            since_improvement = 0
        else:
            since_improvement += 1
            if since_improvement >= cfg.patience:
                result.stopped_early = True
                say(f"  early stop: no improvement in {cfg.patience} epochs")
                break

    if best_state is not None:
        # Report the model at its own optimum, not wherever patience ran out.
        model.load_state_dict(best_state)
    result.model = model
    return result


def evaluate(
    trained: TrainedModel, bundles: SplitBundles, *, baseline_rate: float | None = None
) -> TrainedModel:
    """Score a fitted model on every evaluation split.

    ``baseline_rate`` defaults to the **training** base rate so the reference
    model does not get to peek at the evaluation distribution.
    """
    rate = bundles.train.base_rate if baseline_rate is None else baseline_rate
    device = resolve_device(trained.config.device)
    for name, bundle in bundles.evaluation.items():
        probabilities = predict(trained.model, bundle, trained.scaler, device=device)
        trained.reports[name] = evaluate_probabilistic(
            f"{trained.name}/{name}",
            bundle.labels,
            probabilities,
            baseline_rate=rate,
        )
    return trained


def predictions_by_split(
    trained: TrainedModel, bundles: SplitBundles
) -> dict[str, np.ndarray]:
    """Raw probabilities per split, for paired comparisons and error analysis."""
    device = resolve_device(trained.config.device)
    return {
        name: predict(trained.model, bundle, trained.scaler, device=device)
        for name, bundle in bundles.evaluation.items()
    }


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
#
# Phase 4's validation battery and the ablations in Phase 5 both need to score
# an already-trained model. Retraining to do that would be wasteful and, worse,
# would make the reported numbers depend on whichever run happened last. So the
# weights and the fitted context scaler are saved together: the scaler is part
# of the model's input contract, and a checkpoint restored without it would
# silently receive unscaled features.


def save_checkpoint(trained: TrainedModel, path: Path) -> Path:
    """Write weights, the architecture config, the scaler and the record.

    The :class:`~beyond_the_result.models.neural.ModelConfig` travels with the
    weights because the name alone does not determine the shape: an ablation
    such as ``n_blocks=0`` is still a "vcse", and rebuilding it from defaults
    produces a module whose ``state_dict`` does not match.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    config = getattr(trained.model, "config", None)
    torch.save(
        {
            "name": trained.name,
            "model_config": asdict(config) if config is not None else None,
            "state_dict": trained.model.state_dict(),
            "scaler_mean": trained.scaler.mean,
            "scaler_std": trained.scaler.std,
            "record": trained.as_dict(),
        },
        path,
    )
    return path


def load_checkpoint(
    path: Path, *, device: str = "auto"
) -> tuple[nn.Module, ContextScaler, dict[str, Any]]:
    """Restore a model, its scaler and its training record.

    The architecture is rebuilt from the name stored in the checkpoint, so a
    checkpoint cannot be loaded into the wrong architecture by mistake.
    """
    from beyond_the_result.models import neural

    payload = torch.load(path, map_location="cpu", weights_only=False)
    stored = payload.get("model_config")
    config = neural.ModelConfig(**stored) if stored else None
    model = neural.build(payload["name"], config)
    model.load_state_dict(payload["state_dict"])
    model = model.to(resolve_device(device))
    model.eval()
    scaler = ContextScaler(
        mean=np.asarray(payload["scaler_mean"], dtype=np.float32),
        std=np.asarray(payload["scaler_std"], dtype=np.float32),
    )
    return model, scaler, payload["record"]


@torch.no_grad()
def collect_attention(
    model: nn.Module,
    bundle: TensorBundle,
    scaler: ContextScaler,
    *,
    device: torch.device | None = None,
    batch_size: int = 4096,
    max_rows: int | None = None,
) -> np.ndarray:
    """Cross-attention weights over players, one row per decision.

    Only architectures that expose ``last_attention`` support this; the VCSE
    does, and the interpretability claim in MODEL_RESEARCH.md §11.2.4 rests on
    it, so ``evaluation.attention`` can check the claim rather than assume it.
    """
    # `getattr`, not `hasattr`: narrowing on hasattr makes a type checker read
    # `model` itself as the attribute's type and reject calling it.
    if getattr(model, "last_attention", "missing") == "missing":
        raise AttributeError(
            f"{type(model).__name__} exposes no attention weights; only the "
            "cross-attention architectures do"
        )
    dev = device or next(model.parameters()).device
    model.eval()
    tokens, mask, context, _ = _tensors(bundle, scaler, dev)
    n = len(bundle) if max_rows is None else min(len(bundle), max_rows)
    collected: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        model(tokens[start:stop], mask[start:stop], context[start:stop])
        weights = getattr(model, "last_attention", None)
        if weights is None:
            raise RuntimeError("the model produced no attention weights")
        collected.append(weights.detach().cpu().numpy())
    return np.concatenate(collected, axis=0)
