"""Run the set-model ladder: experiments E2 and E3 (MODEL_RESEARCH.md §12.2).

Thin command-line entry point. All logic lives in ``beyond_the_result.models``.

What it does, in order:

1. Assembles every split into tensors, keeping only decisions that actually have
   a freeze frame (a set encoder cannot encode an empty set).
2. **Re-fits the Phase 2 baselines on that same subset.** The published Phase 2
   numbers were measured over all observed passes including the 15.5% with no
   360 frame, so comparing them to a set model directly would compare two
   different populations. This is the fair comparator.
3. Trains the three rungs -- padded MLP, Deep Sets, VCSE -- with identical data,
   identical loops and identical seeds.
4. Compares each against the gradient-boosting baseline with a **paired,
   match-level bootstrap**, because two aggregate numbers are not evidence
   (AGENTS.md §2.6).

Usage:
    uv run python scripts/train_set_models.py --epochs 3 --models deep_sets
    uv run python scripts/train_set_models.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from beyond_the_result.config import paths, settings
from beyond_the_result.evaluation.degradation import (
    DEFAULT_BINS,
    compare_degradation,
    degradation_curve,
    stratum_mask,
)
from beyond_the_result.evaluation.metrics import compare_models
from beyond_the_result.models import neural, training
from beyond_the_result.models.baselines import train_pass_success_baselines
from beyond_the_result.models.dataset import load_all_splits

#: The baseline the set models have to beat, by its name in `baselines.py`.
INCUMBENT = "gradient_boosting"

#: Ladder order for the rung-against-rung comparison (MODEL_RESEARCH.md §12.2).
#: Each entry adds exactly one capability over the previous one.
LADDER_ORDER: tuple[str, ...] = ("padded_mlp", "deep_sets", "vcse")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(neural.ARCHITECTURES),
        choices=list(neural.ARCHITECTURES),
        help="architectures to train, in ladder order",
    )
    parser.add_argument("--epochs", type=int, default=training.TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=training.TrainConfig.batch_size)
    parser.add_argument(
        "--learning-rate", type=float, default=training.TrainConfig.learning_rate
    )
    parser.add_argument("--patience", type=int, default=training.TrainConfig.patience)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument(
        "--n-blocks",
        type=int,
        default=neural.ModelConfig.n_blocks,
        help=(
            "VCSE self-attention blocks before the cross-attention. An ablation "
            "axis: with 0 the cross-attention reads raw player embeddings, so "
            "slot i still means player i and the weights are interpretable"
        ),
    )
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument(
        "--all-decisions",
        action="store_true",
        help="keep frameless decisions too, instead of framed decisions only",
    )
    parser.add_argument(
        "--skip-baselines",
        action="store_true",
        help="skip re-fitting the baselines on this subset (not comparable)",
    )
    parser.add_argument("--out", default=None, help="report directory")
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="where to save weights; defaults to models/set_models",
    )
    parser.add_argument(
        "--no-checkpoints", action="store_true", help="do not save weights"
    )
    args = parser.parse_args(argv)

    out = Path(args.out) if args.out else (paths.reports / "set_models")
    out.mkdir(parents=True, exist_ok=True)

    print("=== assembling splits ===")
    started = time.time()
    bundles = load_all_splits(require_frame=not args.all_decisions, progress=print)
    print(f"assembled in {time.time() - started:.1f}s")
    summary = bundles.summary()
    for name, stats in summary.items():
        print(
            f"  {name:20s} {stats['rows']:7,d} rows "
            f"(of {stats['rows_before_frame_filter']:7,d})  "
            f"base rate {stats['base_rate']:.4f}  "
            f"{stats['mean_visible_players']:.2f} players"
        )

    report: dict[str, object] = {
        "random_seed": args.seed,
        "n_blocks": args.n_blocks,
        "require_frame": not args.all_decisions,
        "splits": summary,
        "device": str(training.resolve_device(args.device)),
    }

    # --- the fair comparator ------------------------------------------------ #
    baseline_predictions: dict[str, dict[str, np.ndarray]] = {}
    if not args.skip_baselines:
        print("\n=== baselines re-fitted on this subset ===")
        train_frame = bundles.train.baseline_frame()
        evaluation_frames = {
            name: bundle.baseline_frame() for name, bundle in bundles.evaluation.items()
        }
        baselines = train_pass_success_baselines(train_frame, evaluation_frames)
        report["baselines"] = [b.as_dict() for b in baselines]
        for b in baselines:
            baseline_predictions[b.name] = b.predictions
            for split_name, r in b.reports.items():
                print(
                    f"  {b.name:20s} {split_name:18s} "
                    f"Brier {r.brier:.5f}  AUC {r.roc_auc or float('nan'):.4f}  "
                    f"ECE {r.ece:.4f}"
                )

    # --- the ladder --------------------------------------------------------- #
    trained: dict[str, training.TrainedModel] = {}
    config = training.TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        device=args.device,
        seed=args.seed,
    )
    for name in args.models:
        print(f"\n=== {name} ===")
        model = neural.build(
            name, neural.ModelConfig(n_blocks=args.n_blocks), seed=args.seed
        )
        print(f"  parameters: {neural.count_parameters(model):,}")
        result = training.train(name, model, bundles, config, progress=print)
        training.evaluate(result, bundles)
        trained[name] = result
        print(
            f"  best epoch {result.best_epoch} "
            f"(validation Brier {result.best_validation_brier:.6f})"
        )
        for split_name, r in result.reports.items():
            print(
                f"  {split_name:18s} Brier {r.brier:.5f}  "
                f"AUC {r.roc_auc or float('nan'):.4f}  ECE {r.ece:.4f}"
            )

    report["models"] = {name: m.as_dict() for name, m in trained.items()}

    # --- paired comparisons -------------------------------------------------- #
    model_predictions: dict[str, dict[str, np.ndarray]] = {
        name: training.predictions_by_split(result, bundles)
        for name, result in trained.items()
    }

    comparisons = []
    incumbent_predictions = baseline_predictions.get(INCUMBENT)
    if incumbent_predictions:
        print("\n=== paired match-level comparison vs gradient boosting ===")
        for name in trained:
            for split_name, bundle in bundles.evaluation.items():
                probabilities = model_predictions[name][split_name]
                comparison = compare_models(
                    incumbent=INCUMBENT,
                    challenger=name,
                    y_true=bundle.labels,
                    incumbent_prob=incumbent_predictions[split_name],
                    challenger_prob=probabilities,
                    groups=bundle.match_id,
                    seed=args.seed,
                )
                comparisons.append({"split": split_name, **comparison.as_dict()})
                print(
                    f"  {name:12s} {split_name:18s} "
                    f"dBrier {comparison.delta:+.6f} "
                    f"[{comparison.ci_low:+.6f}, {comparison.ci_high:+.6f}]  "
                    f"{comparison.verdict()}"
                )
    else:
        print("\n(no baseline predictions: paired comparison skipped)")
    # E3 asks a different question from E2: not "does the set beat the
    # aggregate" but "does each rung earn its extra machinery over the one
    # below". Comparing only against the GBM would leave that unanswered.
    print("\n=== ladder: each rung against the one below it ===")
    ladder = [INCUMBENT, *[m for m in LADDER_ORDER if m in trained]]
    for lower, upper in itertools.pairwise(ladder):
        lower_predictions = (
            baseline_predictions.get(lower) or model_predictions.get(lower)
        )
        upper_predictions = model_predictions.get(upper)
        if not lower_predictions or not upper_predictions:
            continue
        for split_name, bundle in bundles.evaluation.items():
            comparison = compare_models(
                incumbent=lower,
                challenger=upper,
                y_true=bundle.labels,
                incumbent_prob=lower_predictions[split_name],
                challenger_prob=upper_predictions[split_name],
                groups=bundle.match_id,
                seed=args.seed,
            )
            comparisons.append(
                {"split": split_name, "rung": True, **comparison.as_dict()}
            )
            print(
                f"  {upper:12s} vs {lower:20s} {split_name:18s} "
                f"dBrier {comparison.delta:+.6f} "
                f"[{comparison.ci_low:+.6f}, {comparison.ci_high:+.6f}]  "
                f"{comparison.verdict()}"
            )

    report["comparisons"] = comparisons

    # --- E5: degradation under falling visibility --------------------------- #
    print("\n=== E5: degradation by visible opponents ===")
    all_predictions: dict[str, dict[str, np.ndarray]] = dict(model_predictions)
    if incumbent_predictions:
        # The GBM is the aggregate-based comparator E5 is really about: it is
        # the model whose freeze-frame information is a fixed-width summary.
        all_predictions[INCUMBENT] = incumbent_predictions
    degradation: dict[str, object] = {}
    for split_name, bundle in bundles.evaluation.items():
        curves = [
            degradation_curve(
                model=name,
                split=split_name,
                y_true=bundle.labels,
                y_prob=predictions[split_name],
                visible_opponents=bundle.visible_opponents,
            )
            for name, predictions in all_predictions.items()
        ]
        degradation[split_name] = compare_degradation(curves)
        print(f"  -- {split_name} --")
        for curve in sorted(curves, key=lambda c: c.skill_range):
            flag = "" if curve.is_monotonic else "  [non-monotonic: slope not interpretable]"
            lowest = curve.worst_visibility_stratum
            print(
                f"    {curve.model:20s} "
                f"skill range {curve.skill_range:.4f}  "
                f"skill at lowest visibility "
                f"{'n/a' if lowest is None else f'{lowest.skill:.4f}'}{flag}"
            )
    report["degradation"] = degradation

    # The ranking above is point estimates only. Inside the least-visible band,
    # a paired match-level bootstrap can say whether a difference is real.
    occlusion: list[dict[str, object]] = []
    if incumbent_predictions:
        low_upper = DEFAULT_BINS[0]
        print(
            f"\n=== occlusion band (<= {low_upper} visible opponents), "
            "paired vs gradient boosting ==="
        )
        for split_name, bundle in bundles.evaluation.items():
            selected = stratum_mask(bundle.visible_opponents, 0, low_upper)
            if int(selected.sum()) < 200:
                continue
            for name in trained:
                comparison = compare_models(
                    incumbent=INCUMBENT,
                    challenger=name,
                    y_true=bundle.labels[selected],
                    incumbent_prob=incumbent_predictions[split_name][selected],
                    challenger_prob=model_predictions[name][split_name][selected],
                    groups=bundle.match_id[selected],
                    seed=args.seed,
                )
                occlusion.append(
                    {"split": split_name, "band": f"0-{low_upper}", **comparison.as_dict()}
                )
                print(
                    f"  {name:12s} {split_name:18s} n={int(selected.sum()):6,d}  "
                    f"dBrier {comparison.delta:+.6f} "
                    f"[{comparison.ci_low:+.6f}, {comparison.ci_high:+.6f}]  "
                    f"{comparison.verdict()}"
                )
    report["occlusion_band"] = occlusion

    # --- checkpoints -------------------------------------------------------- #
    if not args.no_checkpoints:
        checkpoint_dir = (
            Path(args.checkpoint_dir)
            if args.checkpoint_dir
            else (paths.models_dir / "set_models")
        )
        for name, result in trained.items():
            written = training.save_checkpoint(result, checkpoint_dir / f"{name}.pt")
            print(f"  checkpoint: {written}")

    destination = out / "set_model_results.json"
    destination.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
