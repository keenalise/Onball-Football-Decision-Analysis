"""Paired match-level comparison between two saved checkpoints.

Thin command-line entry point. All logic lives in
``beyond_the_result.evaluation.metrics``.

Exists for the accuracy-versus-interpretability question Phase 3 ran into: the
VCSE with two self-attention blocks scores better, but its attention weights are
not interpretable, while the zero-block variant's are (see
``reports/set_models/attention_*.json``). "Better" there was two aggregate
numbers, which AGENTS.md §2.6 does not accept. This puts an interval on it.

Usage:
    uv run python scripts/compare_checkpoints.py \
        --incumbent models/set_models/vcse.pt \
        --challenger models/set_models_no_self_attention/vcse.pt \
        --incumbent-name vcse_2_blocks --challenger-name vcse_0_blocks
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from beyond_the_result.config import paths, settings
from beyond_the_result.evaluation.metrics import compare_models, evaluate_probabilistic
from beyond_the_result.models import training
from beyond_the_result.models.dataset import EVALUATION_SPLITS, build_pass_success_tensors

SPLITS = {name: split for name, split in EVALUATION_SPLITS}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--incumbent", required=True, help="baseline checkpoint")
    parser.add_argument("--challenger", required=True, help="checkpoint to test")
    parser.add_argument("--incumbent-name", default=None)
    parser.add_argument("--challenger-name", default=None)
    parser.add_argument(
        "--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS)
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--out", default=None, help="report directory")
    args = parser.parse_args(argv)

    incumbent_path, challenger_path = Path(args.incumbent), Path(args.challenger)
    for path in (incumbent_path, challenger_path):
        if not path.exists():
            print(f"error: {path} not found", file=sys.stderr)
            return 1

    incumbent_name = args.incumbent_name or incumbent_path.stem
    challenger_name = args.challenger_name or challenger_path.stem

    incumbent_model, incumbent_scaler, _ = training.load_checkpoint(
        incumbent_path, device=args.device
    )
    challenger_model, challenger_scaler, _ = training.load_checkpoint(
        challenger_path, device=args.device
    )
    device = training.resolve_device(args.device)
    print(f"{incumbent_name}  vs  {challenger_name}  on {device}")

    results = []
    for name in args.splits:
        bundle = build_pass_success_tensors(SPLITS[name])
        incumbent_prob = training.predict(
            incumbent_model, bundle, incumbent_scaler, device=device
        )
        challenger_prob = training.predict(
            challenger_model, bundle, challenger_scaler, device=device
        )
        comparison = compare_models(
            incumbent=incumbent_name,
            challenger=challenger_name,
            y_true=bundle.labels,
            incumbent_prob=incumbent_prob,
            challenger_prob=challenger_prob,
            groups=bundle.match_id,
            seed=args.seed,
        )
        reports = {
            incumbent_name: evaluate_probabilistic(
                incumbent_name, bundle.labels, incumbent_prob
            ),
            challenger_name: evaluate_probabilistic(
                challenger_name, bundle.labels, challenger_prob
            ),
        }
        results.append(
            {
                "split": name,
                "comparison": comparison.as_dict(),
                "reports": {k: v.as_dict() for k, v in reports.items()},
            }
        )
        print(f"\n  -- {name} ({len(bundle):,} rows, {comparison.n_groups} matches) --")
        for model_name, report in reports.items():
            print(
                f"    {model_name:18s} Brier {report.brier:.5f}  "
                f"AUC {report.roc_auc or float('nan'):.4f}  ECE {report.ece:.4f}"
            )
        print(
            f"    dBrier {comparison.delta:+.6f} "
            f"[{comparison.ci_low:+.6f}, {comparison.ci_high:+.6f}]  "
            f"{comparison.verdict()}"
        )

    out = Path(args.out) if args.out else (paths.reports / "set_models")
    out.mkdir(parents=True, exist_ok=True)
    destination = out / f"compare_{incumbent_name}_vs_{challenger_name}.json"
    destination.write_text(json.dumps({"splits": results}, indent=2))
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
