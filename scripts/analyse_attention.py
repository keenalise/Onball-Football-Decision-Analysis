"""Check whether the VCSE's attention tracks the geometry it claims to.

Thin command-line entry point. All logic lives in
``beyond_the_result.evaluation.attention``.

MODEL_RESEARCH.md §11.2.4 offers cross-attention weights as an interpretability
benefit: "which defender did the model consider for this pass". That is a claim
about a *fitted* model, so this script measures it on a trained checkpoint
rather than taking it on trust. A null result is reportable -- §8.4 already
records that attention weights are suggestive, not causal.

Usage:
    uv run python scripts/analyse_attention.py
    uv run python scripts/analyse_attention.py --split validation --limit 20000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from beyond_the_result.config import paths
from beyond_the_result.data.splits import Split
from beyond_the_result.evaluation.attention import analyse_attention
from beyond_the_result.models import training
from beyond_the_result.models.dataset import build_pass_success_tensors

SPLITS = {s.value: s for s in Split if s is not Split.EXCLUDED}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="path to a VCSE checkpoint; defaults to models/set_models/vcse.pt",
    )
    parser.add_argument(
        "--split", default=Split.TEST_IN_DOMAIN.value, choices=sorted(SPLITS)
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="max decisions to analyse"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=None, help="report directory")
    args = parser.parse_args(argv)

    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint
        else (paths.models_dir / "set_models" / "vcse.pt")
    )
    if not checkpoint.exists():
        print(
            f"error: {checkpoint} not found. Run scripts/train_set_models.py first.",
            file=sys.stderr,
        )
        return 1

    print(f"loading {checkpoint}")
    model, scaler, record = training.load_checkpoint(checkpoint, device=args.device)
    print(f"  {record['name']}, {record['n_parameters']:,} parameters")

    split = SPLITS[args.split]
    print(f"assembling {split.value}")
    bundle = build_pass_success_tensors(split)
    print(f"  {len(bundle):,} rows")

    weights = training.collect_attention(
        model,
        bundle,
        scaler,
        device=training.resolve_device(args.device),
        max_rows=args.limit,
    )
    rows = len(weights)
    report = analyse_attention(
        weights=weights,
        tokens=bundle.tokens[:rows],
        mask=bundle.mask[:rows],
    )

    print(f"\n=== attention on {split.value} ===")
    print(f"  decisions analysed            {report.n_decisions:,}")
    print(f"  share of weight on opponents  {report.mean_opponent_share:.4f}")
    print(f"  share of weight on the actor  {report.mean_actor_share:.4f}")
    print(f"  top-attended is an opponent   {report.top_is_opponent:.4f}")
    print(f"  corr(weight, lane distance)   {report.lane_distance_correlation:+.4f}")
    print(f"  corr(weight, target distance) {report.target_distance_correlation:+.4f}")
    print(f"  rank of nearest-lane opponent {report.mean_rank_of_nearest_lane_opponent:.2f}")
    print(f"  peakedness vs uniform         {report.mean_peakedness:.3f}")

    out = Path(args.out) if args.out else (paths.reports / "set_models")
    out.mkdir(parents=True, exist_ok=True)
    destination = out / f"attention_{split.value}.json"
    destination.write_text(
        json.dumps(
            {"checkpoint": str(checkpoint), "split": split.value, **report.as_dict()},
            indent=2,
        )
    )
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
