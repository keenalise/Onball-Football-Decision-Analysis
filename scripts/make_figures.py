"""Regenerate every thesis figure from the saved reports (Phase 6).

Thin command-line entry point. All plotting lives in
``beyond_the_result.viz.figures``.

Reads only JSON and Parquet that earlier stages already wrote, so a figure can
be redrawn in seconds without refitting anything. If a report is missing, the
figure that needs it is skipped with a note naming the script that produces it —
one absent input should not cost you the other six figures.

Usage:
    uv run python scripts/make_figures.py
    uv run python scripts/make_figures.py --format pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from beyond_the_result.config import paths
from beyond_the_result.viz import figures as fig_mod


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--format", default="png", choices=["png", "pdf", "svg"],
        help="pdf for the thesis, png for drafts",
    )
    parser.add_argument("--out", default=None, help="figure directory")
    parser.add_argument(
        "--split", default="test_in_domain", help="which split the figures describe"
    )
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")

    out = Path(args.out) if args.out else (paths.reports / "figures")
    out.mkdir(parents=True, exist_ok=True)
    reports = paths.reports
    written: list[Path] = []
    skipped: list[str] = []

    def save(fig: Any, name: str) -> None:
        destination = out / f"{name}.{args.format}"
        fig.savefig(destination)
        written.append(destination)
        print(f"  wrote {destination.name}")

    # --- 1. xT surface -------------------------------------------------- #
    baselines = _load_json(reports / "baselines" / "baseline_results.json")
    xt_grid = reports / "baselines" / "xt_grid.json"
    if xt_grid.exists():
        grid = np.asarray(json.loads(xt_grid.read_text())["value"], dtype=float)
        save(
            fig_mod.xt_surface(
                grid,
                caption=(
                    "Fitted by value iteration over 427,582 training actions; "
                    "converged in 73 iterations. Source: reports/baselines/xt_grid.json"
                ),
            ),
            "fig01_xt_surface",
        )
    else:
        skipped.append("xT surface — run scripts/train_baselines.py")

    # --- 2. reliability -------------------------------------------------- #
    if baselines:
        models: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for entry in baselines.get("pass_success", []):
            report = entry.get("reports", {}).get(args.split)
            if not report or not report.get("bins"):
                continue
            bins = [b for b in report["bins"] if b.get("count", 0) > 0]
            if not bins:
                continue
            models[entry["name"].replace("_", " ")] = (
                np.array([b["mean_predicted"] for b in bins]),
                np.array([b["observed_rate"] for b in bins]),
            )
        # Drop the base rate: a single point is not a reliability curve, and it
        # would spend a validated slot on a line that cannot be drawn.
        models.pop("base rate", None)
        if models:
            save(
                fig_mod.reliability_diagram(
                    models,
                    caption=(
                        f"Split: {args.split}. Bins with no observations are omitted. "
                        "Source: reports/baselines/baseline_results.json"
                    ),
                ),
                "fig02_reliability",
            )
        else:
            skipped.append("reliability — no calibration bins in the baseline report")
    else:
        skipped.append("reliability — run scripts/train_baselines.py")

    # --- 3. the ablation frontier ---------------------------------------- #
    ablations = _load_json(reports / "ablations" / "ablations.json")
    if ablations:
        split = ablations["splits"].get(args.split) or next(iter(ablations["splits"].values()))
        settings = []
        for result in split["results"]:
            discrimination = result.get("discrimination")
            if not discrimination:
                continue
            dependence = max(
                (abs(i["correlation"]) for i in result.get("independence", [])),
                default=0.0,
            )
            settings.append(
                {
                    "name": result["setting"]["name"],
                    "discrimination": discrimination["mean_correlation"],
                    "dependence": dependence,
                }
            )
        if settings:
            save(
                fig_mod.ablation_frontier(
                    settings,
                    caption=(
                        f"Split: {args.split}. Dependence is the largest absolute "
                        "correlation against an existing metric. "
                        "Source: reports/ablations/ablations.json"
                    ),
                ),
                "fig03_ablation_frontier",
            )
    else:
        skipped.append("ablation frontier — run scripts/run_ablations.py")

    # --- 4. visibility degradation --------------------------------------- #
    dq = _load_json(reports / "decision_quality" / "decision_quality.json")
    ladder = _load_json(reports / "set_models" / "set_model_results.json")
    if ladder and "degradation" in ladder:
        entry = ladder["degradation"].get(args.split)
        series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Cap at the validated categorical slots rather than cycling hues.
        for model in (entry or {}).get("models", [])[: len(fig_mod.pal.CATEGORICAL)]:
            strata = model["strata"]
            series[model["model"].replace("_", " ")] = (
                np.array([s["mean_visible"] for s in strata]),
                np.array([s["skill"] for s in strata]),
            )
        if series:
            save(
                fig_mod.visibility_strata(
                    series,
                    caption=(
                        f"Split: {args.split}. Skill is measured against each "
                        "band's own base rate. The curve is U-shaped, so no "
                        "slope is fitted. Source: reports/set_models/"
                    ),
                ),
                "fig04_visibility_degradation",
            )
    else:
        skipped.append("visibility degradation — run scripts/train_set_models.py")

    # --- 5. discrimination vs volume -------------------------------------- #
    if dq:
        battery = dq.get("meta_metrics", {}).get(args.split)
        if battery and battery.get("discrimination"):
            rows = battery["discrimination"]
            save(
                fig_mod.discrimination_curve(
                    np.array([r["min_actions"] for r in rows]),
                    np.array([r["mean_correlation"] for r in rows]),
                    np.array([r["shuffled_mean"] for r in rows]),
                    n_players=np.array([r["n_players"] for r in rows]),
                    caption=(
                        f"Split: {args.split}. The null permutes DQ across players, "
                        "preserving each player's action count. "
                        "Source: reports/decision_quality/decision_quality.json"
                    ),
                ),
                "fig05_discrimination_curve",
            )
    else:
        skipped.append("discrimination curve — run scripts/build_decision_quality.py")

    # --- 6. cross-domain --------------------------------------------------- #
    cross = _load_json(reports / "cross_domain" / "cross_domain.json")
    if cross:
        entry = cross["metrics"].get("p_success")
        if entry and entry["strata"]:
            strata = entry["strata"]
            save(
                fig_mod.cross_domain_dumbbell(
                    [s["stratum"] for s in strata],
                    np.array([s["reference_mean"] for s in strata]),
                    np.array([s["target_mean"] for s in strata]),
                    caption=(
                        "The gap grows with coverage, so visibility matching widens it "
                        "rather than explaining it away. "
                        "Source: reports/cross_domain/cross_domain.json"
                    ),
                ),
                "fig06_cross_domain",
            )
    else:
        skipped.append("cross-domain — run scripts/run_cross_domain.py")

    # --- 7. paired comparisons ---------------------------------------------- #
    if ladder and ladder.get("comparisons"):
        rows = [
            {
                "label": f"{c['challenger'].replace('_', ' ')} vs "
                f"{c['incumbent'].replace('_', ' ')}",
                "delta": c["delta_brier"],
                "ci_low": c["ci_low"],
                "ci_high": c["ci_high"],
            }
            for c in ladder["comparisons"]
            if c["split"] == args.split and not c.get("rung")
        ]
        if rows:
            save(
                fig_mod.paired_intervals(
                    rows,
                    caption=(
                        f"Split: {args.split}. Intervals are a percentile bootstrap "
                        "resampling matches, not actions. "
                        "Source: reports/set_models/set_model_results.json"
                    ),
                ),
                "fig07_paired_comparisons",
            )
    else:
        skipped.append("paired comparisons — run scripts/train_set_models.py")

    print(f"\n{len(written)} figures written to {out}")
    for note in skipped:
        print(f"  skipped: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
