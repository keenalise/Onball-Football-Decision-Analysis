"""Build `DQ` and run the Franks et al. (2016) meta-metric battery (Phase 4).

Thin command-line entry point. All logic lives in ``beyond_the_result``.

This completes the P3 gate ("DQ defined") and runs the P4 battery on it:

1. Fit success models for every action type -- pass, carry, shoot -- plus the
   declared assumption that covers ``retain``, which has no played instances.
2. Fit the reference policy ``pi_ref``: a listwise conditional logit, with a
   binary-relevance GBM and a uniform policy as comparators.
3. Assemble ``Q(s,a)`` and ``DQ(s,a)`` over the full candidate menu.
4. Join player identity -- for aggregation only -- and run discrimination,
   stability and independence.
5. Save the fitted models to ``models/decision_quality/`` for ``score_match.py``.
6. Report the known failure mode: defenders and goalkeepers scoring highest
   because safe play is low-variance (CONTEXT.md §13.5).

Usage:
    uv run python scripts/build_decision_quality.py --limit-matches 20
    uv run python scripts/build_decision_quality.py
    uv run python scripts/build_decision_quality.py --fit-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from beyond_the_result.config import paths, settings
from beyond_the_result.data import identity as ident
from beyond_the_result.data import splits as split_mod
from beyond_the_result.data import statsbomb as sb
from beyond_the_result.data.splits import Split
from beyond_the_result.evaluation import error_analysis as err
from beyond_the_result.evaluation import meta_metrics as meta
from beyond_the_result.models import selection as sel
from beyond_the_result.models.bundle import DecisionQualityModels, save_models
from beyond_the_result.models.decision_quality import (
    QConfig,
    TurnoverModel,
    drop_excluded_candidates,
    summarise,
    xt_at,
)
from beyond_the_result.models.success import RetainPolicy, train_success_suite
from beyond_the_result.models.xt import ExpectedThreat

#: Cross-domain is included so RQ4 can be answered, but note that its DQ is
#: computed with components fitted on men's football -- that domain shift is the
#: thing being measured, and `evaluation.cross_domain` controls for the
#: visibility confound that otherwise makes it uninterpretable.
EVALUATION_SPLITS: tuple[tuple[str, Split], ...] = (
    ("validation", Split.VALIDATION),
    ("test_in_domain", Split.TEST_IN_DOMAIN),
    ("test_cross_domain", Split.TEST_CROSS_DOMAIN),
)


DEFAULT_EPOCHS = sel.ListwiseConfig.epochs


def load_all_candidates(split: Split, limit_matches: int | None = None) -> pd.DataFrame:
    """Every candidate row for a split, played and unplayed alike.

    `DQ` needs the whole menu, not just the observed candidate: the reference is
    an expectation over the alternatives.
    """
    import pyarrow.dataset as ds

    from beyond_the_result.features.extraction import ALL_COLUMNS

    root = paths.processed / "candidates"
    dataset = ds.dataset(root, format="parquet", partitioning="hive")
    table = dataset.filter(ds.field("split") == split.value).to_table(
        columns=list(ALL_COLUMNS)
    )
    frame = table.to_pandas()
    if limit_matches is not None:
        keep = sorted(frame["match_id"].unique())[:limit_matches]
        frame = frame[frame["match_id"].isin(keep)].reset_index(drop=True)
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--limit-matches",
        type=int,
        default=None,
        help="restrict DQ scoring to this many matches per split (smoke test)",
    )
    parser.add_argument(
        "--retain-mode",
        default=RetainPolicy.mode,
        choices=["base_rate", "constant", "exclude"],
        help="how the unlearnable retain option is handled; an ablation axis",
    )
    parser.add_argument(
        "--reference-mode",
        default="mean",
        choices=["mean", "p75", "max"],
        help="reference aggregation; mean is primary, max demonstrates the bias",
    )
    parser.add_argument("--min-actions", type=int, default=meta.DEFAULT_MIN_ACTIONS)
    parser.add_argument("--selection-epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--out", default=None, help="report directory")
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="fit and save the models, then stop; leaves every report untouched",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="where to save the fitted models; required to save a non-default run",
    )
    args = parser.parse_args(argv)

    # Ablations and smoke tests must not replace the headline models.
    is_headline = (
        args.limit_matches is None
        and args.retain_mode == RetainPolicy.mode
        and args.reference_mode == "mean"
        and args.selection_epochs == DEFAULT_EPOCHS
        and args.seed == settings.random_seed
    )
    save = is_headline or args.models_dir is not None
    if args.fit_only and not save:
        parser.error("--fit-only with non-default settings needs --models-dir")

    out = Path(args.out) if args.out else (paths.reports / "decision_quality")
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "random_seed": args.seed,
        "retain_mode": args.retain_mode,
        "reference_mode": args.reference_mode,
        "limit_matches": args.limit_matches,
    }

    # --- 1. success models -------------------------------------------------- #
    print("=== success models ===")
    suite = train_success_suite(
        retain=RetainPolicy(mode=args.retain_mode), progress=print
    )
    report["success"] = suite.as_dict()

    # --- 2. state value ----------------------------------------------------- #
    print("\n=== expected threat ===")
    train_matches = [
        m for m in sb.load_match_inventory() if split_mod.split_for(m) is Split.TRAIN
    ]
    xt = ExpectedThreat().fit(train_matches)
    print(f"  {xt.summary()}")
    report["expected_threat"] = xt.summary()

    # --- 3. reference policy ------------------------------------------------ #
    print("\n=== reference policy (pi_ref) ===")
    selection_train = load_all_candidates(Split.TRAIN, args.limit_matches)
    selection_eval = {
        name: load_all_candidates(split, args.limit_matches)
        for name, split in EVALUATION_SPLITS
    }
    print(f"  train candidates: {len(selection_train):,}")

    policies = {
        "uniform": sel.uniform_selection(selection_eval),
        "binary_relevance": sel.train_binary_relevance_selection(
            selection_train, selection_eval
        ),
        "listwise": sel.train_listwise_selection(
            selection_train,
            selection_eval,
            sel.ListwiseConfig(epochs=args.selection_epochs, seed=args.seed),
            progress=print,
        ),
    }
    report["selection"] = {k: v.as_dict() for k, v in policies.items()}
    for name, policy in policies.items():
        for split_name, policy_report in policy.reports.items():
            print(
                f"  {name:18s} {split_name:16s} CE {policy_report.cross_entropy:.4f} "
                f"(uniform {policy_report.uniform_cross_entropy:.4f}, "
                f"skill {policy_report.skill:+.4f})  "
                f"top-1 {policy_report.top_k[1]:.4f}  top-5 {policy_report.top_k[5]:.4f}"
            )

    best = max(
        (p for p in policies.values() if p.name != "uniform"),
        key=lambda p: p.reports["validation"].skill,
    )
    print(f"\n  reference policy selected on validation skill: {best.name}")
    report["selected_policy"] = best.name

    turnover = TurnoverModel()
    models = DecisionQualityModels(
        suite=suite,
        xt=xt,
        policy=best,
        config=QConfig(turnover=turnover, reference_mode=args.reference_mode),
        metadata={"random_seed": args.seed, "limit_matches": args.limit_matches},
    )
    if save:
        print(f"  saved models to {save_models(models, args.models_dir)}")
    else:
        print("  models not saved: non-default run (pass --models-dir to keep them)")
    if args.fit_only:
        return 0

    # --- 4. DQ --------------------------------------------------------------- #
    print("\n=== decision quality ===")
    scored_by_split: dict[str, pd.DataFrame] = {}
    dq_reports: dict[str, object] = {}

    for name, _split in EVALUATION_SPLITS:
        scored = models.score(selection_eval[name])
        scored_by_split[name] = scored
        summary = summarise(
            scored,
            mode=args.reference_mode,
            retain_policy=suite.retain.as_dict(),
            turnover=turnover.as_dict(),
            uniform_reference=False,
        )
        print(f"  -- {name} --")
        print(f"     {json.dumps(summary.as_dict(), indent=6)[:600]}")
        dq_reports[name] = summary.as_dict()

    report["decision_quality"] = dq_reports

    # --- 5. the Franks battery ----------------------------------------------- #
    print("\n=== Franks meta-metric battery ===")
    battery: dict[str, object] = {}
    errors: dict[str, object] = {}
    enriched_by_split: dict[str, pd.DataFrame] = {}
    for name, split in EVALUATION_SPLITS:
        scored = scored_by_split[name]
        played = scored[scored["observed"]].copy()

        matches = [
            m for m in sb.load_match_inventory() if split_mod.split_for(m) is split
        ]
        if args.limit_matches is not None:
            keep = set(played["match_id"].unique())
            matches = [m for m in matches if m.match_id in keep]

        identities = ident.load_identity_table(matches)
        # Read this split's candidates explicitly. Relying on `frame` from the
        # scoring loop above leaks the last split's geometry into every battery
        # and silently produces NaN threat-added.
        candidates = drop_excluded_candidates(selection_eval[name], suite)
        geometry = candidates.loc[
            candidates["observed"],
            ["match_id", "event_id", "origin_x", "origin_y", "target_x", "target_y"],
        ]
        joined = played.merge(
            identities, on=["match_id", "event_id"], how="inner", validate="one_to_one"
        ).merge(geometry, on=["match_id", "event_id"], how="left", validate="one_to_one")
        print(f"  {name}: {len(joined):,} played actions with an identified player")
        if joined.empty:
            continue

        result = meta.MetaMetricReport(metric="dq", split=name)
        try:
            result.discrimination = meta.discrimination_curve(
                joined["dq"].to_numpy(), joined["player_id"].to_numpy(), seed=args.seed
            )
        except meta.InsufficientPlayersError as exc:
            result.notes.append(f"discrimination: {exc}")

        realised = ident.realised_outcomes(matches)
        comparison = joined.merge(
            realised[["player_id", "goals_assists_per_90", "minutes"]],
            on="player_id",
            how="left",
        )
        # Threat added: xT at the action's target minus xT where the ball was.
        # This is the transparent incumbent `DQ` must be shown not to restate --
        # if the two correlate highly at player level, `DQ` is a reparametrisation
        # of xT rather than a new measurement, which is H2 failing.
        geometry_columns = ["origin_x", "origin_y", "target_x", "target_y"]
        if comparison[geometry_columns].isna().to_numpy().any():
            missing = int(comparison[geometry_columns].isna().any(axis=1).sum())
            raise RuntimeError(
                f"{missing} rows in {name} have no candidate geometry after the "
                "join; threat-added would be NaN and the independence test "
                "silently meaningless"
            )
        comparison["xt_added"] = xt_at(
            xt, comparison["target_x"].to_numpy(), comparison["target_y"].to_numpy()
        ) - xt_at(
            xt, comparison["origin_x"].to_numpy(), comparison["origin_y"].to_numpy()
        )
        comparison["q_value_metric"] = comparison["q_value"]
        try:
            result.independence = meta.independence(
                comparison,
                value_column="dq",
                against=("xt_added", "q_value_metric", "goals_assists_per_90"),
                player_column="player_id",
                min_actions=args.min_actions,
            )
        except meta.InsufficientPlayersError as exc:
            result.notes.append(f"independence: {exc}")

        for d in result.discrimination:
            print(
                f"     discrimination >= {d.min_actions:3d} actions: "
                f"r={d.mean_correlation:+.4f} (null {d.shuffled_mean:+.4f}), "
                f"n={d.n_players}, SB={d.spearman_brown:+.4f}"
            )
        for i in result.independence:
            print(
                f"     independence vs {i.against:22s} r={i.correlation:+.4f} "
                f"(n={i.n_players}) {'OK' if i.is_independent else 'NOT INDEPENDENT'}"
            )
        print(f"     verdict: {result.verdict()}")
        battery[name] = result.as_dict()

        # --- 6. error analysis (CONTEXT.md §13.5) ------------------------- #
        enriched = comparison.merge(
            candidates.loc[
                candidates["observed"], ["match_id", "event_id", "n_visible_opponents"]
            ],
            on=["match_id", "event_id"],
            how="left",
            validate="one_to_one",
        )
        analysis = err.analyse(enriched, split=name)
        print(f"     {analysis.verdict()}")
        for stratum in analysis.by_dimension.get("position_group", []):
            print(
                f"       {stratum.value:12s} n={stratum.n:7,d}  "
                f"mean DQ {stratum.mean:+.6f} +- {stratum.standard_error:.6f}  "
                f"positive {stratum.fraction_positive:.3f}"
            )
        errors[name] = analysis.as_dict()
        enriched_by_split[name] = enriched

    report["meta_metrics"] = battery
    report["error_analysis"] = errors

    destination = out / "decision_quality.json"
    destination.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {destination}")

    for name, scored in scored_by_split.items():
        path = out / f"dq_{name}.parquet"
        scored.to_parquet(path, index=False)
        print(f"wrote {path}")
    # The enriched frame carries identity and geometry alongside `DQ`, so the
    # error analysis and Phase 5's ablations can run without re-scoring.
    for name, enriched in enriched_by_split.items():
        path = out / f"dq_played_{name}.parquet"
        enriched.to_parquet(path, index=False)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
