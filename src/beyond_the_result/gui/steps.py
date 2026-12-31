"""The pipeline's steps, described for someone who has not read the code."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from beyond_the_result.config import paths


class StepState(StrEnum):
    DONE = "done"
    READY = "ready"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class Step:
    """One script the panel can run."""

    key: str
    icon: str
    title: str
    #: One sentence, no jargon.
    summary: str
    #: The longer "what is happening in the code" explanation.
    details: str
    #: Arguments after the Python executable.
    command: tuple[str, ...]
    #: How long it takes. Only durations recorded in the README are stated.
    duration: str
    #: Everything that must exist for the step to count as done.
    outputs: tuple[Path, ...] = ()
    #: Keys of the steps that must be done first.
    needs: tuple[str, ...] = ()
    #: Too large or too slow to repeat by accident: offered only when missing.
    only_when_missing: bool = False

    @property
    def is_done(self) -> bool:
        return bool(self.outputs) and all(p.exists() for p in self.outputs)

    @property
    def last_updated(self) -> datetime | None:
        """When the oldest of the step's outputs was written."""
        if not self.is_done:
            return None
        return datetime.fromtimestamp(min(p.stat().st_mtime for p in self.outputs))


def pipeline() -> tuple[Step, ...]:
    """Every step, in the order they have to run."""
    data, reports, models = paths.processed, paths.reports, paths.models_dir
    last = "split=validation/part-0000.parquet"
    return (
        Step(
            "download", "📥", "Get the match data",
            "Downloads the StatsBomb matches: what happened, and where players stood.",
            "Fetches the free StatsBomb matches that include '360' data, a snapshot of the "
            "visible players at each action. Everything else is built from these files.",
            ("scripts/download_data.py", "statsbomb"),
            "Slow: over 4 GB to download",
            (paths.statsbomb / "match_inventory.json", paths.statsbomb / "events"),
            only_when_missing=True,
        ),
        Step(
            "options", "🧭", "List every option",
            "For each action, works out what else the player could have done.",
            "At each moment on the ball, the code lists the possible passes, carries, shot, or "
            "keeping the ball: about 17 options. It describes each with numbers such as "
            "distance to goal and nearby opponents.",
            ("scripts/build_dataset.py",),
            "About 4 minutes: 13.6 million options",
            (data / "candidates" / last, paths.metadata / "candidate_dataset_build.json"),
            ("download",),
        ),
        Step(
            "players", "👥", "Record player positions",
            "Saves where every visible player stood at each decision.",
            "The neural networks in step 5 read the players directly, so they need this table.",
            ("scripts/build_player_sets.py",),
            "Slow",
            (data / "player_sets" / last, paths.metadata / "player_set_build.json"),
            ("download",),
        ),
        Step(
            "baselines", "📏", "Train the simple models",
            "Trains simple models first, to give the neural networks something to beat.",
            "Builds a map of how dangerous each part of the pitch is, then trains simple models "
            "to predict whether a pass will succeed.",
            ("scripts/train_baselines.py",),
            "Not recorded yet",
            (reports / "baselines" / "baseline_results.json", reports / "baselines" / "xt_grid.json"),
            ("options",),
        ),
        Step(
            "networks", "🧠", "Train the neural networks",
            "Trains three neural networks to predict pass success from player positions.",
            "This is a comparison experiment. The decision score in step 6 does not use these "
            "networks. Watch the 'val Brier' number in the log: it is the error, so lower is "
            "better.",
            ("scripts/train_set_models.py",),
            "About 4 to 6 minutes on your graphics card",
            (
                reports / "set_models" / "set_model_results.json",
                *(models / "set_models" / f"{n}.pt" for n in ("padded_mlp", "deep_sets", "vcse")),
            ),
            ("options", "players", "baselines"),
        ),
        Step(
            "score", "⭐", "Score every decision",
            "Trains the final models, saves them, and gives every decision a score.",
            "The main step. It learns how likely each option is to work and what a typical "
            "player would do. The decision score compares the chosen option with that typical "
            "choice.",
            ("scripts/build_decision_quality.py",),
            "About 25 minutes, using about 6 GB of memory",
            (
                reports / "decision_quality" / "decision_quality.json",
                reports / "decision_quality" / "dq_played_test_in_domain.parquet",
                models / "decision_quality" / "dq_models.pkl",
            ),
            ("options", "baselines"),
        ),
        Step(
            "ablations", "🔬", "Test the scoring rules",
            "Changes one scoring rule at a time to see how much each one matters.",
            "Researchers call this an ablation. If a small change of rule flipped the results, "
            "the score could not be trusted.",
            ("scripts/run_ablations.py",),
            "Seconds to minutes",
            (reports / "ablations" / "ablations.json",),
            ("score",),
        ),
        Step(
            "features", "🧩", "Test the inputs",
            "Checks how much the player positions help the pass model.",
            "Retrains the pass model without the position data, and with matches split a "
            "different way, then compares the errors.",
            ("scripts/run_component_ablations.py",),
            "A few minutes",
            (reports / "ablations" / "component_ablations.json",),
            ("options",),
        ),
        Step(
            "transfer", "🌍", "Test on women's football",
            "Checks whether models trained on men's matches still work on women's matches.",
            "Cameras saw fewer players in the women's matches, so the code compares situations "
            "with similar visibility. Otherwise a camera difference could look like a football "
            "difference.",
            ("scripts/run_cross_domain.py",),
            "Seconds to minutes",
            (reports / "cross_domain" / "cross_domain.json",),
            ("score",),
        ),
        Step(
            "figures", "📊", "Draw the figures",
            "Turns the saved results into the seven thesis figures.",
            "Only reads saved results, so it cannot change any number.",
            ("scripts/make_figures.py",),
            "Seconds",
            (reports / "figures" / "fig01_xt_surface.png",),
            ("baselines", "networks", "score", "ablations", "transfer"),
        ),
        Step(
            "digest", "📝", "Write the results summary",
            "Collects every headline number in one file.",
            "Copies each number from the saved results and notes which file it came from, so no "
            "number is typed by hand.",
            ("scripts/make_results_digest.py",),
            "Seconds",
            (reports / "results_digest.md",),
            ("networks", "score", "ablations", "features", "transfer"),
        ),
    )


#: Not part of the pipeline, but useful to run from the panel.
TOOLS: tuple[Step, ...] = (
    Step(
        "suggestions", "💡", "Check the better options",
        "Tests the suggestions and the tactical-foul rule against what really happened.",
        "Compares the predicted chance of each kind of suggested option with how often it worked "
        "when players did choose it.",
        ("scripts/check_suggestions.py",),
        "Under a minute",
        (paths.reports / "suggestions" / "suggestion_check.json",),
        ("score",),
    ),
    Step(
        "tests", "✅", "Check the code works",
        "Runs the project's automatic tests. It changes no results.",
        "Each dot in the log is one passed test. An F is a failure, explained further down.",
        ("-m", "pytest"),
        "About 30 seconds",
    ),
)


def state_of(step: Step, steps: tuple[Step, ...]) -> StepState:
    """Done, ready to run, or waiting for an earlier step."""
    if step.is_done:
        return StepState.DONE
    return StepState.BLOCKED if missing_needs(step, steps) else StepState.READY


def missing_needs(step: Step, steps: tuple[Step, ...]) -> list[Step]:
    """The earlier steps this one is still waiting for."""
    return [s for s in steps if s.key in step.needs and not s.is_done]


def next_step(steps: tuple[Step, ...]) -> Step | None:
    """The first unfinished step that can run now."""
    return next((s for s in steps if state_of(s, steps) is StepState.READY), None)


def find(key: str) -> Step | None:
    return next((s for s in (*pipeline(), *TOOLS) if s.key == key), None)
