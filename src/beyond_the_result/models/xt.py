"""Expected Threat (xT): a transparent, grid-based state-value model.

Following Singh (2019), the pitch is discretised into a grid and each zone is
assigned the probability that a possession starting there ends in a goal. The
value function satisfies

    V(z) = s(z) · g(z)  +  m(z) · Σ_z'  T(z, z') · V(z')

where for zone ``z``:

===== ============================================================
s(z)  probability the player shoots
g(z)  probability a shot from z scores
m(z)  probability the player moves the ball (= 1 - s(z))
T     where the ball goes, given a move
===== ============================================================

Solved by value iteration. This is the project's interpretable state-value
reference: it needs only event data, has no hyperparameters beyond the grid
size, and produces a heatmap a coach can read.

It is a **baseline**, not the contribution. Its role is to be the thing a richer
value model must beat, and the fallback if richer models fail to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from beyond_the_result.data import statsbomb as sb
from beyond_the_result.features import geometry as geo

#: Grid resolution. 16 x 12 is the convention established by Singh (2019).
DEFAULT_N_X = 16
DEFAULT_N_Y = 12

#: Moves whose destination falls outside the pitch, or which lose possession,
#: terminate the possession and contribute zero future value.
MOVE_TYPES: frozenset[str] = frozenset({"Pass", "Carry", "Dribble"})


class NotFittedError(RuntimeError):
    """The model was used before `fit` was called."""


class ConvergenceError(RuntimeError):
    """Value iteration hit the iteration cap without converging."""


@dataclass
class ExpectedThreat:
    """Grid-based state-value model fitted from event data.

    Attributes are populated by :meth:`fit` and are all directly inspectable,
    which is the point of using xT as the transparent reference.
    """

    n_x: int = DEFAULT_N_X
    n_y: int = DEFAULT_N_Y
    #: Value iteration stops when the largest zone update falls below this.
    tolerance: float = 1e-6
    #: Safety cap only; `tolerance` governs correctness. Convergence is slow when
    #: few zones have any shots, because the chain can then terminate only
    #: through those zones: a 10-match fit needed 244 iterations, so 200 was too
    #: tight. Non-convergence is raised, never returned silently.
    max_iterations: int = 2000

    shot_probability: np.ndarray | None = field(default=None, repr=False)
    goal_probability: np.ndarray | None = field(default=None, repr=False)
    move_probability: np.ndarray | None = field(default=None, repr=False)
    transition: np.ndarray | None = field(default=None, repr=False)
    value: np.ndarray | None = field(default=None, repr=False)
    iterations_run: int = 0
    n_actions_seen: int = 0

    # -- grid helpers ------------------------------------------------------- #

    def cell(self, point: tuple[float, float]) -> tuple[int, int]:
        """Grid cell containing a pitch point, clamped to the grid."""
        x = min(self.n_x - 1, max(0, int(point[0] / geo.PITCH_LENGTH * self.n_x)))
        y = min(self.n_y - 1, max(0, int(point[1] / geo.PITCH_WIDTH * self.n_y)))
        return x, y

    @property
    def is_fitted(self) -> bool:
        return self.value is not None

    def _require_fitted(self) -> np.ndarray:
        if self.value is None:
            raise NotFittedError("call fit() before using the model")
        return self.value

    # -- fitting ------------------------------------------------------------ #

    def fit_from_events(self, events: list[dict[str, Any]]) -> ExpectedThreat:
        """Fit from an in-memory event list. Used by tests and small studies."""
        return self._fit_iter([(None, events)])

    def fit(self, matches: list[sb.MatchRef]) -> ExpectedThreat:
        """Estimate the model from the events of the given matches.

        Streams one match at a time; nothing is accumulated beyond the counts.
        Only pass matches from the **training** split.
        """
        return self._fit_iter(
            (m, ev) for m, ev, _f in sb.iter_matches(matches, with_frames=False)
        )

    def _fit_iter(self, match_events: Any) -> ExpectedThreat:
        """Shared fitting core over an iterable of ``(match, events)``."""
        shots = np.zeros((self.n_x, self.n_y))
        goals = np.zeros((self.n_x, self.n_y))
        moves = np.zeros((self.n_x, self.n_y))
        trans = np.zeros((self.n_x, self.n_y, self.n_x, self.n_y))
        seen = 0

        for _match, events in match_events:
            for event in events:
                type_name = event["type"]["name"]
                loc = event.get("location")
                if not loc or len(loc) < 2:
                    continue
                sx, sy = self.cell((float(loc[0]), float(loc[1])))

                if type_name == "Shot":
                    shots[sx, sy] += 1
                    seen += 1
                    if event.get("shot", {}).get("outcome", {}).get("name") == "Goal":
                        goals[sx, sy] += 1
                elif type_name in MOVE_TYPES:
                    # Every move ATTEMPT counts: the player chose to move, and
                    # choosing is what the selection probability models. Only a
                    # move that actually arrived contributes a transition.
                    moves[sx, sy] += 1
                    seen += 1
                    end = self._move_destination(event, type_name)
                    if end is None:
                        continue  # possession lost: terminal, contributes no value
                    ex, ey = self.cell(end)
                    trans[sx, sy, ex, ey] += 1

        total = shots + moves
        with np.errstate(invalid="ignore", divide="ignore"):
            self.shot_probability = np.where(total > 0, shots / total, 0.0)
            self.move_probability = np.where(total > 0, moves / total, 0.0)
            self.goal_probability = np.where(shots > 0, goals / shots, 0.0)
            # Divide by move ATTEMPTS, not by successful moves. Rows therefore
            # sum to P(the move arrives) <= 1, and the shortfall is possession
            # loss -- a terminal state worth zero. Renormalising rows to 1 would
            # make the ball random-walk until a shot and inflate every zone.
            attempts = moves[:, :, np.newaxis, np.newaxis]
            self.transition = np.where(attempts > 0, trans / attempts, 0.0)

        self.n_actions_seen = seen
        self._solve()
        return self

    @staticmethod
    def _move_destination(
        event: dict[str, Any], type_name: str
    ) -> tuple[float, float] | None:
        """End location of a move, or None when it cannot be determined.

        A failed pass is a real terminal outcome, so it is excluded from the
        transition matrix rather than being credited with reaching its target.
        """
        if type_name == "Pass":
            if event.get("pass", {}).get("outcome") is not None:
                return None  # incomplete: possession ends, no transition
            end = event.get("pass", {}).get("end_location")
        elif type_name == "Carry":
            end = event.get("carry", {}).get("end_location")
        else:  # Dribble
            if event.get("dribble", {}).get("outcome", {}).get("name") != "Complete":
                return None
            end = event.get("location")
        if not end or len(end) < 2:
            return None
        return float(end[0]), float(end[1])

    def _solve(self) -> None:
        """Value iteration to convergence."""
        assert self.shot_probability is not None
        assert self.goal_probability is not None
        assert self.move_probability is not None
        assert self.transition is not None

        value = np.zeros((self.n_x, self.n_y))
        immediate = self.shot_probability * self.goal_probability

        for iteration in range(1, self.max_iterations + 1):
            # Expected future value: sum over destinations of T(z -> z') V(z')
            future = np.tensordot(self.transition, value, axes=([2, 3], [0, 1]))
            updated = immediate + self.move_probability * future
            delta = float(np.max(np.abs(updated - value)))
            value = updated
            if delta < self.tolerance:
                self.iterations_run = iteration
                break
        else:
            # A half-solved value function would be silently wrong everywhere
            # downstream, so refuse to return one.
            raise ConvergenceError(
                f"value iteration did not converge in {self.max_iterations} iterations "
                f"(last delta {delta:.3e}, tolerance {self.tolerance:.1e}). "
                "Raise max_iterations, or check that some zones have shots so the "
                "possession chain can terminate."
            )

        self.value = value

    # -- use ---------------------------------------------------------------- #

    def value_at(self, point: tuple[float, float]) -> float:
        """State value at a pitch location."""
        value = self._require_fitted()
        x, y = self.cell(point)
        return float(value[x, y])

    def value_grid(self) -> np.ndarray:
        """The fitted value surface, shape ``(n_x, n_y)``."""
        return self._require_fitted().copy()

    def summary(self) -> dict[str, Any]:
        """Inspectable summary for logging and reports."""
        value = self._require_fitted()
        return {
            "grid": [self.n_x, self.n_y],
            "actions_seen": self.n_actions_seen,
            "iterations_run": self.iterations_run,
            "converged": self.iterations_run < self.max_iterations,
            "value_min": float(value.min()),
            "value_max": float(value.max()),
            "value_mean": float(value.mean()),
        }
