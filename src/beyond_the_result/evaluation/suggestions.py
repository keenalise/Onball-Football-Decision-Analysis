"""What the player could have done instead.

`DQ` is untouched by this module: a choice is still judged against what typical
players would do. This only *illustrates* a better alternative.

Naming the single highest-valued option would mislead, because the maximum of
many noisy estimates is usually an overestimate (CONTEXT.md §12). Three limits
keep a suggestion defensible:

* it must be something typical players really do here (``MIN_LIKELIHOOD``), so
  the success models are not asked about options they never saw played;
* it must be better by a margin that is not just noise (``MIN_GAIN``);
* it is never *retain*, whose success chance is assumed rather than learned;
* after a dead ball it is always a pass, and after a penalty there is none.

Passes and shots are listed before the single best carry, whatever the values. A
carry counts as a success when the team simply still has the ball, so its value
is optimistic and "carry it five metres" would otherwise top nearly every list.

``scripts/check_suggestions.py`` measures how the suggested kind of option turned
out when players did take it. That is evidence about played options only; whether
the *unplayed* suggestion would have worked cannot be observed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.evaluation.metrics import bootstrap_ci

#: Typical players choose the option at least this often in this situation.
MIN_LIKELIHOOD = 0.10
#: Required gain in value (goals per action); about a fifth of the spread of `DQ`.
MIN_GAIN = 0.002
#: An option of the same type ending this close to the real one is the same choice.
SAME_CHOICE_YARDS = 5.0

_KEYS = ["match_id", "event_id"]


def eligible(options: pd.DataFrame) -> pd.Series:
    """Options common enough, and learned rather than assumed."""
    return (options["pi_ref"] >= MIN_LIKELIHOOD) & (options["action_type"] != "retain")


def needs_suggestion(decisions: pd.DataFrame) -> pd.Series:
    """Worse than typical, or it failed."""
    return (decisions["dq"] <= 0) | decisions["success"].eq(False)


def suggestions(played: pd.Series, menu: pd.DataFrame, passes: int = 2) -> pd.DataFrame:
    """Better options for one decision: passes and shots by value, then one carry.

    May be empty.
    """
    restart = played.get("restart")
    if pd.notna(restart):
        menu = menu[(menu["action_type"] == "pass") & (restart != "Penalty")]
    found = menu[
        eligible(menu)
        & ~menu["observed"]
        & (menu["q_value"] >= played["q_value"] + MIN_GAIN)
        & (menu["q_value"] > played["reference_value"])
    ]
    end_x, end_y = played.get("end_x"), played.get("end_y")
    if pd.notna(end_x) and pd.notna(end_y):
        gap = np.hypot(found["target_x"] - end_x, found["target_y"] - end_y)
        same = (found["action_type"] == played["action_type"]) & (gap < SAME_CHOICE_YARDS)
        found = found[~same]
    carry = found["action_type"] == "carry"
    found = pd.concat(
        [found[~carry].nlargest(passes, "q_value"), found[carry].nlargest(1, "q_value")]
    )
    found.insert(0, "number", range(1, len(found) + 1))
    return found


def check(options: pd.DataFrame, outcomes: pd.DataFrame, *, seed: int) -> dict[str, Any]:
    """Compare choices with results, and test the suggested kind of option.

    ``gap`` is predicted minus actual success over decisions where the player
    took the top eligible option of its type, averaged within matches and bootstrapped over
    them. Above zero means the suggestions promise too much.
    """
    options = options.reset_index(drop=True)
    played = options[options["observed"]].merge(
        outcomes[[*_KEYS, "success"]], on=_KEYS, how="inner", validate="one_to_one"
    )
    played = played[played["success"].notna()].assign(
        success=lambda d: d["success"].astype(bool), good=lambda d: d["dq"] > 0
    )
    pool = options[eligible(options)]
    top = pool.loc[
        pool.groupby([*_KEYS, "action_type"], sort=False, observed=True)["q_value"].idxmax(),
        [*_KEYS, "candidate_index"],
    ]
    taken = played.merge(top, on=[*_KEYS, "candidate_index"], validate="one_to_one")
    failed = ~played["success"]
    result: dict[str, Any] = {
        "decisions": len(played),
        "matches": int(played["match_id"].nunique()),
        "failed_but_good_choice": float(played.loc[failed, "good"].mean()),
        "worked_but_bad_choice": float((~played.loc[~failed, "good"]).mean()),
        "top_option_when_played": {},
    }
    for action, group in taken.groupby("action_type"):
        gaps = (group["p_success"] - group["success"]).groupby(group["match_id"]).mean()
        low, high = bootstrap_ci(gaps.to_numpy(), seed=seed)
        result["top_option_when_played"][str(action)] = {
            "decisions": len(group),
            "predicted": float(group["p_success"].mean()),
            "actual": float(group["success"].mean()),
            "gap": float(gaps.mean()),
            "gap_ci": [low, high],
        }
    return result
