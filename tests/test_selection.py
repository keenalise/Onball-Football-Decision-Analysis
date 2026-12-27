"""Tests for the reference policy ``pi_ref``.

`DQ` scores an action against the expectation of the menu under this policy, so
`pi_ref` decides what "typical" means. Two properties are load-bearing:

1. **Probabilities normalise within a decision, not across the dataset.** A
   softmax leaking across decisions would make a menu's reference depend on how
   many other decisions happened to be in the batch.
2. **No candidate receives exactly zero mass.** With a zero, one confidently
   mispredicted true option makes ``log pi_ref`` infinite and `DQ` explodes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.features.extraction import FEATURE_COLUMNS
from beyond_the_result.models import selection as sel


def _menus(
    n_decisions: int = 20, menu_size: int = 5, seed: int = 0, chosen_first: bool = True
) -> pd.DataFrame:
    """Candidate menus whose chosen action depends on one feature."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_decisions):
        pick = 0 if chosen_first else int(rng.integers(menu_size))
        for i in range(menu_size):
            row = {name: float(rng.normal()) for name in FEATURE_COLUMNS}
            row["match_id"] = f"m{d // 5}"
            row["event_id"] = f"e{d}"
            row["candidate_index"] = i
            row["observed"] = i == pick
            # A feature that identifies the chosen action, so a model can learn.
            row[FEATURE_COLUMNS[0]] = 3.0 if i == pick else -1.0
            rows.append(row)
    return pd.DataFrame(rows)


def _ragged() -> pd.DataFrame:
    """Menus of different sizes, as real decisions have."""
    rows = []
    for d, size in enumerate([2, 7, 13]):
        for i in range(size):
            row = {name: 0.0 for name in FEATURE_COLUMNS}
            row.update(
                {
                    "match_id": "m1",
                    "event_id": f"e{d}",
                    "candidate_index": i,
                    "observed": i == 0,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #


def test_probabilities_sum_to_one_within_each_decision() -> None:
    frame = _ragged()
    groups = sel.decision_groups(frame)
    probabilities = sel.softmax_by_group(np.zeros(len(frame)), groups)
    for index in groups.values():
        assert probabilities[index].sum() == pytest.approx(1.0)


def test_normalisation_does_not_leak_across_decisions() -> None:
    """One decision's scores must not change another's reference."""
    frame = _ragged()
    groups = sel.decision_groups(frame)
    scores = np.zeros(len(frame))
    first = sel.softmax_by_group(scores, groups)
    scores[groups[("m1", "e2")]] = 50.0  # a wildly confident third decision
    second = sel.softmax_by_group(scores, groups)
    unchanged = groups[("m1", "e0")]
    assert np.allclose(first[unchanged], second[unchanged])


def test_no_candidate_gets_exactly_zero_mass() -> None:
    """A zero makes log pi_ref infinite and `DQ` explode."""
    frame = _ragged()
    scores = np.full(len(frame), -1000.0)
    scores[0] = 1000.0
    probabilities = sel.softmax_by_group(scores, sel.decision_groups(frame))
    assert np.all(probabilities > 0.0)


def test_a_uniform_score_gives_a_uniform_policy() -> None:
    frame = _ragged()
    groups = sel.decision_groups(frame)
    probabilities = sel.softmax_by_group(np.zeros(len(frame)), groups)
    for index in groups.values():
        assert np.allclose(probabilities[index], 1.0 / len(index), atol=1e-5)


def test_softmax_is_numerically_safe_for_large_scores() -> None:
    frame = _ragged()
    probabilities = sel.softmax_by_group(
        np.full(len(frame), 1e4), sel.decision_groups(frame)
    )
    assert np.all(np.isfinite(probabilities))


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def test_a_uniform_policy_scores_the_uniform_cross_entropy() -> None:
    frame = _ragged()
    policy = sel.uniform_selection({"validation": frame})
    report = policy.reports["validation"]
    assert report.cross_entropy == pytest.approx(report.uniform_cross_entropy, abs=1e-3)
    assert report.skill == pytest.approx(0.0, abs=1e-3)


def test_a_perfect_policy_has_near_zero_cross_entropy_and_full_skill() -> None:
    frame = _menus(seed=1)
    observed = frame["observed"].to_numpy(dtype=bool)
    scores = np.where(observed, 30.0, -30.0)
    probabilities = sel.softmax_by_group(scores, sel.decision_groups(frame))
    report = sel.evaluate_selection("perfect", frame, probabilities)
    assert report.cross_entropy < 1e-3
    assert report.skill > 0.99
    assert report.top_k[1] == pytest.approx(1.0)
    assert report.mean_reciprocal_rank == pytest.approx(1.0)


def test_ranks_are_resolved_pessimistically() -> None:
    """A policy that scores everything equally must not look good.

    Counting only strictly-greater candidates would give a uniform policy a
    top-1 of 100%, because nothing is strictly greater when everything is equal.
    A tied candidate therefore ranks below everything it ties with.
    """
    frame = _ragged()
    probabilities = sel.softmax_by_group(
        np.zeros(len(frame)), sel.decision_groups(frame)
    )
    report = sel.evaluate_selection("tied", frame, probabilities)
    assert report.top_k[1] == pytest.approx(0.0), "a uniform policy ranked first"
    assert report.mean_reciprocal_rank < 0.5
    assert report.cross_entropy > 0.5


def test_a_uniform_policy_does_not_claim_perfect_top_1() -> None:
    """The regression that motivated the fix: the full run reported top-1 = 1.0
    and MRR = 1.0 for the uniform baseline, which is nonsense."""
    frame = _ragged()
    policy = sel.uniform_selection({"validation": frame})
    report = policy.reports["validation"]
    assert report.top_k[1] < 1.0
    assert report.mean_reciprocal_rank < 1.0


def test_top_k_is_monotone_in_k() -> None:
    frame = _menus(seed=2, chosen_first=False)
    rng = np.random.default_rng(3)
    probabilities = sel.softmax_by_group(
        rng.normal(0, 1, len(frame)), sel.decision_groups(frame)
    )
    report = sel.evaluate_selection("random", frame, probabilities)
    values = [report.top_k[k] for k in sorted(report.top_k)]
    assert values == sorted(values)


def test_decisions_without_a_played_action_are_skipped_not_invented() -> None:
    """68 decisions corpus-wide have no candidate matching the played action."""
    frame = _ragged()
    frame["observed"] = False
    with pytest.raises(sel.NoObservedActionError):
        sel.evaluate_selection("none", frame, np.full(len(frame), 0.1))


def test_a_frame_mixing_labelled_and_unlabelled_decisions_uses_only_the_labelled() -> None:
    frame = _ragged()
    frame.loc[frame["event_id"] == "e0", "observed"] = False
    probabilities = sel.softmax_by_group(
        np.zeros(len(frame)), sel.decision_groups(frame)
    )
    report = sel.evaluate_selection("partial", frame, probabilities)
    assert report.n_decisions == 2


def test_the_report_is_serialisable() -> None:
    frame = _ragged()
    policy = sel.uniform_selection({"validation": frame})
    d = policy.reports["validation"].as_dict()
    assert {"cross_entropy", "uniform_cross_entropy", "skill_vs_uniform", "top_k"} <= set(d)


# --------------------------------------------------------------------------- #
# Padding for the listwise model
# --------------------------------------------------------------------------- #


def test_padding_packs_ragged_menus_and_records_the_choice() -> None:
    frame = _ragged()
    features, mask, chosen = sel.pad_menus(frame, sel.decision_groups(frame))
    assert features.shape == (3, 13, len(FEATURE_COLUMNS))
    assert list(mask.sum(axis=1)) == [2, 7, 13]
    assert list(chosen) == [0, 0, 0]


def test_padding_marks_an_unlabelled_decision_with_minus_one() -> None:
    """Those rows are dropped by the caller rather than trained on."""
    frame = _ragged()
    frame.loc[frame["event_id"] == "e1", "observed"] = False
    _, _, chosen = sel.pad_menus(frame, sel.decision_groups(frame))
    assert chosen[1] == -1


def test_padded_slots_are_zero_and_masked_out() -> None:
    frame = _ragged()
    features, mask, _ = sel.pad_menus(frame, sel.decision_groups(frame))
    assert np.all(features[0, 2:] == 0.0)
    assert not mask[0, 2:].any()


# --------------------------------------------------------------------------- #
# Fitted policies
# --------------------------------------------------------------------------- #


def test_the_binary_relevance_policy_learns_a_learnable_choice() -> None:
    train = _menus(n_decisions=400, seed=4)
    evaluation = {"validation": _menus(n_decisions=100, seed=5)}
    policy = sel.train_binary_relevance_selection(train, evaluation)
    report = policy.reports["validation"]
    assert report.skill > 0.3, "failed to beat a uniform policy on a clean signal"


def test_the_listwise_policy_learns_a_learnable_choice() -> None:
    torch = pytest.importorskip("torch", reason="requires the `deep` extra")
    assert torch is not None
    train = _menus(n_decisions=400, seed=6)
    evaluation = {"validation": _menus(n_decisions=100, seed=7)}
    policy = sel.train_listwise_selection(
        train, evaluation, sel.ListwiseConfig(epochs=25, device="cpu")
    )
    report = policy.reports["validation"]
    # Both are asserted because they can diverge: the model can rank the chosen
    # action first while still being under-confident, which shows up as ranking
    # near 1.0 and modest cross-entropy skill.
    assert report.top_k[1] > 0.9, "failed to rank the chosen action first"
    assert report.skill > 0.3, "ranked well but stayed under-confident"
    assert policy.listwise


def test_a_fitted_policy_still_normalises_within_decisions() -> None:
    train = _menus(n_decisions=200, seed=8)
    policy = sel.train_binary_relevance_selection(train, {})
    frame = _ragged()
    probabilities = policy.predict(frame)
    for index in sel.decision_groups(frame).values():
        assert probabilities[index].sum() == pytest.approx(1.0)


def test_predicting_on_an_empty_frame_returns_an_empty_array() -> None:
    policy = sel.SelectionModel(name="empty")
    assert policy.predict(pd.DataFrame()).shape == (0,)


class TestChunkedInference:
    """Scoring a split in chunks must not change the answer.

    The chunking exists to bound GPU memory: the cross-domain split is ~2.5M
    candidates and scoring it in one tensor exhausted a 4 GB card. Because it
    is a memory fix applied to a published pipeline, what matters is that it
    changes no number.

    "No number" means *to float32 precision*, not bitwise. BLAS chooses
    different blocking for different matrix shapes, so a 5,000-row matmul and
    fifty-two 97-row matmuls accumulate in a different order. Measured here,
    that moves 0.4% of scores by at most 3e-08. These are unnormalised
    selection scores feeding a softmax, and `DQ` has a standard deviation of
    0.0093, so the perturbation is some six orders of magnitude below anything
    reported. Asserting bitwise equality would be asserting something float32
    does not provide.
    """

    #: Tolerance for chunk-order differences. Two orders of magnitude above the
    #: measured 3e-08 so the test is not itself flaky, and still far below any
    #: quantity this project reports.
    TOLERANCE = 1e-6

    @staticmethod
    def _scorer():
        torch = pytest.importorskip("torch")
        from torch import nn

        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(6, 12), nn.GELU(), nn.Linear(12, 1))
        net.eval()
        return torch, net

    def test_chunked_matches_single_pass(self):
        torch, net = self._scorer()
        rng = np.random.default_rng(0)
        rows = rng.normal(size=(5_000, 6)).astype(np.float32)
        device = torch.device("cpu")

        whole = sel._score_chunked(net, rows, device, torch, chunk=len(rows))
        chunked = sel._score_chunked(net, rows, device, torch, chunk=97)
        np.testing.assert_allclose(whole, chunked, rtol=self.TOLERANCE, atol=self.TOLERANCE)

    def test_chunk_size_never_changes_the_answer(self):
        torch, net = self._scorer()
        rng = np.random.default_rng(1)
        rows = rng.normal(size=(1_000, 6)).astype(np.float32)
        device = torch.device("cpu")
        reference = sel._score_chunked(net, rows, device, torch, chunk=1_000)
        for chunk in (1, 7, 128, 999, 10_000):
            np.testing.assert_allclose(
                sel._score_chunked(net, rows, device, torch, chunk=chunk),
                reference,
                rtol=self.TOLERANCE,
                atol=self.TOLERANCE,
                err_msg=f"chunk={chunk}",
            )

    def test_softmax_output_is_unaffected(self):
        """What the pipeline actually consumes is the per-decision softmax."""
        torch, net = self._scorer()
        rng = np.random.default_rng(2)
        rows = rng.normal(size=(600, 6)).astype(np.float32)
        device = torch.device("cpu")
        groups = {d: np.arange(d * 20, (d + 1) * 20) for d in range(30)}

        whole = sel.softmax_by_group(
            sel._score_chunked(net, rows, device, torch, chunk=600), groups
        )
        chunked = sel.softmax_by_group(
            sel._score_chunked(net, rows, device, torch, chunk=13), groups
        )
        np.testing.assert_allclose(whole, chunked, rtol=self.TOLERANCE, atol=self.TOLERANCE)
        # Each decision's probabilities must still sum to one.
        for index in groups.values():
            assert chunked[index].sum() == pytest.approx(1.0)

    def test_output_length_matches_input(self):
        torch, net = self._scorer()
        device = torch.device("cpu")
        for n in (0, 1, 250):
            rows = np.zeros((n, 6), dtype=np.float32)
            assert sel._score_chunked(net, rows, device, torch, chunk=64).shape == (n,)
