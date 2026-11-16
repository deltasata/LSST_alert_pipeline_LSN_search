"""The temporal criterion: the gap between two objects' observing intervals.

Each object has an interval ``[firstDiaSourceMjdTai, lastDiaSourceMjdTai]``::

    gap = MAX(0, MAX(first_A, first_B) - MIN(last_A, last_B))

The last test is a case where this differs from ``ABS(last_A - last_B)``.
"""

from __future__ import annotations

import pytest

from lenssn.stage3_pairs import interval_gap_days


def test_overlapping_intervals_give_zero_gap() -> None:
    """Overlapping intervals have zero gap, whatever their end points."""
    assert interval_gap_days(100.0, 200.0, 150.0, 250.0) == 0.0


def test_fully_contained_interval_gives_zero_gap() -> None:
    assert interval_gap_days(100.0, 300.0, 150.0, 160.0) == 0.0


def test_disjoint_intervals_give_the_dark_time() -> None:
    """A ends at 200, B starts at 260: the gap is 60 days."""
    assert interval_gap_days(100.0, 200.0, 260.0, 300.0) == 60.0


def test_gap_is_symmetric() -> None:
    assert interval_gap_days(100.0, 200.0, 260.0, 300.0) == interval_gap_days(
        260.0, 300.0, 100.0, 200.0
    )


def test_touching_intervals_give_zero() -> None:
    assert interval_gap_days(100.0, 200.0, 200.0, 300.0) == 0.0


@pytest.mark.parametrize(
    ("gap_days", "expected_keep"),
    [(0.0, True), (99.0, True), (99.9, True), (100.0, False), (150.0, False)],
)
def test_threshold_is_strict_less_than(gap_days: float, expected_keep: bool) -> None:
    """'keep if gap < 100 days' -- 100.0 exactly does not pass."""
    gap = interval_gap_days(100.0, 200.0, 200.0 + gap_days, 300.0 + gap_days)
    assert (gap < 100.0) is expected_keep


def test_long_overlapping_histories_are_where_the_old_cut_broke() -> None:
    """A spans MJD 100-465 and B spans 300-310 inside it: the gap is zero.

    The difference of the last detections, |465 - 310| = 155 days, would
    reject the pair.
    """
    first_a, last_a = 100.0, 465.0
    first_b, last_b = 300.0, 310.0

    assert interval_gap_days(first_a, last_a, first_b, last_b) == 0.0

    endpoint_difference = abs(last_a - last_b)
    assert endpoint_difference == 155.0
    assert endpoint_difference >= 100.0  # a cut on this difference would reject the pair
