"""Part A with detections counted by ALeRCE where Lasair's counter is low.

No broker is contacted.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from lenssn.config import PipelineConfig, load_config
from lenssn.sources.base import SourceUnavailableError
from lenssn.sources.lasair_rest import LasairRestSource
from lenssn.sources.recount import fetch_candidates_recounted


@pytest.fixture
def cfg() -> PipelineConfig:
    return load_config()


def rows(counts: dict[int, int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diaObjectId": list(counts),
            "ra": 10.0,
            "dec": -5.0,
            "firstDiaSourceMjdTai": 61350.0,
            "lastDiaSourceMjdTai": 61350.0,
            "nDiaSources": list(counts.values()),
            "sherlock_classification": "SN",
        }
    )


class FakeLasair:
    def __init__(self, frame: pd.DataFrame, truncated: bool = False) -> None:
        self.frame, self.truncated, self.calls_used = frame, truncated, 1
        self.asked: dict[str, Any] = {}

    def fetch_candidates(self, **kwargs: Any) -> pd.DataFrame:
        self.asked = kwargs
        return self.frame.copy()


class FakeAlerce:
    def __init__(self, counts: dict[int, int]) -> None:
        self.counts = counts
        self.asked: list[int] = []

    def fetch_objects(self, ids: list[int]) -> pd.DataFrame:
        self.asked = list(ids)
        found = [i for i in ids if i in self.counts]
        return pd.DataFrame(
            {
                "diaObjectId": found,
                "ra": 10.0,
                "dec": -5.0,
                "firstDiaSourceMjdTai": 61349.0,
                "lastDiaSourceMjdTai": 61352.0,
                "nDiaSources": [self.counts[i] for i in found],
            }
        )


def test_an_object_is_kept_if_either_count_reaches_the_cut(cfg: PipelineConfig) -> None:
    # 1: enough at Lasair.  2: one at Lasair, five at ALeRCE -> rescued.
    # 3: one at both -> dropped.  4: one at Lasair, unknown to ALeRCE -> dropped.
    lasair = FakeLasair(rows({1: 3, 2: 1, 3: 1, 4: 1}))
    alerce = FakeAlerce({1: 99, 2: 5, 3: 1})
    frame, stats = fetch_candidates_recounted(
        cfg, start_mjd=61340.0, end_mjd=61360.0, source=lasair, alerce=alerce
    )
    assert lasair.asked["n_dia_sources_min"] == 1, "Lasair is asked for every object"
    assert lasair.asked["call_limit"] == cfg.sherlock_filter.recount_call_limit
    assert alerce.asked == [2, 3, 4], "only objects below the cut at Lasair are recounted"

    by_id = frame.set_index("diaObjectId")
    assert sorted(by_id.index) == [1, 2]
    assert by_id.loc[1, "detection_count_from"] == "lasair" and by_id.loc[1, "nDiaSources"] == 3
    assert by_id.loc[2, "detection_count_from"] == "alerce" and by_id.loc[2, "nDiaSources"] == 5
    assert by_id.loc[2, "firstDiaSourceMjdTai"] == 61349.0
    assert by_id.loc[2, "lastDiaSourceMjdTai"] == 61352.0
    assert stats["kept_on_lasair_count"] == 1 and stats["kept_on_alerce_count"] == 1
    assert stats["set_a"] == 2


def test_a_cut_off_lasair_answer_is_an_error_not_a_short_set_a(cfg: PipelineConfig) -> None:
    with pytest.raises(SourceUnavailableError, match="cut off"):
        fetch_candidates_recounted(
            cfg, source=FakeLasair(rows({1: 3}), truncated=True), alerce=FakeAlerce({})
        )


def test_the_lasair_question_changes_only_in_the_count(cfg: PipelineConfig) -> None:
    source = LasairRestSource(cfg)
    usual = source.build_conditions(start_mjd=61340.0, end_mjd=61360.0)
    wide = source.build_conditions(start_mjd=61340.0, end_mjd=61360.0, n_dia_sources_min=1)
    n_min = cfg.sherlock_filter.n_dia_sources_min
    assert f"objects.nDiaSources >= {n_min}" in usual
    assert wide == usual.replace(f"objects.nDiaSources >= {n_min}", "objects.nDiaSources >= 1")


def test_the_recount_is_off_unless_asked_for(cfg: PipelineConfig) -> None:
    assert cfg.sherlock_filter.detection_count_from == "pittgoogle"
