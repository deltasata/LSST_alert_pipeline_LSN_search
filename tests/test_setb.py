"""Set B assembly: matched objects (X), unmatched Set A objects (Y), companions.

X includes companions that are not in Set A.
"""

from __future__ import annotations

import pandas as pd
import pytest

from lenssn import bulk, setb
from lenssn.config import PipelineConfig, load_config
from lenssn.setb import SETB_COLUMNS, TAG_MATCHED, TAG_STANDALONE


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


def _objects(ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diaObjectId": ids,
            "ra": [10.0 + i * 0.001 for i in range(len(ids))],
            "dec": [-5.0 for _ in ids],
            "firstDiaSourceMjdTai": [60000.0 for _ in ids],
            "lastDiaSourceMjdTai": [60010.0 for _ in ids],
            "nDiaSources": [4 for _ in ids],
        }
    )


def _pairs(rows: list[tuple[int, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "object_id_1": [a for a, _ in rows],
            "object_id_2": [b for _, b in rows],
            "separation_arcsec": [3.0 for _ in rows],
            "time_gap_days": [10.0 for _ in rows],
        }
    )


# --------------------------------------------------------------------------
# companions outside Set A
# --------------------------------------------------------------------------


def test_x_includes_companions_that_were_never_candidates() -> None:
    """Object 2 is not in Set A but is the companion of 1: it is in Set B, tagged X."""
    candidates = _objects([1])
    pool = _objects([1, 2])
    result = setb.assemble(candidates, _pairs([(1, 2)]), pool)

    assert set(result["diaObjectId"]) == {1, 2}
    by_id = result.set_index("diaObjectId")
    assert by_id.loc[2, "set_tag"] == TAG_MATCHED
    assert by_id.loc[2, "in_set_a"] is False or not by_id.loc[2, "in_set_a"]
    assert by_id.loc[1, "in_set_a"]


def test_set_b_is_larger_than_set_a_when_companions_are_found() -> None:
    candidates = _objects([1, 2])
    pool = _objects([1, 2, 3, 4])
    result = setb.assemble(candidates, _pairs([(1, 3), (2, 4)]), pool)
    assert len(result) == 4 > len(candidates)


def test_unmatched_candidates_are_tagged_standalone_and_kept() -> None:
    """Unmatched Set A objects stay in Set B, tagged Y."""
    candidates = _objects([1, 2, 3])
    result = setb.assemble(candidates, _pairs([(1, 2)]), candidates)
    by_id = result.set_index("diaObjectId")
    assert by_id.loc[3, "set_tag"] == TAG_STANDALONE
    assert by_id.loc[1, "set_tag"] == TAG_MATCHED
    assert len(result) == 3


def test_b_is_never_smaller_than_a() -> None:
    candidates = _objects([1, 2, 3, 4, 5])
    result = setb.assemble(candidates, _pairs([]), candidates)
    assert len(result) == len(candidates)
    assert (result["set_tag"] == TAG_STANDALONE).all()


# --------------------------------------------------------------------------
# companion bookkeeping
# --------------------------------------------------------------------------


def test_companions_are_recorded_symmetrically() -> None:
    result = setb.assemble(_objects([1, 2]), _pairs([(1, 2)]), _objects([1, 2]))
    by_id = result.set_index("diaObjectId")
    assert by_id.loc[1, "companion_ids"] == "2"
    assert by_id.loc[2, "companion_ids"] == "1"
    assert by_id.loc[1, "n_companions"] == 1


def test_multiple_companions_are_all_listed() -> None:
    pool = _objects([1, 2, 3, 4])
    result = setb.assemble(_objects([1]), _pairs([(1, 2), (1, 3), (1, 4)]), pool)
    by_id = result.set_index("diaObjectId")
    assert by_id.loc[1, "n_companions"] == 3
    assert by_id.loc[1, "companion_ids"] == "2,3,4"


def test_min_separation_and_gap_are_recorded() -> None:
    pool = _objects([1, 2, 3])
    pairs = _pairs([(1, 2), (1, 3)])
    pairs.loc[0, "separation_arcsec"] = 8.0
    pairs.loc[1, "separation_arcsec"] = 2.0
    pairs.loc[0, "time_gap_days"] = 50.0
    pairs.loc[1, "time_gap_days"] = 5.0
    result = setb.assemble(_objects([1]), pairs, pool).set_index("diaObjectId")
    assert result.loc[1, "min_separation_arcsec"] == pytest.approx(2.0)
    assert result.loc[1, "min_time_gap_days"] == pytest.approx(5.0)


def test_standalone_objects_have_no_companion_fields() -> None:
    result = setb.assemble(_objects([1]), _pairs([]), _objects([1])).set_index("diaObjectId")
    assert result.loc[1, "n_companions"] == 0
    assert result.loc[1, "companion_ids"] == ""
    assert pd.isna(result.loc[1, "min_separation_arcsec"])


# --------------------------------------------------------------------------
# geometry and provenance
# --------------------------------------------------------------------------


def test_companion_geometry_comes_from_the_pool() -> None:
    """A companion outside Set A takes its position from the pool."""
    pool = _objects([1, 2])
    pool.loc[1, "ra"] = 42.5
    result = setb.assemble(_objects([1]), _pairs([(1, 2)]), pool).set_index("diaObjectId")
    assert result.loc[2, "ra"] == pytest.approx(42.5)


def test_sherlock_class_is_carried_for_set_a_members() -> None:
    candidates = _objects([1])
    candidates["sherlock_classification"] = ["SN"]
    result = setb.assemble(candidates, _pairs([]), candidates).set_index("diaObjectId")
    assert result.loc[1, "sherlock_classification"] == "SN"


def test_output_schema_is_stable() -> None:
    result = setb.assemble(_objects([1]), _pairs([]), _objects([1]))
    assert list(result.columns) == SETB_COLUMNS


def test_empty_candidates_give_empty_set_b() -> None:
    result = setb.assemble(_objects([]).iloc[:0], _pairs([]))
    assert result.empty
    assert list(result.columns) == SETB_COLUMNS


def test_duplicate_pairs_do_not_duplicate_objects() -> None:
    result = setb.assemble(_objects([1, 2]), _pairs([(1, 2), (1, 2)]), _objects([1, 2]))
    assert len(result) == 2


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------


def test_summary_counts_x_y_and_pool_only() -> None:
    candidates = _objects([1, 2])
    pool = _objects([1, 2, 3])
    stats = setb.summary(setb.assemble(candidates, _pairs([(1, 3)]), pool))
    assert stats["n_total"] == 3
    assert stats["n_matched_X"] == 2  # objects 1 and 3
    assert stats["n_standalone_Y"] == 1  # object 2
    assert stats["n_from_set_a"] == 2
    assert stats["n_pool_only_companions"] == 1


def test_summary_on_empty() -> None:
    assert setb.summary(setb.assemble(_objects([]).iloc[:0], _pairs([])))["n_total"] == 0


# --------------------------------------------------------------------------
# bulk download: stamp files and resuming
# --------------------------------------------------------------------------


def test_cutout_file_is_written_and_readable(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The stamp file lands at its final path and no temporary file is left.

    np.savez_compressed appends '.npz' to a path that lacks it.
    """
    import numpy as np

    from lenssn import bulk
    from lenssn.pools.base import CutoutSet

    class _Src:
        name = "fake"

        def fetch_cutouts(self, dia_source_id: int) -> CutoutSet:
            plane = np.arange(9, dtype=float).reshape(3, 3)
            return CutoutSet(dia_source_id, plane, plane, plane, source="fake")

    frame = pd.DataFrame({"diaObjectId": [7]})
    photometry = pd.DataFrame(
        {"diaObjectId": [7], "diaSourceId": [77], "midpointMjdTai": [60000.0]}
    )
    stats = bulk.download_cutouts(frame, _Src(), photometry, out_dir=tmp_path, progress=False)
    assert stats["written"] == 1 and stats["failed"] == 0

    path = bulk.cutout_path(tmp_path, 7, 77)
    assert path.is_file()
    assert not list(tmp_path.rglob("*.tmp*")), "temp files must not survive"
    with np.load(path) as data:
        assert data["science"].shape == (3, 3)
        assert int(data["diaSourceId"]) == 77


def test_cutout_download_is_resume_safe(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A re-run fetches only what is missing."""
    import numpy as np

    from lenssn import bulk
    from lenssn.pools.base import CutoutSet

    calls = {"n": 0}

    class _Src:
        name = "fake"

        def fetch_cutouts(self, dia_source_id: int) -> CutoutSet:
            calls["n"] += 1
            plane = np.zeros((2, 2))
            return CutoutSet(dia_source_id, plane, plane, plane, source="fake")

    frame = pd.DataFrame({"diaObjectId": [1, 2]})
    photometry = pd.DataFrame(
        {
            "diaObjectId": [1, 2],
            "diaSourceId": [11, 22],
            "midpointMjdTai": [60000.0, 60001.0],
        }
    )
    first = bulk.download_cutouts(frame, _Src(), photometry, out_dir=tmp_path, progress=False)
    assert first["written"] == 2 and calls["n"] == 2

    second = bulk.download_cutouts(frame, _Src(), photometry, out_dir=tmp_path, progress=False)
    assert second["skipped"] == 2 and second["written"] == 0
    assert calls["n"] == 2, "no refetch on the second run"


def test_missing_plane_is_not_written_as_zeros(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from lenssn import bulk
    from lenssn.pools.base import CutoutSet

    class _Src:
        name = "fake"

        def fetch_cutouts(self, dia_source_id: int) -> CutoutSet:
            return CutoutSet(dia_source_id, None, None, None, source="fake")

    frame = pd.DataFrame({"diaObjectId": [1]})
    photometry = pd.DataFrame(
        {"diaObjectId": [1], "diaSourceId": [11], "midpointMjdTai": [60000.0]}
    )
    stats = bulk.download_cutouts(frame, _Src(), photometry, out_dir=tmp_path, progress=False)
    assert stats["written"] == 0 and stats["failed"] == 1


def test_plan_bulk_route_reports_both_options(cfg: PipelineConfig) -> None:
    """The plan covers both products and both routes."""
    frame = pd.DataFrame({"diaObjectId": range(10), "nDiaSources": [3] * 10})
    plan = bulk.plan_bulk_route(frame, config=cfg)
    assert plan["n_objects"] == 10 and plan["n_detections_estimate"] == 30
    assert set(plan["lightcurves"]) == {"fink", "pittgoogle"}
    assert set(plan["full"]) == {"fink", "pittgoogle"}
    assert plan["full"]["fink"]["calls"] == 31
    assert "Service Usage Consumer" in plan["full"]["pittgoogle"]["needs"]
