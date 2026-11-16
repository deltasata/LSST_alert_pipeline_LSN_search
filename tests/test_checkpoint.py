"""Checkpoints: a finished night is not redone, an unfinished one is not read."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from lenssn import checkpoint


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diaObjectId": [1, 2, 3],
            "ra": [10.0, 10.1, 10.2],
            "dec": [-5.0, -5.1, -5.2],
        }
    )


def test_partition_dir_is_hive_style(tmp_path: Path) -> None:
    """Partition directories are named ``night=<date>``."""
    assert checkpoint.partition_dir(tmp_path, "2026-07-31").name == "night=2026-07-31"


def test_malformed_night_is_rejected() -> None:
    """A bad night string would create a new partition instead of resuming one."""
    with pytest.raises(ValueError, match="does not match format"):
        checkpoint.night_str("31-07-2026")


def test_write_then_read_round_trip(tmp_path: Path, frame: pd.DataFrame) -> None:
    checkpoint.write_night(frame, tmp_path, "2026-07-31")
    back = checkpoint.read_night(tmp_path, "2026-07-31")
    pd.testing.assert_frame_equal(back, frame)


def test_incomplete_partition_is_not_readable(tmp_path: Path, frame: pd.DataFrame) -> None:
    """Parquet files without the _SUCCESS marker are an interrupted run, not data."""
    part_dir = checkpoint.partition_dir(tmp_path, "2026-07-31")
    checkpoint.write_part(frame, part_dir)
    assert not checkpoint.is_complete(part_dir)
    with pytest.raises(FileNotFoundError, match="not a completed partition"):
        checkpoint.read_night(tmp_path, "2026-07-31")


def test_rerun_is_a_no_op(tmp_path: Path, frame: pd.DataFrame) -> None:
    """Re-running a completed night does nothing without --force."""
    first = checkpoint.write_night(frame, tmp_path, "2026-07-31")
    assert first is not None
    second = checkpoint.write_night(frame, tmp_path, "2026-07-31")
    assert second is None
    assert len(checkpoint.part_paths(first)) == 1


def test_force_replaces_the_night_rather_than_appending(
    tmp_path: Path, frame: pd.DataFrame
) -> None:
    """--force rebuilds the night; it does not add another copy of it."""
    part_dir = checkpoint.partition_dir(tmp_path, "2026-07-31")
    checkpoint.write_night(frame, tmp_path, "2026-07-31")
    rebuilt = frame.assign(ra=frame["ra"] + 1.0)
    checkpoint.write_night(rebuilt, tmp_path, "2026-07-31", force=True)

    assert len(checkpoint.part_paths(part_dir)) == 1
    back = checkpoint.read_night(tmp_path, "2026-07-31")
    assert len(back) == len(frame)
    pd.testing.assert_frame_equal(back, rebuilt)
    assert checkpoint.read_marker(part_dir)["rows"] == len(rebuilt)


def test_force_clears_parts_left_by_an_interrupted_run(tmp_path: Path, frame: pd.DataFrame) -> None:
    """Parts left by an interrupted run are removed before the night is written."""
    part_dir = checkpoint.partition_dir(tmp_path, "2026-07-31")
    checkpoint.write_part(frame, part_dir, index=0)
    checkpoint.write_part(frame, part_dir, index=1)
    assert not checkpoint.is_complete(part_dir)

    checkpoint.write_night(frame, tmp_path, "2026-07-31")
    assert len(checkpoint.part_paths(part_dir)) == 1
    assert len(checkpoint.read_night(tmp_path, "2026-07-31")) == len(frame)


def test_marker_row_count_matches_what_is_on_disk(tmp_path: Path, frame: pd.DataFrame) -> None:
    """The marker's row count equals the rows on disk after repeated --force runs."""
    part_dir = checkpoint.partition_dir(tmp_path, "2026-07-31")
    for _ in range(3):
        checkpoint.write_night(frame, tmp_path, "2026-07-31", force=True)
    marker = checkpoint.read_marker(part_dir)
    assert marker["rows"] == len(checkpoint.read_night(tmp_path, "2026-07-31"))
    assert marker["n_parts"] == len(checkpoint.part_paths(part_dir)) == 1


def test_clear_partition_removes_marker_before_parts(tmp_path: Path, frame: pd.DataFrame) -> None:
    """The marker goes first, so a half-cleared partition reads as unfinished."""
    part_dir = checkpoint.partition_dir(tmp_path, "2026-07-31")
    checkpoint.write_night(frame, tmp_path, "2026-07-31")
    assert checkpoint.clear_partition(part_dir) == 1
    assert not checkpoint.is_complete(part_dir)
    assert checkpoint.part_paths(part_dir) == []


def test_clear_partition_on_a_missing_directory_is_harmless(tmp_path: Path) -> None:
    assert checkpoint.clear_partition(tmp_path / "night=2026-07-31") == 0


def test_should_skip_respects_force(tmp_path: Path, frame: pd.DataFrame) -> None:
    part_dir = checkpoint.partition_dir(tmp_path, "2026-07-31")
    assert not checkpoint.should_skip(part_dir)
    checkpoint.write_night(frame, tmp_path, "2026-07-31")
    assert checkpoint.should_skip(part_dir)
    assert not checkpoint.should_skip(part_dir, force=True)


def test_marker_records_provenance(tmp_path: Path, frame: pd.DataFrame) -> None:
    checkpoint.write_night(frame, tmp_path, "2026-07-31", source="unit-test")
    marker = checkpoint.read_marker(checkpoint.partition_dir(tmp_path, "2026-07-31"))
    assert marker["rows"] == 3
    assert marker["night"] == "2026-07-31"
    assert marker["source"] == "unit-test"
    assert marker["n_parts"] == 1
    assert marker["completed_utc"].endswith("Z")


def test_no_temp_files_left_behind(tmp_path: Path, frame: pd.DataFrame) -> None:
    part_dir = checkpoint.partition_dir(tmp_path, "2026-07-31")
    checkpoint.write_night(frame, tmp_path, "2026-07-31")
    assert not list(part_dir.glob(".*tmp"))


def test_next_part_index_increments(tmp_path: Path, frame: pd.DataFrame) -> None:
    part_dir = checkpoint.partition_dir(tmp_path, "2026-07-31")
    assert checkpoint.next_part_index(part_dir) == 0
    checkpoint.write_part(frame, part_dir, index=0)
    assert checkpoint.next_part_index(part_dir) == 1
    checkpoint.write_part(frame, part_dir, index=7)
    assert checkpoint.next_part_index(part_dir) == 8


def test_completed_nights_lists_only_finished_ones(tmp_path: Path, frame: pd.DataFrame) -> None:
    checkpoint.write_night(frame, tmp_path, "2026-07-30")
    checkpoint.write_part(frame, checkpoint.partition_dir(tmp_path, "2026-07-31"))
    checkpoint.write_night(frame, tmp_path, "2026-08-01")
    assert list(checkpoint.completed_nights(tmp_path)) == ["2026-07-30", "2026-08-01"]


def test_completed_nights_on_missing_root_is_empty(tmp_path: Path) -> None:
    assert list(checkpoint.completed_nights(tmp_path / "absent")) == []
