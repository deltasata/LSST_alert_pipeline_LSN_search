"""Checkpointing: ``data/<stage>/night=YYYY-MM-DD/part-*.parquet``.

Re-running a stage for a night that already has output does nothing unless
forced. A partition counts as complete only once its ``_SUCCESS`` marker is
written, so half-written parts are never mistaken for a finished night.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

SUCCESS_MARKER = "_SUCCESS"
_PART_TEMPLATE = "part-{index:05d}.parquet"


def night_str(night: date | datetime | str) -> str:
    """Normalise a night to ``YYYY-MM-DD``."""
    if isinstance(night, str):
        # Raises on a malformed night, which would otherwise start a new partition.
        datetime.strptime(night, "%Y-%m-%d")
        return night
    if isinstance(night, datetime):
        return night.date().isoformat()
    return night.isoformat()


def partition_dir(stage_root: Path, night: date | datetime | str) -> Path:
    """``<stage_root>/night=YYYY-MM-DD`` (Hive-style partition directory)."""
    return Path(stage_root) / f"night={night_str(night)}"


def is_complete(part_dir: Path) -> bool:
    """True only if this partition was finished cleanly."""
    return (Path(part_dir) / SUCCESS_MARKER).is_file()


def should_skip(part_dir: Path, *, force: bool = False) -> bool:
    """True if the partition is complete and ``force`` is not set."""
    return is_complete(part_dir) and not force


def read_marker(part_dir: Path) -> dict[str, Any]:
    """Metadata recorded when the partition was completed."""
    marker = Path(part_dir) / SUCCESS_MARKER
    if not marker.is_file():
        raise FileNotFoundError(f"no {SUCCESS_MARKER} in {part_dir}")
    content = marker.read_text(encoding="utf-8").strip()
    if not content:
        return {}
    parsed: dict[str, Any] = json.loads(content)
    return parsed


def part_paths(part_dir: Path) -> list[Path]:
    return sorted(Path(part_dir).glob("part-*.parquet"))


def _fsync_dir(path: Path) -> None:
    """Sync the directory, without which an atomic rename is not yet durable."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_part(
    frame: pd.DataFrame,
    part_dir: Path,
    *,
    index: int = 0,
    compression: str = "snappy",
) -> Path:
    """Write one part file atomically. Does not mark the partition complete."""
    directory = Path(part_dir)
    directory.mkdir(parents=True, exist_ok=True)

    final = directory / _PART_TEMPLATE.format(index=index)
    tmp = directory / f".{final.name}.tmp"

    frame.to_parquet(tmp, index=False, compression=compression)
    with tmp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, final)  # atomic within a filesystem
    _fsync_dir(directory)
    return final


def next_part_index(part_dir: Path) -> int:
    """Next free part index, so a resumed batch appends rather than overwrites."""
    existing = part_paths(part_dir)
    if not existing:
        return 0
    return max(int(p.stem.split("-")[1]) for p in existing) + 1


def clear_partition(part_dir: Path) -> int:
    """Remove a partition's parts and its marker; return the number of parts removed.

    The marker is removed first, so an interrupted clear leaves a partition
    that reads as unfinished.
    """
    directory = Path(part_dir)
    if not directory.is_dir():
        return 0
    marker = directory / SUCCESS_MARKER
    marker.unlink(missing_ok=True)
    removed = 0
    for part in part_paths(directory):
        part.unlink()
        removed += 1
    # Temporary files left behind by interrupted writes.
    for leftover in directory.glob(".*.tmp"):
        leftover.unlink()
    _fsync_dir(directory)
    return removed


def mark_complete(part_dir: Path, **metadata: Any) -> Path:
    """Write ``_SUCCESS``. Call last, once every part is on disk."""
    directory = Path(part_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "completed_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "n_parts": len(part_paths(directory)),
        **metadata,
    }
    marker = directory / SUCCESS_MARKER
    tmp = directory / f".{SUCCESS_MARKER}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, marker)
    _fsync_dir(directory)
    return marker


def write_night(
    frame: pd.DataFrame,
    stage_root: Path,
    night: date | datetime | str,
    *,
    force: bool = False,
    **metadata: Any,
) -> Path | None:
    """Write a whole night in one shot and mark it complete.

    Returns the partition directory, or ``None`` if it was already complete
    and ``force`` was not set.

    The partition is always cleared first: the frame is the entire night, so
    anything already in the directory is a previous attempt at the same night.
    Stages that build a night incrementally use :func:`write_part` with
    :func:`next_part_index` and call :func:`mark_complete` themselves.
    """
    directory = partition_dir(stage_root, night)
    if should_skip(directory, force=force):
        return None
    clear_partition(directory)
    write_part(frame, directory, index=0)
    mark_complete(directory, night=night_str(night), rows=len(frame), **metadata)
    return directory


def read_night(stage_root: Path, night: date | datetime | str) -> pd.DataFrame:
    """Read one completed night back."""
    directory = partition_dir(stage_root, night)
    if not is_complete(directory):
        raise FileNotFoundError(
            f"{directory} is not a completed partition (no {SUCCESS_MARKER}). "
            f"Re-run the stage for this night."
        )
    parts = part_paths(directory)
    if not parts:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)


def completed_nights(stage_root: Path) -> Iterator[str]:
    """Every night this stage has finished, oldest first."""
    root = Path(stage_root)
    if not root.is_dir():
        return
    for directory in sorted(root.glob("night=*")):
        if is_complete(directory):
            yield directory.name.removeprefix("night=")
