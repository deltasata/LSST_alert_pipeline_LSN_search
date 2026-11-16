"""Structured logging: one JSON line per stage run.

Each stage records night, rows in, rows out, bytes scanned and wall time,
on failure as well as on success.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_LOGGER_NAME = "lenssn"


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Send human-readable logs to stderr."""
    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(_LOGGER_NAME if name is None else f"{_LOGGER_NAME}.{name}")


@dataclass
class StageRecord:
    """Record of one stage run; the stage updates the counters as it works."""

    stage: str
    night: str | None = None
    rows_in: int = 0
    rows_out: int = 0
    bytes_scanned: int = 0
    api_calls: int = 0
    status: str = "running"
    error: str | None = None
    wall_time_s: float = 0.0
    started_utc: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


@contextmanager
def stage_run(
    stage: str,
    *,
    run_log: Path,
    night: str | None = None,
    logger: logging.Logger | None = None,
    **extra: Any,
) -> Iterator[StageRecord]:
    """Wrap a stage and append one JSON line to ``run_log``, on success or failure."""
    log = logger or get_logger(stage)
    record = StageRecord(
        stage=stage,
        night=night,
        started_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        extra=dict(extra),
    )
    started = time.perf_counter()
    log.info("stage %s starting (night=%s)", stage, night)
    try:
        yield record
    except Exception as exc:
        record.status = "failed"
        record.error = f"{type(exc).__name__}: {exc}"
        raise
    else:
        if record.status == "running":
            record.status = "ok"
    finally:
        record.wall_time_s = round(time.perf_counter() - started, 3)
        _append_jsonl(run_log, record.to_json())
        log.info(
            "stage %s %s: rows_in=%d rows_out=%d bytes_scanned=%d wall=%.3fs",
            stage,
            record.status,
            record.rows_in,
            record.rows_out,
            record.bytes_scanned,
            record.wall_time_s,
        )


def _append_jsonl(path: Path, line: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
