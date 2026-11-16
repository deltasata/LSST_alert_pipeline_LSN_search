"""The interface of a candidate (Set A) source, and its common table layout.

A source supplies the Sherlock-filtered objects of Set A. The unfiltered
companion pool is handled separately, by :mod:`lenssn.pools`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    pass

#: Columns every candidate table carries.
CANDIDATE_COLUMNS = [
    "diaObjectId",
    "ra",
    "dec",
    "firstDiaSourceMjdTai",
    "lastDiaSourceMjdTai",
    "nDiaSources",
]

#: Optional Sherlock columns. Absent ones are filled with NA, which keeps
#: "not classified" distinct from any classification.
SHERLOCK_COLUMNS = [
    "sherlock_classification",
    "host_sep_arcsec",
    "tns_name",
    "glat",
]


class SourceError(RuntimeError):
    """An alert source could not satisfy the request."""


class SourceUnavailableError(SourceError):
    """The source is not usable now: no token, no topic, service down, data expired."""


class SourceUnsupportedError(SourceError):
    """The source cannot serve this kind of request."""


@dataclass(frozen=True)
class SourceCapabilities:
    """What a candidate source can do; callers branch on this, not on its name."""

    #: Can fetch an arbitrary past window.
    historical_window: bool
    #: Delivers alerts continuously as they are published.
    live_stream: bool
    #: Rows per query, if capped. Lasair REST: 10,000.
    max_rows_per_query: int | None = None
    #: Calls per hour, if capped. Lasair REST: 100.
    max_calls_per_hour: int | None = None
    #: How far back the source can reach, in days. None = unbounded.
    retention_days: int | None = None
    #: True if a long-lived consumer process must be running.
    needs_consumer_process: bool = False

    def can_reach(self, days_ago: float) -> bool:
        """Return whether data ``days_ago`` days old is still obtainable."""
        if self.retention_days is None:
            return self.historical_window
        return days_ago <= self.retention_days


@dataclass(frozen=True)
class SourceStatus:
    """Whether a source is usable, with a one-line reason."""

    name: str
    available: bool
    detail: str
    n_available: int | None = None
    window_hint: str | None = None


@runtime_checkable
class AlertSource(Protocol):
    """A source of Sherlock-filtered candidate objects."""

    name: str
    capabilities: SourceCapabilities

    def status(self) -> SourceStatus:
        """Report availability and coverage; must not raise."""
        ...

    def fetch_candidates(
        self,
        *,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Return the candidate objects in an MJD window, in the common layout."""
        ...


def empty_candidates() -> pd.DataFrame:
    """Return an empty candidate table with the right columns and types."""
    frame = pd.DataFrame({name: pd.Series(dtype="float64") for name in CANDIDATE_COLUMNS})
    frame = frame.astype({"diaObjectId": "int64", "nDiaSources": "int64"})
    for column in SHERLOCK_COLUMNS:
        frame[column] = pd.Series(dtype="object")
    return frame


def normalise(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    """Convert a source's table to the common candidate layout.

    Rows without a position and duplicate objects are dropped. Raises
    :class:`SourceError`, naming ``source``, if a required column is missing.
    """
    if frame.empty:
        return empty_candidates()

    missing = [c for c in CANDIDATE_COLUMNS if c not in frame.columns]
    if missing:
        raise SourceError(
            f"alert source {source!r} returned columns {sorted(frame.columns)} "
            f"but is missing {missing}; it does not satisfy the candidate contract"
        )

    out = frame.copy()
    out["diaObjectId"] = out["diaObjectId"].astype("int64")
    out["nDiaSources"] = (
        pd.to_numeric(out["nDiaSources"], errors="coerce").fillna(0).astype("int64")
    )
    for column in ("ra", "dec", "firstDiaSourceMjdTai", "lastDiaSourceMjdTai"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    for column in SHERLOCK_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA

    before = len(out)
    out = out.dropna(subset=["ra", "dec"]).drop_duplicates(subset="diaObjectId")
    if len(out) < before:
        from lenssn.logging_utils import get_logger

        get_logger("sources").info(
            "%s: dropped %d of %d rows lacking a position or duplicated",
            source,
            before - len(out),
            before,
        )
    return out[CANDIDATE_COLUMNS + SHERLOCK_COLUMNS].reset_index(drop=True)
