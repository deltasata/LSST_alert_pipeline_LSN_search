"""The companion-pool interface shared by all brokers.

The pool is the unfiltered set of objects near a candidate, each with a
position and an activity interval. Each module in this package implements the
interface for one broker and declares what it can do in
:class:`PoolCapabilities`; callers branch on those capabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    pass

#: Columns every provider returns, under the LSST alert field names.
POOL_COLUMNS = [
    "diaObjectId",
    "ra",
    "dec",
    "firstDiaSourceMjdTai",
    "lastDiaSourceMjdTai",
    "nDiaSources",
]


class PoolError(RuntimeError):
    """A provider could not satisfy the request."""


class PoolUnavailableError(PoolError):
    """The provider is not usable right now (no credentials, no data, down).

    ``status`` carries the HTTP status when there is one, so a caller can tell
    a transient server fault (5xx) from the broker having nothing (4xx).
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def transient(self) -> bool:
        """True when a later retry could succeed."""
        return self.status is None or self.status >= 500


class PoolUnsupportedError(PoolError):
    """The provider cannot do this kind of query; it is not emulated."""


@dataclass(frozen=True)
class PoolCapabilities:
    """What a provider can do. Callers branch on this, not on the name."""

    #: Can return every object in a time window, over the whole sky.
    bulk_window: bool
    #: Can return objects near a sky position.
    cone: bool
    #: Can return science/template/difference postage stamps.
    cutouts: bool = False
    #: True if returned frames carry the true first/last detection times.
    #: False means both collapse to a single epoch and have to be rebuilt
    #: before the temporal criterion is applied.
    intervals_complete: bool = True
    #: Rows per call, if capped.
    max_rows_per_call: int | None = None
    #: Calls per hour, if capped.
    max_calls_per_hour: int | None = None
    #: Largest cone the provider serves, if capped.
    max_cone_radius_arcsec: float | None = None
    #: True if queries cost money.
    metered: bool = False
    #: True if the provider carries real (not simulated) survey data.
    has_real_data: bool = False
    #: True if the provider's position of an object is not the one Rubin sends with
    #: its alerts (that of its first or latest alert, or an own mean): Method 1 then
    #: compares the mean positions of the objects' alerts.
    mean_positions: bool = False

    @property
    def safe_for_per_candidate_loop(self) -> bool:
        """Whether the call budget allows one cone search per candidate."""
        return self.cone and (self.max_calls_per_hour is None or self.max_calls_per_hour >= 1000)


@dataclass(frozen=True)
class CutoutSet:
    """The three stamps of one alert, as 2-D arrays; a missing one is None."""

    dia_source_id: int
    science: Any = None
    template: Any = None
    difference: Any = None
    source: str = ""

    @property
    def complete(self) -> bool:
        return all(p is not None for p in (self.science, self.template, self.difference))

    @property
    def shape(self) -> tuple[int, ...] | None:
        for plane in (self.science, self.template, self.difference):
            if plane is not None:
                return tuple(plane.shape)
        return None


@dataclass(frozen=True)
class PoolStatus:
    """Result of a liveness check."""

    name: str
    available: bool
    detail: str
    n_alerts: int | None = None
    first_night: str | None = None
    last_night: str | None = None
    schema_version: str | None = None


@runtime_checkable
class PoolSource(Protocol):
    """A source of unfiltered companion objects."""

    name: str
    capabilities: PoolCapabilities

    def status(self) -> PoolStatus:
        """Liveness and coverage. Must not raise."""
        ...

    def fetch_cone(
        self,
        ra: float,
        dec: float,
        radius_arcsec: float,
        *,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Objects within ``radius_arcsec`` of a position, as POOL_COLUMNS."""
        ...

    def fetch_window(
        self,
        *,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Every object active in a time window. May raise PoolUnsupportedError."""
        ...

    def fetch_cutouts(self, dia_source_id: int) -> CutoutSet:
        """Science/template/difference stamps. May raise PoolUnsupportedError."""
        ...


def empty_pool() -> pd.DataFrame:
    """An empty pool with the right columns and types."""
    frame = pd.DataFrame({name: pd.Series(dtype="float64") for name in POOL_COLUMNS})
    return frame.astype({"diaObjectId": "int64", "nDiaSources": "int64"})


def normalise(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    """Coerce a provider's frame to POOL_COLUMNS; raise if a column is missing."""
    if frame.empty:
        return empty_pool()

    missing = [c for c in POOL_COLUMNS if c not in frame.columns]
    if missing:
        raise PoolError(
            f"pool source {source!r} returned columns {sorted(frame.columns)} "
            f"but is missing {missing}; it does not satisfy the pool contract"
        )

    out = frame[POOL_COLUMNS].copy()
    out["diaObjectId"] = out["diaObjectId"].astype("int64")
    out["nDiaSources"] = out["nDiaSources"].fillna(0).astype("int64")
    for column in ("ra", "dec", "firstDiaSourceMjdTai", "lastDiaSourceMjdTai"):
        out[column] = pd.to_numeric(out[column], errors="coerce")

    # An object with no position or no interval cannot take part in the
    # search; it is dropped here and the number dropped is logged.
    before = len(out)
    out = out.dropna(subset=["ra", "dec", "firstDiaSourceMjdTai", "lastDiaSourceMjdTai"])
    out = out.drop_duplicates(subset="diaObjectId")
    if len(out) < before:
        from lenssn.logging_utils import get_logger

        get_logger("pools").info(
            "%s: dropped %d of %d rows lacking position/interval or duplicated",
            source,
            before - len(out),
            before,
        )
    return out.reset_index(drop=True)
