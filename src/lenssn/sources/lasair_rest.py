"""Part A: Set A from Lasair's REST API.

Sherlock-filtered objects whose first detection falls inside a configurable
time window. Lasair allows 10,000 rows per call and 100 calls per hour; the
result set is paged with ``offset``, so a window takes a few calls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from lenssn.logging_utils import get_logger
from lenssn.sources.base import (
    SourceCapabilities,
    SourceStatus,
    SourceUnavailableError,
    empty_candidates,
    normalise,
)

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("sources.lasair_rest")

#: Lasair column -> common candidate column.
COLUMN_MAP = {
    "diaObjectId": "diaObjectId",
    "objectId": "diaObjectId",
    "ra": "ra",
    "decl": "dec",
    "dec": "dec",
    "firstDiaSourceMjdTai": "firstDiaSourceMjdTai",
    "lastDiaSourceMjdTai": "lastDiaSourceMjdTai",
    "nDiaSources": "nDiaSources",
    "classification": "sherlock_classification",
    "separationArcsec": "host_sep_arcsec",
    "tns_name": "tns_name",
    "glat": "glat",
}

#: Columns requested from Lasair.
SELECTED = (
    "objects.diaObjectId, objects.ra, objects.decl, "
    "objects.firstDiaSourceMjdTai, objects.lastDiaSourceMjdTai, "
    "objects.nDiaSources, objects.glat, objects.tns_name, "
    "sherlock_classifications.classification, "
    "sherlock_classifications.separationArcsec"
)
#: ``tns_name`` lives on ``objects``; there is no ``crossmatch_tns`` table.
TABLES = "objects, sherlock_classifications"


class LasairRestSource:
    """Candidate objects from a Lasair REST query over a time window."""

    name = "lasair_rest"

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        limits = config.lasair.api_limits
        self.capabilities = SourceCapabilities(
            historical_window=True,
            live_stream=False,
            max_rows_per_query=limits.max_rows_per_query,
            max_calls_per_hour=limits.max_calls_per_hour,
            retention_days=None,
            needs_consumer_process=False,
        )
        self._client: Any = None
        self.calls_used = 0

    def _lasair(self) -> Any:
        if self._client is None:
            from lasair import lasair_client

            from lenssn.config import get_secrets

            self._client = lasair_client(
                get_secrets().require_lasair_token(),
                endpoint=self.config.lasair.api_endpoint.rstrip("/"),
            )
        return self._client

    def status(self) -> SourceStatus:
        from lenssn.config import get_secrets

        if not get_secrets().has_lasair_token:
            return SourceStatus(
                self.name,
                False,
                "LASAIR_TOKEN is not set; add it to .env (no saved filter needed "
                "for this route -- that is only required for Kafka)",
            )
        try:
            rows = self._lasair().query(
                selected="objects.diaObjectId", tables="objects", conditions="", limit=1
            )
            self.calls_used += 1
        except Exception as exc:
            return SourceStatus(self.name, False, f"{type(exc).__name__}: {str(exc)[:120]}")
        return SourceStatus(
            self.name,
            True,
            f"Lasair REST reachable ({self.capabilities.max_rows_per_query:,} rows/query, "
            f"{self.capabilities.max_calls_per_hour} calls/hour)",
            n_available=len(rows) if rows else 0,
        )

    def probe_schema(self) -> dict[str, Any]:
        """Compare the columns of Lasair's ``objects`` table with ``COLUMN_MAP``.

        Uses one call.
        """
        try:
            rows = self._lasair().query(selected="*", tables="objects", conditions="", limit=1)
            self.calls_used += 1
        except Exception as exc:
            raise SourceUnavailableError(f"schema probe failed: {exc}") from exc
        columns = sorted(rows[0]) if rows else []
        return {
            "columns": columns,
            "mapped": {k: v for k, v in COLUMN_MAP.items() if k in columns},
            "unmapped": [c for c in columns if c not in COLUMN_MAP],
            "missing_expected": [k for k in COLUMN_MAP if k not in columns],
        }

    def default_window_mjd(self, now_mjd: float | None = None) -> tuple[float, float]:
        """Return the Set A window ``[now - first_detection_within_days, now]`` in MJD."""
        from astropy.time import Time

        now = Time.now().mjd if now_mjd is None else now_mjd
        return now - self.config.sherlock_filter.first_detection_within_days, now

    def build_conditions(
        self,
        *,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        n_dia_sources_min: int | None = None,
    ) -> str:
        """Return the Sherlock filter as a SQL WHERE clause.

        Thresholds come from ``sherlock_filter`` in the config. ``start_mjd``
        and ``end_mjd`` bound the first detection (``firstDiaSourceMjdTai``),
        not the last. ``n_dia_sources_min`` overrides the configured minimum
        number of detections.
        """
        veto = self.config.sherlock_filter
        n_min = veto.n_dia_sources_min if n_dia_sources_min is None else n_dia_sources_min
        clauses = [
            f"ABS(objects.glat) > {veto.glat_abs_min}",
            f"objects.nDiaSources >= {n_min}",
        ]
        if veto.require_tns_null:
            clauses.append("objects.tns_name IS NULL")
        if veto.exclude_classifications:
            excluded = ", ".join(f"'{c}'" for c in veto.exclude_classifications)
            # NOT IN alone would also drop rows with no class; those are kept.
            clauses.append(
                f"(sherlock_classifications.classification IS NULL OR "
                f"sherlock_classifications.classification NOT IN ({excluded}))"
            )
        clauses.append(
            f"(sherlock_classifications.separationArcsec IS NULL OR "
            f"(sherlock_classifications.separationArcsec BETWEEN "
            f"{veto.host_sep_arcsec_min} AND {veto.host_sep_arcsec_max}))"
        )
        if start_mjd is not None:
            clauses.append(f"objects.firstDiaSourceMjdTai >= {start_mjd}")
        if end_mjd is not None:
            clauses.append(f"objects.firstDiaSourceMjdTai <= {end_mjd}")
        return " AND ".join(clauses)

    def fetch_candidates(
        self,
        *,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        limit: int | None = None,
        window: bool = True,
        n_dia_sources_min: int | None = None,
        call_limit: int | None = None,
    ) -> pd.DataFrame:
        """Return Set A: the Sherlock-filtered objects first seen inside the window.

        The result set is paged with ``offset``, in at most ``call_limit`` calls
        (default ``notebook_call_hard_stop``). If rows remain after the last
        call, ``self.truncated`` is set and an error is logged.

        Args:
            start_mjd, end_mjd: bounds on first detection. With ``start_mjd``
                None and ``window`` True, the configured window is applied;
                ``window=False`` queries all dates.
            limit: maximum number of rows to return.
            n_dia_sources_min: overrides the configured minimum detection count.
        """
        limits = self.config.lasair.api_limits
        if start_mjd is None and window:
            start_mjd, _ = self.default_window_mjd()
        # The page size is the server's per-call limit; offset pages past it.
        page = min(limits.max_rows_per_call, limits.max_rows_per_query)
        max_calls = call_limit or limits.notebook_call_hard_stop
        ceiling = limit or max_calls * page
        self.truncated = False
        conditions = self.build_conditions(
            start_mjd=start_mjd, end_mjd=end_mjd, n_dia_sources_min=n_dia_sources_min
        )
        logger.info(
            "lasair: paging up to %d rows (%d calls x %d) with conditions: %s",
            ceiling,
            max_calls,
            page,
            conditions,
        )

        lasair_client = self._lasair()
        collected: list[dict[str, Any]] = []
        for call in range(max_calls):
            offset = call * page
            if offset >= ceiling:
                break
            try:
                rows = lasair_client.query(
                    selected=SELECTED,
                    tables=TABLES,
                    conditions=conditions,
                    limit=min(page, ceiling - offset),
                    offset=offset,
                )
                self.calls_used += 1
            except Exception as exc:
                raise SourceUnavailableError(
                    f"lasair query failed at offset {offset}: {exc}"
                ) from exc
            if not rows:
                break
            collected.extend(rows)
            if len(rows) < page:
                break  # last page
        else:
            # The call budget ran out with rows still coming: the set is incomplete.
            self.truncated = True
            logger.error(
                "hit the %d-call hard stop with %d rows and more available -- the "
                "saved filter is too loose for the REST route. Tighten it, shorten "
                "the window, or switch to alerts.source: lasair_kafka.",
                max_calls,
                len(collected),
            )

        if not collected:
            return empty_candidates()
        frame = pd.DataFrame(collected).rename(columns=COLUMN_MAP)
        logger.info("lasair: %d candidates in %d call(s)", len(frame), self.calls_used)
        frame = normalise(frame, source=self.name)
        if start_mjd is not None:
            # Part A's window [T1, T2], which Part B's companion window starts from.
            from lenssn.associate import WINDOW_END, WINDOW_START

            frame[WINDOW_START] = float(start_mjd)
            frame[WINDOW_END] = float(
                end_mjd if end_mjd is not None else self.default_window_mjd()[1]
            )
        return frame


def build(config: PipelineConfig, **_: Any) -> LasairRestSource:
    return LasairRestSource(config)
