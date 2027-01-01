"""Part B via Pitt-Google: one BigQuery query, three retrieval strategies.

A Set A too long for one query is cut into parts on the sky, each part is searched
against all alerts, and the answers are joined (``question_parts``).

Strategies, chosen by ``partb.pittgoogle.strategy`` or ``run(strategy=...)``;
all return the same Set B and read about the same amount of data:

``pairs`` (default)
    Both the spatial and the temporal test run inside BigQuery; only the
    surviving pairs are returned.
``cone``
    A cone search inside BigQuery returns the nearby detections; the tests run
    locally.
``pixels``
    Every detection in Set A's HEALPix pixels is returned; the tests run locally.

The archive is split into tables by date. All covering tables are read in one
query, since separate queries would miss pairs that straddle a table boundary.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import hpgeom
import numpy as np
import pandas as pd

from lenssn import associate
from lenssn.logging_utils import get_logger
from lenssn.partb.base import PartBError, PartBResult, PartBUnavailableError, check_set_a

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("partb.pittgoogle")

#: Retrieval strategies, in order of preference.
STRATEGIES: tuple[str, ...] = ("pairs", "cone", "pixels")

#: Alert table -> the publish dates it holds, ``(first, last)`` inclusive.
#: A new table appears with every alert-schema version, so the list is read
#: at run time by ``discover_table_windows``.
TableWindows = dict[str, tuple[str, str]]

#: Cache of discovered tables, per (project, dataset), for the process lifetime.
_DISCOVERED: dict[tuple[str, str], TableWindows] = {}

#: Every alert table with its first and last non-empty publish date.
#: INFORMATION_SCHEMA is metadata, so there is no partition column to filter.
TABLE_DISCOVERY_SQL = """
SELECT table_name, MIN(partition_id) AS first_day, MAX(partition_id) AS last_day
FROM `{project}.{dataset}.INFORMATION_SCHEMA.PARTITIONS`
WHERE REGEXP_CONTAINS(table_name, r'^alerts_v[0-9]+_[0-9]+$')
  AND REGEXP_CONTAINS(partition_id, r'^[0-9]{{8}}$')
  AND total_rows > 0
GROUP BY table_name
ORDER BY first_day
"""


def discover_table_windows(config: PipelineConfig, *, refresh: bool = False) -> TableWindows:
    """Return the alert tables Pitt-Google holds and the dates each covers.

    Raises :class:`PartBError` if none is found; there is no fallback list.
    """
    from lenssn import bq

    key = (config.bigquery.source_project, config.bigquery.dataset)
    if key in _DISCOVERED and not refresh:
        return _DISCOVERED[key]
    frame = bq.run_query(
        TABLE_DISCOVERY_SQL.format(project=key[0], dataset=key[1]),
        config=config,
        require_partition_filter=False,
        label="partb:discover-tables",
    )
    if frame.empty:
        raise PartBError(f"no alert tables with data found in {key[0]}.{key[1]}")

    def iso(day: str) -> str:
        return f"{day[:4]}-{day[4:6]}-{day[6:]}"

    windows = {
        str(row.table_name): (iso(str(row.first_day)), iso(str(row.last_day)))
        for row in frame.itertuples()
    }
    logger.info(
        "pittgoogle alert tables: %s",
        ", ".join(f"{name} {first}..{last}" for name, (first, last) in windows.items()),
    )
    _DISCOVERED[key] = windows
    return windows


#: Table size in GiB per million rows; it differs by ~20x between schema versions.
TABLE_GIB_PER_MROW: dict[str, float] = {
    "alerts_v10_0": 36.3,
    "alerts_v11_0": 4.6,
    "alerts_v11_1": 1.7,
}

#: Metres per arcsecond on BigQuery's sphere of radius 6371.010 km.
METRES_PER_ARCSEC = 6371010.0 * np.pi / (180.0 * 3600.0)

#: Data read per alert row by the detection query; the total is linear in rows.
BYTES_PER_ALERT_ROW = 65.9
GIB_PER_MILLION_ALERTS = 1.011 / 16.467611  # = 0.0614


#: BigQuery refuses a request longer than 10 MB (measured: 10.45 MB taken, 10.50 MB
#: refused). Its length is set by the lists sent, in bytes per entry (measured: 107 per
#: object with positions and dates, 33 per object number, 22 per pixel).
REQUEST_BYTES_MAX = 9_500_000
BYTES_PER_OBJECT = 112
BYTES_PER_OBJECT_ID = 35
BYTES_PER_PIXEL = 23

#: Parts of one Set A asked at the same time.
PARTS_AT_ONCE = 4


def table_for_window(start_iso: str, end_iso: str, windows: TableWindows) -> list[str]:
    """Return the alert tables whose dates overlap ``[start, end]``.

    ``windows`` comes from ``discover_table_windows``. Raises
    :class:`PartBError` if no table overlaps.
    """
    hits = [
        name
        for name, (first, last) in sorted(windows.items())
        if not (end_iso < first or start_iso > last)
    ]
    if not hits:
        raise PartBError(
            f"no Pitt-Google alert table covers {start_iso}..{end_iso}. "
            f"Coverage is {', '.join(f'{k}: {v[0]}..{v[1]}' for k, v in windows.items())}."
        )
    return hits


def _mjd_to_iso(mjd: float) -> str:
    from datetime import date, timedelta

    return (date(1858, 11, 17) + timedelta(days=int(mjd))).isoformat()


def search_pixels(set_a: pd.DataFrame, config: PipelineConfig) -> np.ndarray:
    """Return the HEALPix pixels that can hold a companion of a Set A object.

    Each object's own pixel plus its neighbours, deduplicated. ``hpgeom`` marks
    a missing neighbour (some pixels have only 7) with -1, which is dropped.
    """
    from lenssn.stage3_pairs import candidate_pixel_map

    pixels = candidate_pixel_map(set_a, config)["healpix9"].to_numpy(dtype="int64")
    return np.unique(pixels[pixels >= 0])


def question_parts(
    set_a: pd.DataFrame, config: PipelineConfig, *, ids_only: bool = False
) -> list[pd.DataFrame]:
    """Cut Set A into the fewest equal parts that each fit into one query.

    A Set A that fits is returned whole. Otherwise it is ordered along the sky first, so
    that the parts share few pixels. Every part is searched against all alerts, so the
    joined answers hold the same pairs as one query would.
    """
    per_object = BYTES_PER_OBJECT_ID if ids_only else BYTES_PER_OBJECT

    def fits(part: pd.DataFrame) -> bool:
        length = per_object * len(part) + BYTES_PER_PIXEL * search_pixels(part, config).size
        return length <= REQUEST_BYTES_MAX

    if len(set_a) < 2 or fits(set_a):
        return [set_a]
    pixels = hpgeom.angle_to_pixel(
        config.pair_search.healpix_nside,
        set_a["ra"].to_numpy(dtype=float),
        set_a["dec"].to_numpy(dtype=float),
        nest=True,
        lonlat=True,
        degrees=True,
    )
    ordered = set_a.iloc[np.argsort(pixels, kind="stable")]
    for n in range(2, len(ordered) + 1):
        parts = [ordered.iloc[rows] for rows in np.array_split(np.arange(len(ordered)), n)]
        if all(fits(part) for part in parts):
            break
    return parts


# ---------------------------------------------------------------------------
# SQL building blocks
# ---------------------------------------------------------------------------

#: One row per detection from one table; strategies combine tables with
#: UNION ALL.
#:
#: prvDiaSources, the detection history inside every alert, is not read: it
#: costs ~50x more per field and repeats each detection once per later alert.
#: Rubin issues one alert per detection, so MIN/MAX over the rows give an
#: object's first and last detection. diaObject.first/lastDiaSourceMjdTai are
#: empty in these tables.
DETECTION_SQL = """
SELECT
  diaObject.diaObjectId    AS diaObjectId,
  diaObject.ra             AS object_ra,
  diaObject.dec            AS object_dec,
  diaSourceId              AS diaSourceId,
  diaSource.ra             AS ra,
  diaSource.dec            AS dec,
  diaSource.midpointMjdTai AS midpointMjdTai
FROM `{table}`
WHERE kafkaPublishTimestamp >= TIMESTAMP(@start_ts)
  AND kafkaPublishTimestamp <  TIMESTAMP(@end_ts)
  AND healpix9 IN UNNEST(@pixels)
  AND diaObject.diaObjectId IS NOT NULL
  AND diaSource.midpointMjdTai BETWEEN @lower_mjd AND @upper_mjd
"""

#: The Set A objects' own alerts: they set Set A's observing spans and, from the
#: latest alert, Set A's object positions (the same quantity as a companion's).
SETA_ALERTS_SQL = """WITH {alerts}
SELECT diaObjectId, diaSourceId, midpointMjdTai, object_ra, object_dec
FROM alerts
WHERE diaObjectId IN UNNEST(@ids)
"""

#: Set A, passed as one line "id,ra,dec,first,last" per object. Five arrays joined by
#: their offsets take a time that grows with the square of their length. The 10 MB
#: request limit allows roughly 75,000 objects per query; ``question_parts`` cuts a
#: larger Set A.
SETA_CTE = """seta AS (
  SELECT id, first_mjd, last_mjd, ST_GEOGPOINT(IF(ra > 180, ra - 360, ra), dec) AS g
  FROM (
    SELECT CAST(v[OFFSET(0)] AS INT64) AS id,
           CAST(v[OFFSET(1)] AS FLOAT64) AS ra,
           CAST(v[OFFSET(2)] AS FLOAT64) AS dec,
           CAST(v[OFFSET(3)] AS FLOAT64) AS first_mjd,
           CAST(v[OFFSET(4)] AS FLOAT64) AS last_mjd
    FROM (SELECT SPLIT(line, ',') AS v FROM UNNEST(@seta) AS line)
  )
)"""

_POINT = "ST_GEOGPOINT(IF({ra} > 180, {ra} - 360, {ra}), {dec})"

#: Strategy ``pixels``: every detection in Set A's pixels.
PIXELS_SQL = """WITH {alerts}
SELECT diaObjectId, object_ra, object_dec, diaSourceId, ra, dec, midpointMjdTai
FROM alerts
"""

#: Strategy ``cone``: detections near every Set A position. Method 1 tests the
#: object position within the radius; Method 2 the detection position within
#: the radius plus ``alert_buffer_arcsec``.
CONE_SQL = """WITH {seta},
{alerts}
SELECT a.id AS seta_id,
       b.diaObjectId, b.object_ra, b.object_dec, b.diaSourceId, b.ra, b.dec, b.midpointMjdTai,
       ST_DISTANCE(a.g, {point}) / @m_per_arcsec AS sep_arcsec
FROM alerts b
JOIN seta a ON ST_DWITHIN(a.g, {point}, @radius_m)
"""

#: Strategy ``pairs``, Method 1: one row per object (from its latest alert), a
#: cone of the search radius at every Set A position, then the time test.
PAIRS_OBJECT_SQL = """WITH {seta},
{alerts},
objs AS (
  SELECT diaObjectId, object_ra, object_dec, first_det, last_det, n_det,
         ST_GEOGPOINT(IF(object_ra > 180, object_ra - 360, object_ra), object_dec) AS g
  FROM (
    SELECT diaObjectId, object_ra, object_dec,
           MIN(midpointMjdTai) OVER w AS first_det,
           MAX(midpointMjdTai) OVER w AS last_det,
           COUNT(DISTINCT diaSourceId) OVER w AS n_det,
           ROW_NUMBER() OVER (PARTITION BY diaObjectId ORDER BY midpointMjdTai DESC) AS rn
    FROM alerts
    WINDOW w AS (PARTITION BY diaObjectId)
  )
  WHERE rn = 1
)
SELECT a.id AS seta_id, b.diaObjectId, b.object_ra, b.object_dec,
       b.first_det AS b_first, b.last_det AS b_last, b.n_det,
       ST_DISTANCE(a.g, b.g) / @m_per_arcsec AS sep_arcsec,
       GREATEST(0, a.first_mjd - b.last_det) AS gap_days
FROM objs b
JOIN seta a ON ST_DWITHIN(a.g, b.g, @radius_m)
WHERE b.diaObjectId != a.id
  AND ST_DISTANCE(a.g, b.g) >= @radius_min_m
  AND GREATEST(0, a.first_mjd - b.last_det) <= @t_days
"""

#: Strategy ``pairs``, Method 2: detections within the radius plus
#: ``alert_buffer_arcsec`` of a Set A position; then the Set A object's own
#: detections against the companion's within the radius (pairs closer than
#: ``radius_arcsec_min`` are ignored); then the time test.
PAIRS_ALERT_SQL = """WITH {seta},
{alerts},
near AS (
  SELECT a.id AS seta_id, a.first_mjd AS a_first, a.last_mjd AS a_last,
         b.diaObjectId, b.object_ra, b.object_dec, b.diaSourceId, b.midpointMjdTai,
         ST_GEOGPOINT(IF(b.ra > 180, b.ra - 360, b.ra), b.dec) AS det
  FROM alerts b
  JOIN seta a
    ON ST_DWITHIN(a.g, ST_GEOGPOINT(IF(b.ra > 180, b.ra - 360, b.ra), b.dec), @radius_wide_m)
),
own AS (
  SELECT seta_id, det AS a_det FROM near WHERE diaObjectId = seta_id
),
comp AS (
  SELECT seta_id, a_first, a_last, diaObjectId, object_ra, object_dec,
         diaSourceId, midpointMjdTai, det
  FROM near WHERE diaObjectId != seta_id
),
bint AS (
  SELECT seta_id, diaObjectId,
         MIN(midpointMjdTai) AS b_first, MAX(midpointMjdTai) AS b_last,
         COUNT(DISTINCT diaSourceId) AS n_det,
         ARRAY_AGG(STRUCT(object_ra, object_dec)
                   ORDER BY midpointMjdTai DESC LIMIT 1)[OFFSET(0)] AS latest,
         ANY_VALUE(a_first) AS a_first, ANY_VALUE(a_last) AS a_last
  FROM (SELECT DISTINCT seta_id, a_first, a_last, diaObjectId FROM comp)
  JOIN alerts USING (diaObjectId)
  GROUP BY seta_id, diaObjectId
),
pairs AS (
  SELECT c.seta_id, c.diaObjectId,
         MIN(ST_DISTANCE(o.a_det, c.det)) / @m_per_arcsec AS sep_arcsec
  FROM comp c
  JOIN own o ON o.seta_id = c.seta_id
            AND ST_DWITHIN(o.a_det, c.det, @radius_m)
            AND ST_DISTANCE(o.a_det, c.det) >= @radius_min_m
  GROUP BY c.seta_id, c.diaObjectId
)
SELECT p.seta_id, p.diaObjectId,
       i.latest.object_ra AS object_ra, i.latest.object_dec AS object_dec,
       i.b_first, i.b_last, i.n_det, p.sep_arcsec,
       GREATEST(0, i.a_first - i.b_last) AS gap_days
FROM pairs p
JOIN bint i USING (seta_id, diaObjectId)
WHERE GREATEST(0, i.a_first - i.b_last) <= @t_days
"""

#: Columns returned by the ``pairs`` strategy, for either method.
PAIR_COLUMNS = [
    "seta_id",
    "diaObjectId",
    "object_ra",
    "object_dec",
    "b_first",
    "b_last",
    "n_det",
    "sep_arcsec",
    "gap_days",
]


def alerts_cte(tables: list[str], *, project: str, dataset: str) -> str:
    """Return the ``alerts`` CTE: all given tables joined with ``UNION ALL``."""
    branches = "\n  UNION ALL\n".join(
        DETECTION_SQL.format(table=f"{project}.{dataset}.{table}").strip() for table in tables
    )
    return f"alerts AS (\n{branches}\n)"


def _set_a_lines(set_a: pd.DataFrame) -> list[str]:
    """One "id,ra,dec,first,last" per object; ``repr`` keeps every digit of a float."""
    ids = [int(v) for v in set_a["diaObjectId"]]
    columns = ("ra", "dec", "firstDiaSourceMjdTai", "lastDiaSourceMjdTai")
    values = (set_a[name].astype(float).tolist() for name in columns)
    return [
        f"{i},{ra!r},{dec!r},{first!r},{last!r}"
        for i, ra, dec, first, last in zip(ids, *values, strict=True)
    ]


def build_sql(
    strategy: str,
    method: str,
    tables: list[str],
    *,
    project: str,
    dataset: str,
) -> str:
    """Return the complete query text for a strategy and spatial method."""
    alerts = alerts_cte(tables, project=project, dataset=dataset)
    if strategy == "pixels":
        return PIXELS_SQL.format(alerts=alerts)
    if strategy == "cone":
        point = (
            _POINT.format(ra="b.object_ra", dec="b.object_dec")
            if method == "object"
            else _POINT.format(ra="b.ra", dec="b.dec")
        )
        return CONE_SQL.format(seta=SETA_CTE, alerts=alerts, point=point)
    if strategy == "pairs":
        template = PAIRS_OBJECT_SQL if method == "object" else PAIRS_ALERT_SQL
        return template.format(seta=SETA_CTE, alerts=alerts)
    raise PartBError(f"unknown strategy {strategy!r}; known: {STRATEGIES}")


def _publish_dates(lower_mjd: float | None, windows: TableWindows) -> tuple[str, str]:
    """Publish dates to read for alerts observed from ``lower_mjd`` on.

    ``None`` reads from the start of the archive. An alert is published at
    or after its observation, sometimes much later, so reading runs to
    tomorrow; the observation time is cut inside the query.
    """
    from datetime import date, timedelta

    start = (
        min(first for first, _ in windows.values()) if lower_mjd is None else _mjd_to_iso(lower_mjd)
    )
    return start, (date.today() + timedelta(days=2)).isoformat()


class PittGooglePartB:
    """Part B over Pitt-Google's BigQuery tables; one query, or one per part of a large Set A."""

    name = "pittgoogle"

    def describe(self, config: PipelineConfig) -> dict[str, Any]:
        return {
            "backend": self.name,
            "broker": "Pitt-Google BigQuery",
            "access": "bulk SQL over the whole sky, all alert tables in one query",
            "strategy": config.partb.pittgoogle.strategy,
            "strategies": "pairs (default: both tests in BigQuery, only pairs returned) | "
            "cone (nearby detections returned, tests here) | "
            "pixels (everything in Set A's pixels returned, tests here)",
            "requests_per_run": "1 query (a Set A too long for one: 1 per part)",
            "manual_steps": "none",
            "coverage": "2026-02-12 onward, tables read at run time",
            "intervals": "from the detection rows themselves (one alert per detection)",
            "reads": "positions + epochs only",
            "metered": True,
            "guarded_by": "lenssn.bq.run_query (dry run, per-query cap, monthly ledger)",
        }

    # Every strategy issues its query here.

    def _query(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        strategy: str,
        method: str,
        start_mjd: float | None,
        end_mjd: float,
        dry_run_only: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Ask one query, or one per part of a Set A too long for it, and join the answers."""

        def ask(part: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            return self._query_part(
                part,
                config=config,
                strategy=strategy,
                method=method,
                start_mjd=start_mjd,
                end_mjd=end_mjd,
                dry_run_only=dry_run_only,
            )

        parts = question_parts(set_a, config, ids_only=strategy in ("seta_alerts", "pixels"))
        if len(parts) == 1:
            return ask(set_a)
        logger.info("pitt-google %s: Set A of %d in %d parts", strategy, len(set_a), len(parts))
        discover_table_windows(config)  # once, before the parts are asked together
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=min(len(parts), PARTS_AT_ONCE)) as pool:
            answers = list(pool.map(ask, parts))
        stats = {
            **answers[0][1],
            "parts": len(parts),
            "pixels": int(search_pixels(set_a, config).size),
            "query_seconds": round(time.perf_counter() - started, 1),
        }
        if dry_run_only:
            return pd.DataFrame(), stats
        filled = [frame for frame, _ in answers if len(frame)]
        frame = pd.concat(filled, ignore_index=True) if filled else answers[0][0]
        stats["rows_returned"] = len(frame)
        return frame, stats

    def _query_part(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        strategy: str,
        method: str,
        start_mjd: float | None,
        end_mjd: float,
        dry_run_only: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        from lenssn import bq

        pair = config.pair_search
        pixels = search_pixels(set_a, config)
        windows = discover_table_windows(config)
        start_iso, end_iso = _publish_dates(start_mjd, windows)
        tables = table_for_window(start_iso, end_iso, windows)
        if strategy == "seta_alerts":
            sql = SETA_ALERTS_SQL.format(
                alerts=alerts_cte(
                    tables,
                    project=config.bigquery.source_project,
                    dataset=config.bigquery.dataset,
                )
            )
        else:
            sql = build_sql(
                strategy,
                method,
                tables,
                project=config.bigquery.source_project,
                dataset=config.bigquery.dataset,
            )
        radius = pair.radius_arcsec
        if strategy == "cone" and method == "alert":
            radius += config.associate.alert_buffer_arcsec
        params: dict[str, Any] = {
            "start_ts": start_iso,
            "end_ts": end_iso,
            "lower_mjd": 0.0 if start_mjd is None else float(start_mjd),
            "upper_mjd": float(min(end_mjd, associate.OPEN_END_MJD)),
            "pixels": pixels.tolist(),
            "ids": [int(v) for v in set_a["diaObjectId"]],
            "seta": _set_a_lines(set_a) if "@seta" in sql else [],
            "m_per_arcsec": METRES_PER_ARCSEC,
            "radius_m": radius * METRES_PER_ARCSEC,
            "radius_wide_m": (pair.radius_arcsec + config.associate.alert_buffer_arcsec)
            * METRES_PER_ARCSEC,
            "radius_min_m": pair.radius_arcsec_min * METRES_PER_ARCSEC,
            "t_days": float(pair.time_gap_days_max),
        }
        # BigQuery rejects parameters the query does not use.
        params = {k: v for k, v in params.items() if f"@{k}" in sql}

        stats: dict[str, Any] = {
            "strategy": strategy,
            "method": method,
            "pixels": int(pixels.size),
            "tables": tables,
            "window": f"{start_iso}..{end_iso}",
            "observed_from_mjd": None if start_mjd is None else round(float(start_mjd), 4),
            "observed_to_mjd": None if end_mjd >= associate.OPEN_END_MJD else float(end_mjd),
        }
        logger.info(
            "pitt-google %s/%s: %d pixels, %s, tables %s (one query)",
            strategy,
            method,
            pixels.size,
            stats["window"],
            ", ".join(tables),
        )
        started = time.perf_counter()
        frame = bq.run_query(
            sql,
            config=config,
            params=params,
            label=f"partb:{strategy}:{method}",
            dry_run_only=dry_run_only,
        )
        stats["query_seconds"] = round(time.perf_counter() - started, 1)
        if dry_run_only:
            return pd.DataFrame(), stats
        stats["rows_returned"] = len(frame)
        return frame, stats

    # The three retrieval strategies.

    def fetch_pixels(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        start_mjd: float | None,
        end_mjd: float,
        dry_run_only: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Fetch every detection in Set A's pixels and their neighbours."""
        return self._query(
            set_a,
            config=config,
            strategy="pixels",
            method=config.associate.spatial_method,
            start_mjd=start_mjd,
            end_mjd=end_mjd,
            dry_run_only=dry_run_only,
        )

    def fetch_cone(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        start_mjd: float | None,
        end_mjd: float,
        dry_run_only: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Fetch the detections within a cone of every Set A position."""
        return self._query(
            set_a,
            config=config,
            strategy="cone",
            method=config.associate.spatial_method,
            start_mjd=start_mjd,
            end_mjd=end_mjd,
            dry_run_only=dry_run_only,
        )

    def fetch_set_a_alerts(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        start_mjd: float | None,
        end_mjd: float,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Fetch the Set A objects' own alerts observed in ``[start_mjd, end_mjd]``
        (``start_mjd`` None: from the start of the archive)."""
        return self._query(
            set_a,
            config=config,
            strategy="seta_alerts",
            method=config.associate.spatial_method,
            start_mjd=start_mjd,
            end_mjd=end_mjd,
        )

    def fetch_pairs(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        start_mjd: float | None,
        end_mjd: float,
        dry_run_only: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Fetch the pairs that pass both tests, applied inside BigQuery."""
        return self._query(
            set_a,
            config=config,
            strategy="pairs",
            method=config.associate.spatial_method,
            start_mjd=start_mjd,
            end_mjd=end_mjd,
            dry_run_only=dry_run_only,
        )

    def run(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        progress: bool = False,
        strategy: str | None = None,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
    ) -> PartBResult:
        """Build Set B from Set A with the chosen retrieval strategy.

        Two queries: the Set A objects' own alerts, which set Set A's
        observing spans; then the search itself. Both read the alerts
        observed up to T2, the end of Set A's window, from the start of the
        archive. ``start_mjd`` sets a lowest observation time instead;
        ``end_mjd`` replaces T2.
        """
        check_set_a(set_a)
        chosen = strategy or config.partb.pittgoogle.strategy
        if chosen not in STRATEGIES:
            raise PartBError(f"unknown Pitt-Google strategy {chosen!r}; known: {STRATEGIES}")
        method = cast("associate.SpatialMethod", config.associate.spatial_method)
        pair = config.pair_search
        anchors = {int(i) for i in set_a["diaObjectId"]}

        try:
            _, t2 = associate.set_a_window(set_a)
        except ValueError as exc:
            raise PartBError(str(exc)) from exc
        lower = None if start_mjd is None else float(start_mjd)
        upper = t2 if end_mjd is None else float(end_mjd)
        try:
            own, own_stats = self.fetch_set_a_alerts(
                set_a, config=config, start_mjd=lower, end_mjd=upper
            )
        except Exception as exc:
            if isinstance(exc, PartBError):
                raise
            raise PartBUnavailableError(f"Pitt-Google query failed: {exc}") from exc
        a_rows = _set_a_rows(set_a, own)
        searched = a_rows[a_rows["firstDiaSourceMjdTai"].notna()]
        if searched.empty:
            raise PartBError("no Set A object has an alert up to T2")

        fetch = {"pairs": self.fetch_pairs, "cone": self.fetch_cone, "pixels": self.fetch_pixels}[
            chosen
        ]
        try:
            retrieved, stats = fetch(searched, config=config, start_mjd=lower, end_mjd=upper)
        except Exception as exc:
            if isinstance(exc, PartBError):
                raise
            raise PartBUnavailableError(f"Pitt-Google query failed: {exc}") from exc
        stats.update(associate.window_stats(set_a))
        stats["set_a_alerts_query_seconds"] = own_stats.get("query_seconds")
        stats["set_a_without_alerts"] = int(len(a_rows) - len(searched))

        stats["strategy"] = chosen
        stats["method"] = method
        started = time.perf_counter()
        if chosen == "pairs":
            objects, links = _links_from_pairs(retrieved, a_rows)
        else:
            objects, photometry = _objects_from_rows(retrieved, a_rows, method=method)
            links = associate.spatial_links(
                objects,
                photometry,
                method=method,
                radius_arcsec=pair.radius_arcsec,
                radius_arcsec_min=pair.radius_arcsec_min,
                anchors=anchors,
            )
            links = associate.apply_temporal(
                links, objects, time_window_days=pair.time_gap_days_max, anchors=anchors
            )

        groups = associate._build_groups(objects, links, method=method, anchors=anchors)
        # Set B gives Set A objects the positions the search used.
        searched_pos = a_rows.set_index(a_rows["diaObjectId"].astype("int64"))
        set_a_b = set_a.copy()
        a_ids = set_a_b["diaObjectId"].astype("int64")
        for col in ("ra", "dec"):
            set_a_b[col] = a_ids.map(searched_pos[col]).astype(float).to_numpy()
        set_b = associate.assemble_setb(set_a_b, objects, links, method=method)
        stats["local_seconds"] = round(time.perf_counter() - started, 1)
        stats["backend"] = self.name
        stats["candidates"] = len(set_a)
        stats["objects_retrieved"] = int(objects["diaObjectId"].nunique())
        stats["companions_beyond_set_a"] = int((~objects["diaObjectId"].isin(anchors)).sum())
        stats["pairs"] = len(links)
        stats.update(associate.setb_summary(set_b))
        return PartBResult(setb=set_b, pairs=links, groups=groups, stats=stats)


# ---------------------------------------------------------------------------
# Conversion of query results to the tables lenssn.associate expects
# ---------------------------------------------------------------------------

_OBJECT_COLUMNS = [
    "diaObjectId",
    "ra",
    "dec",
    "firstDiaSourceMjdTai",
    "lastDiaSourceMjdTai",
    "nDiaSources",
]


def _set_a_rows(set_a: pd.DataFrame, own_alerts: pd.DataFrame) -> pd.DataFrame:
    """Return Set A as object rows: spans from its own alerts, and the object
    position from its latest alert, like every companion's. An object without
    an alert here keeps the position Set A gave it."""
    rows = set_a.drop_duplicates(subset="diaObjectId").copy()
    if {"object_ra", "object_dec"} <= set(own_alerts.columns) and not own_alerts.empty:
        latest = (
            own_alerts.dropna(subset=["object_ra", "object_dec"])
            .sort_values(["midpointMjdTai", "diaSourceId"])
            .drop_duplicates("diaObjectId", keep="last")
        )
        latest = latest.set_index(latest["diaObjectId"].astype("int64"))
        ids = rows["diaObjectId"].astype("int64")
        for col, src in (("ra", "object_ra"), ("dec", "object_dec")):
            own = ids.map(latest[src]).astype(float)
            rows[col] = own.fillna(rows[col].astype(float)).to_numpy()
    return associate.spans_from_alerts(rows, own_alerts)[_OBJECT_COLUMNS]


def _objects_from_rows(
    rows: pd.DataFrame, a_rows: pd.DataFrame, *, method: str
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Return the object table and, for Method 2, the detection table.

    A companion gets its latest object position and the span and number of its
    detections. Set A objects keep ``a_rows`` and are always present.
    """
    if rows.empty:
        return a_rows, (rows if method == "alert" else None)
    det = rows.drop_duplicates(subset=["diaObjectId", "diaSourceId"]).sort_values("midpointMjdTai")
    objects = det.groupby("diaObjectId", as_index=False).agg(
        ra=("object_ra", "last"),
        dec=("object_dec", "last"),
        firstDiaSourceMjdTai=("midpointMjdTai", "min"),
        lastDiaSourceMjdTai=("midpointMjdTai", "max"),
        nDiaSources=("diaSourceId", "size"),
    )
    objects = objects[~objects["diaObjectId"].isin(a_rows["diaObjectId"])]
    objects = pd.concat([a_rows, objects[_OBJECT_COLUMNS]], ignore_index=True)
    photometry = (
        det[["diaObjectId", "diaSourceId", "ra", "dec", "midpointMjdTai"]]
        if method == "alert"
        else None
    )
    return objects, photometry


def _links_from_pairs(
    pairs: pd.DataFrame, a_rows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert pairs returned by BigQuery to an object table and a link table."""
    if pairs.empty:
        links = associate._empty_links().assign(time_gap_days=pd.Series(dtype="float64"))
        return a_rows, links
    links = (
        pd.DataFrame(
            {
                "object_id_1": np.minimum(pairs["seta_id"], pairs["diaObjectId"]).astype("int64"),
                "object_id_2": np.maximum(pairs["seta_id"], pairs["diaObjectId"]).astype("int64"),
                "separation_arcsec": pairs["sep_arcsec"].astype(float),
                "time_gap_days": pairs["gap_days"].astype(float),
            }
        )
        .groupby(["object_id_1", "object_id_2"], as_index=False)
        .min()
    )
    companions = pairs.drop_duplicates(subset="diaObjectId")
    companions = pd.DataFrame(
        {
            "diaObjectId": companions["diaObjectId"].astype("int64"),
            "ra": companions["object_ra"].astype(float),
            "dec": companions["object_dec"].astype(float),
            "firstDiaSourceMjdTai": companions["b_first"].astype(float),
            "lastDiaSourceMjdTai": companions["b_last"].astype(float),
            "nDiaSources": companions["n_det"].astype("int64"),
        }
    )
    companions = companions[~companions["diaObjectId"].isin(a_rows["diaObjectId"])]
    objects = pd.concat([a_rows, companions], ignore_index=True)
    return objects, links


def build(**_: Any) -> PittGooglePartB:
    return PittGooglePartB()
