"""How many alerts LSST sent between two times, asked of each broker separately.

Backs ``lenssn count-alerts``; independent of Parts A, B and C. The brokers do
not all count the same thing, and each answer says what it counts:

========== ========================================== ========================
broker     counts                                     time resolution
========== ========================================== ========================
pittgoogle alerts, asteroid alerts, objects, visits,   any T1..T2, per UTC day
           alerts per band
fink       the same, plus "already in TNS" and         whole UTC nights only
           "first alert of its object"
lasair     objects only, by Sherlock class, by the     any T1..T2, per UTC day
           UTC day of their first or last detection
========== ========================================== ========================

Each broker is asked on its own; one failing does not stop the others. A run
costs one BigQuery query (Pitt-Google), one request per UTC night (Fink) and
four calls whatever the window (Lasair, which aggregates server-side).

Rubin's MJDs are TAI, 37 s ahead of UTC; every day boundary here is a UTC day.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pandas as pd

from lenssn.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("alert_counts")

#: TAI - UTC since 2017, in seconds.
TAI_MINUS_UTC_S = 37.0
#: MJD 0 as a UTC datetime.
MJD_EPOCH = datetime(1858, 11, 17, tzinfo=UTC)
BANDS: tuple[str, ...] = ("u", "g", "r", "i", "z", "y")
BROKERS: tuple[str, ...] = ("pittgoogle", "fink", "lasair")


class AlertCountError(RuntimeError):
    """The request itself is wrong (bad times, window too long)."""


@dataclass
class BrokerCounts:
    """One broker's answer. ``ok`` False means it could not be asked at all."""

    broker: str
    ok: bool
    per_day: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: What the numbers are, in words, printed with the table.
    note: str = ""
    error: str = ""
    #: The exception behind ``error``, where there was one.
    cause: BaseException | None = None
    #: Requests sent (Fink, Lasair) or GiB read (Pitt-Google), for the record.
    cost: str = ""


# ---------------------------------------------------------------------------
# Times
# ---------------------------------------------------------------------------


def _parse_one(text: str, *, is_end: bool) -> datetime:
    """A UTC time from ``YYYY-MM-DD`` or an ISO date-time.

    A bare date given as the end means the end of that day.
    """
    text = text.strip()
    try:
        if len(text) == 10:
            day = date.fromisoformat(text)
            moment = datetime(day.year, day.month, day.day, tzinfo=UTC)
            return moment + timedelta(days=1) if is_end else moment
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AlertCountError(
            f"cannot read {text!r} as a time; use YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS (UTC)"
        ) from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def parse_window(t1: str, t2: str, *, max_days: float) -> tuple[datetime, datetime]:
    """``[start, end)`` in UTC. A bare date for ``t2`` includes that whole day."""
    start = _parse_one(t1, is_end=False)
    end = _parse_one(t2, is_end=True)
    if end <= start:
        raise AlertCountError(f"the window ends ({end}) before it starts ({start})")
    length = (end - start).total_seconds() / 86400
    if length > max_days:
        raise AlertCountError(
            f"window is {length:g} days, longer than alert_counts.max_window_days ({max_days:g})"
        )
    return start, end


def utc_days(start: datetime, end: datetime) -> list[date]:
    """Every UTC day that ``[start, end)`` touches."""
    first = start.date()
    last = (end - timedelta(microseconds=1)).date()
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def utc_to_mjd_tai(moment: datetime) -> float:
    return (moment - MJD_EPOCH).total_seconds() / 86400 + TAI_MINUS_UTC_S / 86400


def mjd_day_to_date(mjd_day: float) -> date:
    return (MJD_EPOCH + timedelta(days=int(mjd_day))).date()


def is_whole_days(start: datetime, end: datetime) -> bool:
    return all(t.time() == datetime.min.time() for t in (start, end))


# ---------------------------------------------------------------------------
# Pitt-Google
# ---------------------------------------------------------------------------

#: One table's alerts, with the UTC observing time of each. Filled in per
#: alert table; the tables are joined with UNION ALL so an object spanning a
#: schema change is still counted once.
PITTGOOGLE_TABLE_SQL = """
  SELECT
    diaSource.diaSourceId AS sid,
    diaSource.diaObjectId AS oid,
    diaSource.visit AS visit,
    diaSource.band AS band,
    TIMESTAMP_ADD(TIMESTAMP '1858-11-17',
      INTERVAL CAST(diaSource.midpointMjdTai * 86400e6 AS INT64) - {tai_us} MICROSECOND) AS obs
  FROM `{project}.{dataset}.{table}`
  WHERE kafkaPublishTimestamp >= TIMESTAMP(@pub_start)
    AND kafkaPublishTimestamp <  TIMESTAMP(@pub_end)"""

#: Per UTC observing day, plus a whole-window row (``day`` NULL) whose object
#: and visit counts are distinct over the window, not sums of the days.
PITTGOOGLE_COUNT_SQL = """
SELECT
  DATE(obs) AS day,
  COUNT(DISTINCT sid) AS alerts,
  COUNT(DISTINCT IF(oid = 0, sid, NULL)) AS asteroid_alerts,
  COUNT(DISTINCT IF(oid = 0, NULL, oid)) AS objects,
  COUNT(DISTINCT visit) AS visits,
  {band_columns}
FROM ({union})
WHERE obs >= TIMESTAMP(@start) AND obs < TIMESTAMP(@end)
GROUP BY ROLLUP(day)
ORDER BY day IS NULL, day
"""


def pittgoogle_sql(config: PipelineConfig, tables: list[str]) -> str:
    union = "\n  UNION ALL".join(
        PITTGOOGLE_TABLE_SQL.format(
            tai_us=int(TAI_MINUS_UTC_S * 1e6),
            project=config.bigquery.source_project,
            dataset=config.bigquery.dataset,
            table=table,
        )
        for table in tables
    )
    bands = ",\n  ".join(
        f"COUNT(DISTINCT IF(band = '{b}', sid, NULL)) AS alerts_{b}" for b in BANDS
    )
    return PITTGOOGLE_COUNT_SQL.format(band_columns=bands, union=union)


def count_pittgoogle(config: PipelineConfig, start: datetime, end: datetime) -> BrokerCounts:
    from lenssn import bq
    from lenssn.partb.pittgoogle import discover_table_windows, table_for_window

    lag = timedelta(days=config.alert_counts.pittgoogle_publish_lag_days)
    # An alert is published after it is observed, never before; one day of
    # margin at the start covers clock differences between the two stamps.
    pub_start = start - timedelta(days=1)
    pub_end = end + lag
    note = (
        "alerts by UTC day of observation; asteroid alerts have no object; "
        f"reads alerts published up to {lag.days} d after the window"
    )
    try:
        tables = table_for_window(
            pub_start.date().isoformat(),
            pub_end.date().isoformat(),
            discover_table_windows(config),
        )
        before = _ledger_gib(config)
        frame = bq.run_query(
            pittgoogle_sql(config, tables),
            config=config,
            params={
                "pub_start": pub_start.isoformat(),
                "pub_end": pub_end.isoformat(),
                "start": start.isoformat(),
                "end": end.isoformat(),
            },
            label="count-alerts",
        )
        read = _ledger_gib(config) - before
    except Exception as exc:
        logger.warning("pittgoogle counts failed: %s", exc)
        error = f"{type(exc).__name__}: {exc}"
        return BrokerCounts("pittgoogle", False, note=note, error=error, cause=exc)

    frame = frame.copy()
    frame["day"] = [
        "whole window" if pd.isna(d) else pd.Timestamp(d).date().isoformat() for d in frame["day"]
    ]
    return BrokerCounts(
        "pittgoogle",
        True,
        per_day=frame.reset_index(drop=True),
        note=note + f"; tables {', '.join(tables)}",
        cost=f"{read:.3f} GiB read",
    )


def _ledger_gib(config: PipelineConfig) -> float:
    """GiB recorded as billed in the ledger so far."""
    import json

    path = config.bigquery.cost_guard.ledger_path
    if not path.is_file():
        return 0.0
    total = 0.0
    with path.open() as handle:
        for line in handle:
            try:
                total += float(json.loads(line).get("bytes_billed") or 0) / 2**30
            except ValueError:
                continue
    return total


# ---------------------------------------------------------------------------
# Fink
# ---------------------------------------------------------------------------

#: Fink's statistics field -> output column. Fink reports per UTC night.
FINK_FIELDS: dict[str, str] = {
    "f:alerts": "alerts",
    "f:is_sso": "asteroid_alerts",
    "f:objects": "objects",
    "f:visits": "visits",
    **{f"f:alerts_{b}": f"alerts_{b}" for b in BANDS},
    "f:in_tns": "alerts_in_tns",
    "f:is_first": "first_alert_of_object",
}
#: Sums over nights mean something only for these; an object seen on two
#: nights is one object, not two.
FINK_ADDITIVE = (
    "alerts",
    "asteroid_alerts",
    "visits",
    *(f"alerts_{b}" for b in BANDS),
    "alerts_in_tns",
    "first_alert_of_object",
)


def count_fink(
    config: PipelineConfig, start: datetime, end: datetime, *, pool: Any | None = None
) -> BrokerCounts:
    from lenssn.pools.fink import FinkPool

    settings = config.alert_counts
    fink = pool or FinkPool(
        config,
        base_url=config.pool.fink.base_url,
        timeout=config.pool.fink.timeout_s,
        min_interval_s=config.pool.fink.min_interval_s,
    )
    note = "whole UTC nights"
    if not is_whole_days(start, end):
        note += " -- Fink cannot split a night, so partial days at the ends are counted in full"

    rows: list[dict[str, Any]] = []
    requests = 0
    for day in utc_days(start, end):
        row: dict[str, Any] = {"day": day.isoformat()}
        for attempt in range(1, settings.fink_attempts + 1):
            requests += 1
            try:
                answer = fink._post("/api/v1/statistics", {"date": day.strftime("%Y%m%d")})
            except Exception as exc:
                row["status"] = f"unavailable: {exc}"[:160]
                if attempt < settings.fink_attempts:
                    time.sleep(settings.fink_retry_pause_s)
                continue
            if not answer:
                row["status"] = "no entry at Fink"
            else:
                record = answer[0]
                for source, target in FINK_FIELDS.items():
                    value = record.get(source)
                    row[target] = int(value) if value not in (None, "") else None
                row["status"] = "ok"
            break
        rows.append(row)

    frame = pd.DataFrame(rows)
    for column in ("status", *FINK_FIELDS.values()):
        if column not in frame:
            frame[column] = None
    frame = frame[["day", *FINK_FIELDS.values(), "status"]]
    answered = frame["status"].isin(["ok", "no entry at Fink"])
    if not answered.any():
        return BrokerCounts(
            "fink",
            False,
            per_day=frame,
            note=note,
            error=str(frame["status"].iloc[0]),
            cost=f"{requests} requests",
        )
    total: dict[str, Any] = {"day": "whole window", "status": ""}
    for column in FINK_ADDITIVE:
        total[column] = int(pd.to_numeric(frame[column], errors="coerce").fillna(0).sum())
    if not answered.all():
        total["status"] = "some nights unavailable -- total is incomplete"
    frame = pd.concat([frame, pd.DataFrame([total])], ignore_index=True)
    numbers = list(FINK_FIELDS.values())
    frame[numbers] = frame[numbers].apply(pd.to_numeric, errors="coerce").astype("Int64")
    return BrokerCounts("fink", True, per_day=frame, note=note, cost=f"{requests} requests")


# ---------------------------------------------------------------------------
# Lasair
# ---------------------------------------------------------------------------

#: The UTC day of an MJD(TAI) column, as an integer MJD, in Lasair's SQL.
_LASAIR_DAY = "FLOOR(objects.{column} - 37/86400)"


def _lasair_calls(start_mjd: float, end_mjd: float) -> list[tuple[str, str, dict[str, str]]]:
    """The four calls: (which detection, split by class?, query arguments)."""
    calls = []
    for which, column in (("last", "lastDiaSourceMjdTai"), ("first", "firstDiaSourceMjdTai")):
        day = _LASAIR_DAY.format(column=column)
        window = f"objects.{column} >= {start_mjd:.8f} AND objects.{column} < {end_mjd:.8f}"
        calls.append(
            (
                which,
                "total",
                {
                    "selected": f"{day} AS day, COUNT(*) AS n",
                    "tables": "objects",
                    "conditions": f"{window} GROUP BY day ORDER BY day",
                },
            )
        )
        # Lasair joins the two tables itself and refuses an explicit LEFT JOIN,
        # so objects without a Sherlock row are missing here; they are
        # recovered as total minus the classes.
        calls.append(
            (
                which,
                "class",
                {
                    "selected": f"{day} AS day, "
                    "sherlock_classifications.classification AS cls, COUNT(*) AS n",
                    "tables": "objects, sherlock_classifications",
                    "conditions": f"{window} GROUP BY day, cls ORDER BY day, cls",
                },
            )
        )
    return calls


def count_lasair(
    config: PipelineConfig, start: datetime, end: datetime, *, lasair_client: Any | None = None
) -> BrokerCounts:
    note = (
        "OBJECTS, not alerts (Lasair keeps no per-alert table). 'last' counts each "
        "object once, on the UTC day of its latest detection; 'first' on the day "
        "of its first detection. no_sherlock_row = objects Sherlock has not classified."
    )
    calls = _lasair_calls(utc_to_mjd_tai(start), utc_to_mjd_tai(end))
    try:
        if lasair_client is None:
            from lenssn.sources.lasair_rest import LasairRestSource

            lasair_client = LasairRestSource(config)._lasair()
        limit = config.lasair.api_limits.max_rows_per_query
        answers = [
            (which, kind, lasair_client.query(**args, limit=limit)) for which, kind, args in calls
        ]
    except Exception as exc:
        logger.warning("lasair counts failed: %s", exc)
        return BrokerCounts("lasair", False, note=note, error=f"{type(exc).__name__}: {exc}")

    tables = []
    for which in ("last", "first"):
        totals = next(rows for w, k, rows in answers if w == which and k == "total")
        classes = next(rows for w, k, rows in answers if w == which and k == "class")
        days = pd.DataFrame(totals, columns=["day", "n"]).rename(columns={"n": "objects"})
        if classes:
            wide = (
                pd.DataFrame(classes)
                .assign(cls=lambda f: f["cls"].fillna("NULL"))
                .pivot_table(index="day", columns="cls", values="n", aggfunc="sum", fill_value=0)
                .reset_index()
            )
            wide.columns.name = None
            days = days.merge(wide, on="day", how="left")
        class_columns = [c for c in days.columns if c not in ("day", "objects")]
        days[class_columns] = days[class_columns].fillna(0).astype("int64")
        days["no_sherlock_row"] = days["objects"] - days[class_columns].sum(axis=1)
        days.insert(0, "detection", which)
        days["day"] = [mjd_day_to_date(d).isoformat() for d in days["day"]]
        # Each object has exactly one first and one last day, so these sum.
        total = {"detection": which, "day": "whole window"}
        total.update({c: int(days[c].sum()) for c in days.columns if c not in total})
        tables.append(pd.concat([days, pd.DataFrame([total])], ignore_index=True))

    frame = pd.concat(tables, ignore_index=True)
    order = ["detection", "day", "objects"]
    rest = sorted(c for c in frame.columns if c not in order and c != "no_sherlock_row")
    frame = frame[[*order, *rest, "no_sherlock_row"]]
    counted = [*rest, "objects", "no_sherlock_row"]
    frame[counted] = frame[counted].fillna(0).astype("int64")
    return BrokerCounts("lasair", True, per_day=frame, note=note, cost=f"{len(calls)} calls")


# ---------------------------------------------------------------------------
# All three
# ---------------------------------------------------------------------------

COUNTERS = {
    "pittgoogle": count_pittgoogle,
    "fink": count_fink,
    "lasair": count_lasair,
}


def count_all(
    config: PipelineConfig, start: datetime, end: datetime, brokers: list[str]
) -> list[BrokerCounts]:
    unknown = [b for b in brokers if b not in COUNTERS]
    if unknown:
        raise AlertCountError(f"unknown broker(s) {unknown}; choose from {list(BROKERS)}")
    results = []
    for broker in brokers:
        logger.info("counting at %s", broker)
        results.append(COUNTERS[broker](config, start, end))
    return results
