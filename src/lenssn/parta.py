"""Part A: Set A from Lasair's objects, Pitt-Google's alerts and Sherlock.

For a window [T1, T2]:

A00  every object with an alert observed in [T1, T2] (Pitt-Google).
A0   the objects first detected between T1 - L and T2, last detected after
     T1 (Lasair, asked by condition, no ids sent), that are in A00. L is
     ``sherlock_filter.lookback_days``. Lasair's first detection can miss old
     alerts, so an object whose first alert (Pitt-Google's whole archive) is
     before T1 - L is removed.
A    A0 after the filters in ``sherlock_filter``. The detection count is each
     object's alerts observed up to T2, over the whole Pitt-Google archive.
     Objects without a Sherlock row are kept, with no class: Sherlock only
     removes classified contaminants.

When Pitt-Google cannot answer, Babamul's light curves (found by position)
give the count, and, for objects first detected before T1, whether they have
an alert in [T1, T2]. Lasair's times are TAI; T1 and T2 are UTC.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pandas as pd
from astropy.time import Time

from lenssn.logging_utils import get_logger
from lenssn.sources.base import SourceUnavailableError

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("parta")

#: Object ids sent to BigQuery in one count query.
IDS_PER_QUERY = 100_000

A00_SQL = """
SELECT oid AS diaObjectId, COUNT(DISTINCT sid) AS alerts_in_window
FROM ({union})
WHERE obs >= TIMESTAMP(@start) AND obs < TIMESTAMP(@end) AND oid != 0
GROUP BY oid
"""

COUNT_SQL = """
SELECT oid AS diaObjectId, COUNT(DISTINCT sid) AS alerts_to_t2, MIN(obs) AS first_alert_utc
FROM ({union})
WHERE oid IN UNNEST(@ids) AND obs <= TIMESTAMP(@t2)
GROUP BY oid
"""

OBJECT_COLUMNS = (
    "objects.diaObjectId, objects.ra, objects.decl, "
    "objects.firstDiaSourceMjdTai, objects.lastDiaSourceMjdTai, "
    "objects.nDiaSources, objects.glat, objects.tns_name"
)
SHERLOCK_COLUMNS = (
    "objects.diaObjectId, sherlock_classifications.classification, "
    "sherlock_classifications.separationArcsec"
)


def window(start_utc: datetime, end_utc: datetime) -> tuple[Time, Time]:
    """T1 and T2 as times (UTC)."""
    return Time(start_utc.astimezone(UTC)), Time(end_utc.astimezone(UTC))


def _union(cfg: PipelineConfig, pub_start: str, pub_end: str) -> str:
    from lenssn.alert_counts import PITTGOOGLE_TABLE_SQL, TAI_MINUS_UTC_S
    from lenssn.partb.pittgoogle import discover_table_windows, table_for_window

    tables = table_for_window(pub_start, pub_end, discover_table_windows(cfg))
    return "\n  UNION ALL".join(
        PITTGOOGLE_TABLE_SQL.format(
            tai_us=int(TAI_MINUS_UTC_S * 1e6),
            project=cfg.bigquery.source_project,
            dataset=cfg.bigquery.dataset,
            table=t,
        )
        for t in tables
    )


def a00(cfg: PipelineConfig, t1: Time, t2: Time) -> pd.DataFrame:
    """Every object with at least one alert observed in [T1, T2] (Pitt-Google)."""
    from lenssn import bq

    start, end = t1.utc.to_datetime(timezone=UTC), t2.utc.to_datetime(timezone=UTC)
    pub_start = start - timedelta(days=1)
    pub_end = end + timedelta(days=cfg.alert_counts.pittgoogle_publish_lag_days)
    ids = bq.run_query(
        A00_SQL.format(union=_union(cfg, pub_start.date().isoformat(), pub_end.date().isoformat())),
        config=cfg,
        params={
            "pub_start": pub_start.isoformat(),
            "pub_end": pub_end.isoformat(),
            "start": start.isoformat(),
            "end": end.isoformat(),
        },
        label="parta:A00",
    )
    ids["diaObjectId"] = ids["diaObjectId"].astype("int64")
    return ids


def lasair_query(
    cfg: PipelineConfig, selected: str, tables: str, conditions: str, call_limit: int
) -> tuple[pd.DataFrame, int]:
    """All rows of one Lasair query, page by page in object-id order; each page
    starts after the last id read, so no row is skipped or read twice even if
    Lasair's table changes between pages. Raises rather than cut the answer
    short."""
    from lenssn.sources.lasair_rest import LasairRestSource

    limits = cfg.lasair.api_limits
    page = min(limits.max_rows_per_call, limits.max_rows_per_query)
    lasair = LasairRestSource(cfg)._lasair()
    rows: list[dict[str, Any]] = []
    after = ""
    for call in range(call_limit):
        try:
            got = lasair.query(
                selected=selected,
                tables=tables,
                conditions=f"({conditions}){after} ORDER BY objects.diaObjectId",
                limit=page,
            )
        except Exception as exc:
            raise SourceUnavailableError(f"Lasair query failed: {exc}") from exc
        rows.extend(got)
        if got:
            after = f" AND objects.diaObjectId > {int(got[-1]['diaObjectId'])}"
        if len(got) < page:
            return pd.DataFrame(rows), call + 1
    raise SourceUnavailableError(
        f"Lasair has more than {len(rows):,} rows for this window "
        f"({call_limit} calls); shorten the window or raise "
        "sherlock_filter.lasair_call_limit"
    )


def count_to_t2(
    cfg: PipelineConfig, ids: list[int], t2: Time
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Each object's alerts observed up to T2, over Pitt-Google's whole archive.
    Objects with no alert found get 0."""
    from lenssn import bq
    from lenssn.alert_counts import _ledger_gib
    from lenssn.partb.pittgoogle import discover_table_windows

    started = time.perf_counter()
    gib_before = _ledger_gib(cfg)
    pub_start = min(str(w[0]) for w in discover_table_windows(cfg).values())
    end = t2.utc.to_datetime(timezone=UTC)
    pub_end = end + timedelta(days=cfg.alert_counts.pittgoogle_publish_lag_days)
    sql = COUNT_SQL.format(union=_union(cfg, pub_start, pub_end.date().isoformat()))
    found = []
    for i in range(0, len(ids), IDS_PER_QUERY):
        got = bq.run_query(
            sql,
            config=cfg,
            params={
                "ids": [int(x) for x in ids[i : i + IDS_PER_QUERY]],
                "t2": end.isoformat(),
                "pub_start": f"{pub_start}T00:00:00+00:00",
                "pub_end": pub_end.isoformat(),
            },
            label="parta:count to T2",
        )
        if not got.empty:
            found.append(got.astype({"diaObjectId": "int64"}))
    counts = pd.DataFrame({"diaObjectId": pd.Series(ids, dtype="int64")})
    if found:
        counts = counts.merge(pd.concat(found), on="diaObjectId", how="left")
    else:
        counts["alerts_to_t2"] = 0
    counts["alerts_to_t2"] = counts["alerts_to_t2"].fillna(0).astype("int64")
    counts["first_alert_mjd_tai"] = first_alert_mjd_tai(counts)
    info = {
        "broker": "Pitt-Google",
        "rule": f"alerts observed up to T2, over the whole archive (published {pub_start} "
        f"to {pub_end:%Y-%m-%d})",
        "queries": -(-len(ids) // IDS_PER_QUERY),
        "seconds": round(time.perf_counter() - started, 1),
        "bigquery_gib": round(_ledger_gib(cfg) - gib_before, 3),
    }
    return counts, info


def first_alert_mjd_tai(counts: pd.DataFrame) -> pd.Series:
    """The first alert's time (TAI MJD) from the count's ``first_alert_utc``."""
    from lenssn.alert_counts import TAI_MINUS_UTC_S

    if "first_alert_utc" not in counts.columns:
        return pd.Series(float("nan"), index=counts.index)
    ts = pd.to_datetime(counts["first_alert_utc"], utc=True)
    days = (ts - pd.Timestamp("1858-11-17", tz="UTC")) / pd.Timedelta(days=1)
    return days.astype(float) + TAI_MINUS_UTC_S / 86400.0


def babamul_counts(
    cfg: PipelineConfig, rows: pd.DataFrame, t1: Time, t2: Time
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The same count from Babamul: each object's alerts observed up to T2, and
    those inside [T1, T2]. Babamul holds the alerts that have stamps."""
    from lenssn import bulk

    started = time.perf_counter()
    frame = rows[["diaObjectId", "ra", "decl"]].rename(columns={"decl": "dec"})
    frame = frame.assign(diaObjectId=frame["diaObjectId"].astype("int64"))
    try:
        lc = bulk._babamul(cfg).fetch_lightcurves(frame)
    except Exception as exc:
        raise SourceUnavailableError(
            "Pitt-Google and Babamul are both unavailable for the detection count"
        ) from exc
    counts = frame[["diaObjectId"]].copy()
    counts["alerts_to_t2"] = 0
    counts["alerts_in_window"] = 0
    counts["first_alert_mjd_tai"] = float("nan")
    if not lc.empty:
        lc = lc.assign(diaObjectId=lc["diaObjectId"].astype("int64"))
        t = pd.to_numeric(lc["midpointMjdTai"], errors="coerce")
        up = t <= t2.tai.mjd
        for name, mask in (("alerts_to_t2", up), ("alerts_in_window", up & (t >= t1.tai.mjd))):
            n = lc[mask].groupby("diaObjectId")["diaSourceId"].nunique()
            counts[name] = counts["diaObjectId"].map(n).fillna(0).astype("int64")
        first = t[up].groupby(lc.loc[up, "diaObjectId"]).min()
        counts["first_alert_mjd_tai"] = counts["diaObjectId"].map(first).astype(float)
    info = {
        "broker": "Babamul",
        "rule": "alerts observed up to T2 (Babamul holds the alerts that have stamps)",
        "seconds": round(time.perf_counter() - started, 1),
        "bigquery_gib": 0.0,
    }
    return counts, info


def drop_old(
    rows: pd.DataFrame, a0_ids: set[int], lower_mjd: float
) -> tuple[pd.DataFrame, set[int], set[int]]:
    """Remove the objects whose first alert is before ``lower_mjd`` (TAI): Lasair's
    first detection left an older alert out. An object with no alert found stays."""
    if "first_alert_mjd_tai" not in rows.columns:
        return rows, a0_ids, set()
    first = pd.to_numeric(rows["first_alert_mjd_tai"], errors="coerce")
    old_mask = (first < lower_mjd - 1e-6).fillna(False).astype(bool)
    old = set(rows.loc[old_mask, "diaObjectId"].astype("int64"))
    return rows[~old_mask].copy(), a0_ids - old, old


def a0(
    cfg: PipelineConfig, t1: Time, t2: Time, a00_ids: pd.DataFrame | None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A0, one row per object: Lasair's object columns, its Sherlock row where
    there is one (``has_sherlock_row``), and ``alerts_to_t2``."""
    from lenssn.sources.lasair_rest import TABLES

    started = time.perf_counter()
    lookback = float(cfg.sherlock_filter.lookback_days)
    budget = cfg.sherlock_filter.lasair_call_limit
    cond = (
        f"objects.firstDiaSourceMjdTai >= {t1.tai.mjd - lookback} "
        f"AND objects.firstDiaSourceMjdTai <= {t2.tai.mjd} "
        f"AND objects.lastDiaSourceMjdTai >= {t1.tai.mjd}"
    )
    objs, calls1 = lasair_query(cfg, OBJECT_COLUMNS, "objects", cond, budget)
    sherlock, calls2 = lasair_query(cfg, SHERLOCK_COLUMNS, TABLES, cond, budget - calls1)
    if not objs.empty and objs["diaObjectId"].duplicated().any():
        raise SourceUnavailableError("Lasair's answer changed while it was being read; run again")
    lasair_seconds = round(time.perf_counter() - started, 1)
    if objs.empty:
        objs = pd.DataFrame(columns=[c.split(".")[1] for c in OBJECT_COLUMNS.split(", ")])
    objs["diaObjectId"] = objs["diaObjectId"].astype("int64")
    lasair_ids = set(objs["diaObjectId"])

    counts: pd.DataFrame | None = None
    count_info: dict[str, Any] = {}
    if a00_ids is not None:
        in_a00 = set(a00_ids["diaObjectId"].astype("int64"))
        a0_ids = lasair_ids & in_a00
        made_with = "Lasair (first detection), matched with A00 (Pitt-Google)"
    else:
        # Without A00: an object first detected inside [T1, T2] has its first alert
        # there; one first detected before T1 needs an alert in [T1, T2] in Babamul.
        counts, count_info = babamul_counts(cfg, objs, t1, t2)
        first = pd.to_numeric(objs["firstDiaSourceMjdTai"], errors="coerce")
        new = set(objs.loc[first >= t1.tai.mjd, "diaObjectId"])
        seen = set(counts.loc[counts["alerts_in_window"] > 0, "diaObjectId"])
        a0_ids = new | (lasair_ids & seen)
        made_with = "Lasair (first detection) and Babamul (alerts in the window)"

    rows = objs[objs["diaObjectId"].isin(a0_ids)].copy()
    if not sherlock.empty:
        sherlock["diaObjectId"] = sherlock["diaObjectId"].astype("int64")
        sherlock = sherlock.drop_duplicates("diaObjectId")
        rows = rows.merge(sherlock, on="diaObjectId", how="left")
        with_row = set(sherlock["diaObjectId"]) & a0_ids
    else:
        rows = rows.assign(classification=None, separationArcsec=None)
        with_row = set()
    rows["has_sherlock_row"] = rows["diaObjectId"].isin(with_row)

    if len(rows) and counts is None:
        try:
            counts, count_info = count_to_t2(cfg, sorted(a0_ids), t2)
        except Exception as exc:
            logger.warning("Pitt-Google count failed (%s): Babamul instead", type(exc).__name__)
            counts, count_info = babamul_counts(cfg, rows, t1, t2)
            count_info["note"] = "Pitt-Google was unavailable for the count"
    old: set[int] = set()
    if len(rows) and counts is not None:
        cols = ["diaObjectId", "alerts_to_t2", "first_alert_mjd_tai"]
        rows = rows.merge(counts[[c for c in cols if c in counts]], on="diaObjectId", how="left")
        rows["alerts_to_t2"] = rows["alerts_to_t2"].fillna(0).astype("int64")
        rows, a0_ids, old = drop_old(rows, a0_ids, t1.tai.mjd - lookback)
        with_row = with_row & a0_ids
    else:
        rows["alerts_to_t2"] = pd.Series(dtype="int64")

    summary = {
        "a0_objects": len(a0_ids),
        "a0_with_sherlock_row": len(with_row),
        "lasair_objects": len(lasair_ids),
        "a00_objects": len(a00_ids) if a00_ids is not None else None,
        "lasair_not_in_a00": len(lasair_ids - in_a00) if a00_ids is not None else None,
        "first_alert_before_window": len(old),
        "made_with": made_with,
        "lasair_calls": calls1 + calls2,
        "lasair_seconds": lasair_seconds,
        "count": count_info,
    }
    return rows, summary


def apply_filters(
    rows: pd.DataFrame, cfg: PipelineConfig
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """The ``sherlock_filter`` cuts, in order; a missing value fails a comparison,
    except where the rule keeps it."""
    v = cfg.sherlock_filter
    steps = []
    keep = rows

    def cut(label: str, mask: pd.Series) -> None:
        nonlocal keep
        before = len(keep)
        keep = keep[mask.reindex(keep.index).fillna(False).astype(bool)]
        steps.append({"filter": label, "removed": before - len(keep)})

    glat = pd.to_numeric(keep["glat"], errors="coerce")
    cut("|Galactic latitude|", glat.abs() > v.glat_abs_min)
    n = pd.to_numeric(keep["alerts_to_t2"], errors="coerce")
    cut("alerts up to T2", n >= v.n_dia_sources_min)
    if v.require_tns_null:
        cut("TNS name", keep["tns_name"].isna())
    if v.exclude_classifications:
        cls = keep["classification"]
        cut("Sherlock class", cls.isna() | ~cls.isin(list(v.exclude_classifications)))
    sep = pd.to_numeric(keep["separationArcsec"], errors="coerce")
    cut(
        "host separation",
        keep["separationArcsec"].isna()
        | ((sep >= v.host_sep_arcsec_min) & (sep <= v.host_sep_arcsec_max)),
    )
    return keep, steps


def build_seta(
    cfg: PipelineConfig, start_utc: datetime, end_utc: datetime
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Set A for the window [start_utc, end_utc], and a summary of each step."""
    from lenssn.associate import WINDOW_END, WINDOW_START
    from lenssn.sources.base import empty_candidates, normalise
    from lenssn.sources.lasair_rest import COLUMN_MAP

    started = time.perf_counter()
    t1, t2 = window(start_utc, end_utc)
    summary: dict[str, Any] = {"t1_utc": t1.isot, "t2_utc": t2.isot}
    try:
        t = time.perf_counter()
        ids: pd.DataFrame | None = a00(cfg, t1, t2)
        summary["a00_seconds"] = round(time.perf_counter() - t, 1)
    except Exception as exc:  # Pitt-Google down: Lasair and Babamul instead
        logger.warning("Pitt-Google A00 failed (%s): Babamul instead", type(exc).__name__)
        ids = None
        summary["a00_note"] = f"Pitt-Google unavailable ({type(exc).__name__})"
    rows, a0_summary = a0(cfg, t1, t2, ids)
    summary.update(a0_summary)
    kept, steps = apply_filters(rows, cfg) if len(rows) else (rows, [])
    summary["removed_by_filter"] = steps
    if kept.empty:
        frame = empty_candidates()
    else:
        frame = normalise(kept.rename(columns=COLUMN_MAP), source="lasair_rest")
        extra = kept[["diaObjectId", "alerts_to_t2", "has_sherlock_row"]].astype(
            {"diaObjectId": "int64"}
        )
        frame = frame.merge(extra, on="diaObjectId", how="left")
        frame[WINDOW_START] = float(t1.tai.mjd)  # alert times are TAI
        frame[WINDOW_END] = float(t2.tai.mjd)
    summary["seta_objects"] = len(frame)
    summary["kept_without_sherlock_row"] = (
        int((~frame["has_sherlock_row"].astype(bool)).sum()) if len(frame) else 0
    )
    summary["seconds"] = round(time.perf_counter() - started, 1)
    return frame, summary
