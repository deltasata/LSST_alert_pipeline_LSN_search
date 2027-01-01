"""Part C: light curves, forced photometry and postage stamps for Set B objects.

The detection list (light curves) and the stamps may come from different
brokers. A file already on disk is skipped, so an interrupted run can be
resumed.
"""

from __future__ import annotations

import collections
import io
import itertools
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from lenssn.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Sequence

    from lenssn.config import PipelineConfig

logger = get_logger("bulk")

PRODUCTS: tuple[str, ...] = ("lightcurves", "full", "forced")
ROUTES: tuple[str, ...] = ("pittgoogle", "fink", "alerce", "babamul")
#: Where the stamps can come from. Lasair and AMPEL serve images only here, so
#: they are stamp routes and not light-curve routes.
STAMP_ROUTES: tuple[str, ...] = ("pittgoogle", "fink", "lasair", "ampel", "alerce", "babamul")
#: Forced photometry: one row per measurement (ALeRCE route).
FORCED_COLUMNS = [
    "diaObjectId",
    "diaForcedSourceId",
    "midpointMjdTai",
    "band",
    "psfFlux",
    "psfFluxErr",
    "scienceFlux",
    "scienceFluxErr",
    "ra",
    "dec",
    "visit",
    "detector",
]

#: One row per detection; identical names and units (nJy) on every route.
LIGHTCURVE_COLUMNS = [
    "diaObjectId",
    "diaSourceId",
    "midpointMjdTai",
    "band",
    "psfFlux",
    "psfFluxErr",
    "apFlux",
    "apFluxErr",
    "scienceFlux",
    "scienceFluxErr",
    "snr",
    "ra",
    "dec",
]
#: Carried by the Pitt-Google route only: where each detection's alert file lives.
LOCATION_COLUMNS = ["publish_date", "schema_version"]

#: Alias kept for backward compatibility.
PHOTOMETRY_COLUMNS = ["diaObjectId", "diaSourceId", "midpointMjdTai", "ra", "dec", "band"]

#: The Fink names of :data:`LIGHTCURVE_COLUMNS`.
FINK_LIGHTCURVE_COLUMNS = ",".join(f"r:{c}" for c in LIGHTCURVE_COLUMNS)

#: The light-curve query, one branch per alert table; branches are joined with
#: UNION ALL into one query so a detection is never missed at a table boundary.
LIGHTCURVE_SQL = """
SELECT
  diaObject.diaObjectId     AS diaObjectId,
  diaSourceId               AS diaSourceId,
  diaSource.midpointMjdTai  AS midpointMjdTai,
  diaSource.band            AS band,
  diaSource.psfFlux         AS psfFlux,
  diaSource.psfFluxErr      AS psfFluxErr,
  diaSource.apFlux          AS apFlux,
  diaSource.apFluxErr       AS apFluxErr,
  diaSource.scienceFlux     AS scienceFlux,
  diaSource.scienceFluxErr  AS scienceFluxErr,
  diaSource.snr             AS snr,
  diaSource.ra              AS ra,
  diaSource.dec             AS dec,
  CAST(DATE(kafkaPublishTimestamp) AS STRING) AS publish_date,
  '{version}'               AS schema_version
FROM `{table}`
WHERE kafkaPublishTimestamp >= TIMESTAMP(@start_ts)
  AND kafkaPublishTimestamp <  TIMESTAMP(@end_ts)
  AND diaObject.diaObjectId IN UNNEST(@ids)
"""


def _mjd_to_iso(mjd: float) -> str:
    return (date(1858, 11, 17) + timedelta(days=int(mjd))).isoformat()


def _window(
    setb: pd.DataFrame, *, windows: dict[str, tuple[str, str]], full_history: bool = True
) -> tuple[str, str]:
    """Publish-date range (start, exclusive end) of the light-curve query.

    By default the whole archive, as given by ``windows`` (the table list
    from ``partb.pittgoogle.discover_table_windows``). The filter acts on the
    publish date, which can be months later than the observing date, so a
    range narrowed to Set B's recorded span (``full_history=False``) is
    cheaper to read but can truncate light curves.
    """
    if full_history:
        first_iso = min(window[0] for window in windows.values())
        last_iso = max(window[1] for window in windows.values())
        # The end bound is exclusive, so step one day past the final date.
        end = date.fromisoformat(last_iso) + timedelta(days=1)
        return first_iso, end.isoformat()
    first = float(pd.to_numeric(setb["firstDiaSourceMjdTai"], errors="coerce").min())
    last = float(pd.to_numeric(setb["lastDiaSourceMjdTai"], errors="coerce").max())
    return _mjd_to_iso(first - 1), _mjd_to_iso(last + 2)


def _ids(setb: pd.DataFrame) -> list[int]:
    return [int(i) for i in setb["diaObjectId"].drop_duplicates()]


# ---------------------------------------------------------------------------
# product 1: light curves
# ---------------------------------------------------------------------------


def lightcurves_pittgoogle(
    ids: list[int], *, config: PipelineConfig, start_iso: str, end_iso: str
) -> pd.DataFrame:
    """Light curves for ``ids`` from BigQuery: one query over every covering table.

    The cost is set by the columns read over the date window, not by the
    number of ids. Rows carry the publish date and schema version, which
    locate each detection's alert file.
    """
    from lenssn import bq
    from lenssn.partb.pittgoogle import discover_table_windows, table_for_window

    tables = table_for_window(start_iso, end_iso, discover_table_windows(config))
    project, dataset = config.bigquery.source_project, config.bigquery.dataset
    sql = "\nUNION ALL\n".join(
        LIGHTCURVE_SQL.format(table=f"{project}.{dataset}.{t}", version=t.replace("alerts_", ""))
        for t in tables
    )
    frame = bq.run_query(
        sql,
        config=config,
        params={"start_ts": start_iso, "end_ts": end_iso, "ids": ids},
        label="partc:lightcurves",
    )
    if frame.empty:
        return pd.DataFrame(columns=LIGHTCURVE_COLUMNS + LOCATION_COLUMNS)
    # The archive can hold the same alert twice.
    frame = frame.drop_duplicates("diaSourceId", ignore_index=True)
    return frame[LIGHTCURVE_COLUMNS + LOCATION_COLUMNS]


def lightcurves_fink(ids: list[int], *, broker: Any, chunk_size: int = 1000) -> pd.DataFrame:
    """Light curves for ``ids`` from Fink's per-detection endpoint, ~1000 ids per call."""
    history = broker.fetch_source_histories(
        ids, chunk_size=chunk_size, columns=FINK_LIGHTCURVE_COLUMNS
    )
    if history.empty:
        return pd.DataFrame(columns=LIGHTCURVE_COLUMNS)
    for column in LIGHTCURVE_COLUMNS:
        if column not in history.columns:
            history[column] = pd.NA
    out = history[LIGHTCURVE_COLUMNS].copy()
    for column in LIGHTCURVE_COLUMNS:
        if column not in ("band",):
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def lightcurves_alerce(ids: list[int], *, broker: Any) -> pd.DataFrame:
    """Light curves for ``ids`` from ALeRCE, in one query.

    ``has_stamp`` is ALeRCE's own flag for whether it keeps the images.
    """
    frame = broker.fetch_lightcurves(ids)
    if frame.empty:
        return pd.DataFrame(columns=[*LIGHTCURVE_COLUMNS, "has_stamp"])
    return frame[[*LIGHTCURVE_COLUMNS, "has_stamp"]].sort_values(
        ["diaObjectId", "midpointMjdTai"], ignore_index=True
    )


def lightcurves_babamul(setb: pd.DataFrame, *, broker: Any) -> pd.DataFrame:
    """Light curves from Babamul, found by the objects' positions.

    Needs ``ra`` and ``dec`` on Set B. Besides the shared columns, each row
    carries Babamul's own flags for the alert (``babamul_star``,
    ``babamul_rock``, ``babamul_hosted``, ...).
    """
    for column in ("ra", "dec"):
        if column not in setb.columns:
            raise ValueError(f"the Babamul light-curve route needs {column!r} on Set B")
    frame = broker.fetch_lightcurves(setb[["diaObjectId", "ra", "dec"]])
    return frame.sort_values(["diaObjectId", "midpointMjdTai"], ignore_index=True)


def download_forced_photometry(
    setb: pd.DataFrame,
    *,
    config: PipelineConfig,
    out_dir: Path,
    force: bool = False,
    broker: Any = None,
) -> Path:
    """Forced photometry for every Set B object, from ALeRCE, as one parquet.

    Not every object has any: Rubin makes forced measurements only for some
    objects and dates.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "forced_photometry_alerce.parquet"
    if destination.is_file() and not force:
        logger.info("forced photometry already present: %s (use --force)", destination)
        return destination
    ids = _ids(setb)
    started = time.perf_counter()
    frame = (broker or _alerce(config)).fetch_forced_photometry(ids)
    frame = (
        frame[FORCED_COLUMNS].sort_values(["diaObjectId", "midpointMjdTai"], ignore_index=True)
        if not frame.empty
        else pd.DataFrame(columns=FORCED_COLUMNS)
    )
    logger.info(
        "forced photometry via alerce: %d measurements for %d of %d objects in %.0f s",
        len(frame),
        frame["diaObjectId"].nunique() if not frame.empty else 0,
        len(ids),
        time.perf_counter() - started,
    )
    frame.to_parquet(destination, index=False)
    return destination


def download_lightcurves(
    setb: pd.DataFrame,
    *,
    config: PipelineConfig,
    out_dir: Path,
    route: str | None = None,
    force: bool = False,
    broker: Any = None,
) -> Path:
    """Multi-band light curves for every Set B object, as one parquet."""
    route = route or config.partc.lightcurve_route
    _check_route(route)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / f"lightcurves_{route}.parquet"
    if destination.is_file() and not force:
        logger.info("light curves already present: %s (use --force to refetch)", destination)
        return destination

    ids = _ids(setb)
    started = time.perf_counter()
    if route == "pittgoogle":
        from lenssn.partb.pittgoogle import discover_table_windows

        start_iso, end_iso = _window(
            setb,
            windows=discover_table_windows(config),
            full_history=config.partc.full_history,
        )
        frame = lightcurves_pittgoogle(ids, config=config, start_iso=start_iso, end_iso=end_iso)
    elif route == "alerce":
        frame = lightcurves_alerce(ids, broker=broker or _alerce(config))
    elif route == "babamul":
        frame = lightcurves_babamul(setb, broker=broker or _babamul(config))
    else:
        frame = lightcurves_fink(
            ids, broker=broker or _fink(config), chunk_size=config.partc.fink_chunk_size
        )
    logger.info(
        "light curves via %s: %d detections for %d of %d objects in %.0f s",
        route,
        len(frame),
        frame["diaObjectId"].nunique() if not frame.empty else 0,
        len(ids),
        time.perf_counter() - started,
    )
    frame.to_parquet(destination, index=False)
    return destination


# ---------------------------------------------------------------------------
# product 2: full alerts -- records and the stamp series
# ---------------------------------------------------------------------------


def stamp_path(out_dir: Path, dia_object_id: int, dia_source_id: int, suffix: str = ".npz") -> Path:
    """Path of one detection's stamp file.

    Files are spread over sub-directories named by the last three digits of
    the object id, to keep directories small.
    """
    shard = f"{int(dia_object_id) % 1000:03d}"
    return Path(out_dir) / shard / f"{dia_object_id}_{dia_source_id}{suffix}"


#: Alias kept for backward compatibility.
cutout_path = stamp_path


def choose_epochs(detections: pd.DataFrame, epochs_per_object: int | str) -> pd.DataFrame:
    """Which detections get stamps: ``"all"``, or the first N of each object."""
    ordered = detections.sort_values(["diaObjectId", "midpointMjdTai"])
    if epochs_per_object == "all":
        return ordered
    return ordered.groupby("diaObjectId", as_index=False).head(int(epochs_per_object))


def _write_stamps(destination: Path, planes: dict[str, Any], **scalars: Any) -> None:
    """Write to a temporary name, then rename: a half-written file is never
    taken for a finished one on resume."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **scalars, **planes)
    temporary.replace(destination)


def stamps_fink(
    detections: pd.DataFrame,
    *,
    broker: Any,
    out_dir: Path,
    max_workers: int = 8,
    force: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Science/template/difference stamps for every detection, from Fink.

    One call per detection returns all three planes. A detection that still
    fails after the broker's retries is counted and skipped.
    """
    out_dir = Path(out_dir)
    stats: dict[str, Any] = {"requested": 0, "written": 0, "skipped": 0, "failed": 0}
    todo = []
    for row in detections.itertuples(index=False):
        stats["requested"] += 1
        destination = stamp_path(out_dir, int(row.diaObjectId), int(row.diaSourceId))
        if destination.is_file() and not force:
            stats["skipped"] += 1
            continue
        todo.append((row, destination))

    reasons: collections.Counter[str] = collections.Counter()

    def one(item: tuple[Any, Path]) -> bool:
        row, destination = item
        try:
            cutout = broker.fetch_cutouts(int(row.diaSourceId))
        except Exception as exc:  # one failed stamp must not end the run
            status = getattr(exc, "status", None)
            reasons[
                "broker error, worth re-running"
                if status is None or status >= 500
                else f"broker has no stamp (HTTP {status})"
            ] += 1
            logger.warning("stamps failed for %s: %s", int(row.diaSourceId), exc)
            return False
        planes = {
            name: getattr(cutout, name)
            for name in ("science", "template", "difference")
            if getattr(cutout, name) is not None
        }
        if not planes:
            # Fink answers HTTP 200 with an empty body for an unknown alert.
            reasons["broker has no image for this alert"] += 1
            return False
        _write_stamps(
            destination,
            planes,
            diaObjectId=int(row.diaObjectId),
            diaSourceId=int(row.diaSourceId),
            midpointMjdTai=float(row.midpointMjdTai),
            band=str(row.band),
        )
        return True

    started = time.perf_counter()
    iterator: Any
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        iterator = pool.map(one, todo)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, total=len(todo), desc="stamps", unit="det")
        for ok in iterator:
            stats["written" if ok else "failed"] += 1
    stats["seconds"] = round(time.perf_counter() - started, 1)
    if reasons:
        stats["failure_reasons"] = dict(reasons)
        logger.warning(
            "%d stamp(s) not written: %s -- re-running the same command retries only these",
            stats["failed"],
            dict(reasons),
        )
    logger.info("stamps via fink: %s", stats)
    return stats


def stamps_pittgoogle(
    detections: pd.DataFrame,
    *,
    config: PipelineConfig,
    out_dir: Path,
    max_workers: int = 8,
    force: bool = False,
    progress: bool = True,
    keep_avro: bool = True,
) -> dict[str, Any]:
    """The whole alert file for every detection, from Pitt-Google's bucket.

    Each file holds the alert as Rubin issued it: the detection record, the
    object record, the detection history, forced photometry, and the three
    stamps. The stamps are extracted to the same ``.npz`` layout as the other
    routes; with ``keep_avro`` the file itself is kept beside it.

    Needs ``publish_date`` and ``schema_version`` on ``detections``; the
    Pitt-Google light curves carry them. The bucket is requester-pays: the
    caller's project is billed, and its service account needs the "Service
    Usage Consumer" role on that project.
    """
    from lenssn.pools.pittgoogle import download_alert_avro, planes_from_avro

    out_dir = Path(out_dir)
    for column in LOCATION_COLUMNS:
        if column not in detections.columns:
            raise ValueError(
                f"detections lack {column!r}; fetch the light curves through the "
                f"pittgoogle route first -- they carry where each alert file lives"
            )
    stats: dict[str, Any] = {"requested": 0, "written": 0, "skipped": 0, "failed": 0}
    todo = []
    for row in detections.itertuples(index=False):
        stats["requested"] += 1
        destination = stamp_path(out_dir, int(row.diaObjectId), int(row.diaSourceId))
        if destination.is_file() and not force:
            stats["skipped"] += 1
            continue
        todo.append((row, destination))

    def fetch(row: Any) -> bytes:
        return download_alert_avro(
            config,
            schema_version=str(row.schema_version),
            publish_date=str(row.publish_date),
            dia_object_id=int(row.diaObjectId),
            dia_source_id=int(row.diaSourceId),
        )

    # Fetch one file before starting the pool, so that a credentials or
    # permission problem stops the run at once instead of failing per detection.
    if todo:
        try:
            first_raw: bytes | None = fetch(todo[0][0])
        except PermissionError:
            raise
        except Exception as exc:
            logger.warning("alert file failed for %s: %s", int(todo[0][0].diaSourceId), exc)
            first_raw = None
    else:
        first_raw = None

    def one(item: tuple[Any, Path]) -> bool:
        row, destination = item
        try:
            raw = first_raw if (item is todo[0] and first_raw is not None) else fetch(row)
        except PermissionError:
            raise
        except Exception as exc:
            logger.warning("alert file failed for %s: %s", int(row.diaSourceId), exc)
            return False
        planes = planes_from_avro(raw)
        if keep_avro:
            avro_path = destination.with_suffix(".avro")
            avro_path.parent.mkdir(parents=True, exist_ok=True)
            avro_path.write_bytes(raw)
        if not planes:
            return False
        _write_stamps(
            destination,
            planes,
            diaObjectId=int(row.diaObjectId),
            diaSourceId=int(row.diaSourceId),
            midpointMjdTai=float(row.midpointMjdTai),
            band=str(row.band),
        )
        return True

    started = time.perf_counter()
    iterator: Any
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        iterator = pool.map(one, todo)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, total=len(todo), desc="alert files", unit="det")
        for ok in iterator:
            stats["written" if ok else "failed"] += 1
    stats["seconds"] = round(time.perf_counter() - started, 1)
    logger.info("alert files via pittgoogle: %s", stats)
    return stats


def lasair_suspects(chosen: pd.DataFrame, lacking: pd.DataFrame) -> pd.DataFrame:
    """The alerts whose Lasair image cannot be trusted.

    Where Lasair has no image for an alert, the file it serves for the same
    object's next alert holds the images of the lacking alert, with nothing in
    the answer to show it. Returns those next alerts.
    """
    if lacking.empty:
        return chosen.iloc[0:0]
    ordered = chosen.sort_values(["diaObjectId", "midpointMjdTai"])
    # Whole numbers that may be empty: a plain shift turns 18-digit ids into
    # decimals, which hold only about 16 digits.
    ids = ordered["diaSourceId"].astype("Int64")
    following = ids.groupby(ordered["diaObjectId"]).shift(-1)
    is_lacking = ordered["diaSourceId"].isin(set(lacking["diaSourceId"]))
    suspect_ids = set(following[is_lacking].dropna().astype("int64"))
    suspect_ids -= set(lacking["diaSourceId"])
    return ordered[ordered["diaSourceId"].isin(suspect_ids)]


def _lasair_gaps(stamps_dir: Path, lacking: Sequence[int]) -> set[int]:
    """The alerts Lasair had no image for, in this pass and in earlier ones.

    Kept beside the stamps: once a gap has been filled from the second broker,
    Lasair is not asked for it again and would no longer report it, although
    its file for the next alert is still wrong.
    """
    record = Path(stamps_dir) / "lasair_lacking.json"
    gaps = {int(a) for a in lacking}
    if record.is_file():
        gaps |= {int(a) for a in json.loads(record.read_text())}
    if gaps:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(sorted(gaps)))
    return gaps


def _is_lasair_file(path: Path) -> bool:
    """True for a stamp file made from Lasair's images (no ``source`` in it)."""
    if not path.is_file():
        return False
    with np.load(path) as stamps:
        return "source" not in stamps.files


def stamps_lasair(
    detections: pd.DataFrame,
    *,
    client: Any,
    out_dir: Path,
    max_workers: int = 16,
    give_up_after: int = 50,
    force: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Science/template/difference stamps for every detection, from Lasair's links.

    Three small downloads per detection, on connections that stay open. A
    detection Lasair holds no image for is counted with that reason. If Lasair
    refuses (HTTP 401, 403 or 429), or gives no answer for ``give_up_after``
    detections in a row (0: never), no further image is requested; a re-run
    resumes from there.
    """
    from lenssn.lasair_stamps import LasairRefusedError, LasairStampError

    out_dir = Path(out_dir)
    stats: dict[str, Any] = {"requested": 0, "written": 0, "skipped": 0, "failed": 0}
    todo = []
    for row in detections.itertuples(index=False):
        stats["requested"] += 1
        destination = stamp_path(out_dir, int(row.diaObjectId), int(row.diaSourceId))
        if destination.is_file() and not force:
            stats["skipped"] += 1
            continue
        todo.append((row, destination))

    reasons: collections.Counter[str] = collections.Counter()
    lacking_ids: list[int] = []
    refused = threading.Event()
    silent = threading.Event()
    in_a_row = itertools.count(1)  # detections without an answer since the last answer

    def one(item: tuple[Any, Path]) -> bool:
        nonlocal in_a_row
        row, destination = item
        if refused.is_set():
            reasons["not asked for: Lasair had refused"] += 1
            return False
        if silent.is_set():
            reasons["not asked for: Lasair had stopped answering"] += 1
            return False
        try:
            planes = client.fetch_triplet(int(row.diaSourceId))
        except LasairRefusedError as exc:
            if not refused.is_set():
                logger.error("Lasair refused (%s); no further images will be asked for", exc)
            refused.set()
            reasons[f"Lasair refused (HTTP {exc.status})"] += 1
            return False
        except LasairStampError as exc:
            if exc.missing:
                in_a_row = itertools.count(1)
                reasons["Lasair has no image for this alert"] += 1
                lacking_ids.append(int(row.diaSourceId))
            elif exc.status is None or exc.status >= 500:
                reasons["Lasair error, worth re-running"] += 1
                if next(in_a_row) == give_up_after:
                    logger.error("Lasair gave no answer %d times in a row; stopping", give_up_after)
                    silent.set()
            else:
                reasons[f"Lasair HTTP {exc.status}"] += 1
            logger.warning("stamps failed for %s: %s", int(row.diaSourceId), exc)
            return False
        in_a_row = itertools.count(1)
        _write_stamps(
            destination,
            planes,
            diaObjectId=int(row.diaObjectId),
            diaSourceId=int(row.diaSourceId),
            midpointMjdTai=float(row.midpointMjdTai),
            band=str(row.band),
        )
        return True

    started = time.perf_counter()
    iterator: Any
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        iterator = pool.map(one, todo)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, total=len(todo), desc="stamps", unit="det")
        for ok in iterator:
            stats["written" if ok else "failed"] += 1
    stats["seconds"] = round(time.perf_counter() - started, 1)
    stats["refused"] = refused.is_set()
    if reasons:
        stats["failure_reasons"] = dict(reasons)
        stats["lacking_alerts"] = sorted(lacking_ids)
        logger.warning(
            "%d stamp(s) not written: %s -- re-running the same command retries only these",
            stats["failed"],
            dict(reasons),
        )
    logger.info("stamps via lasair: %s", stats)
    return stats


def stamps_ampel(
    detections: pd.DataFrame,
    *,
    client: Any,
    out_dir: Path,
    max_workers: int = 4,
    force: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Science/template/difference stamps for every detection, from AMPEL's archive.

    One request per detection. A detection AMPEL does not hold is counted with
    that reason. If AMPEL refuses (HTTP 401, 403 or 429) no further alert is
    requested; a re-run resumes from there.
    """
    from lenssn.ampel_stamps import AmpelRefusedError, AmpelStampError

    out_dir = Path(out_dir)
    stats: dict[str, Any] = {"requested": 0, "written": 0, "skipped": 0, "failed": 0}
    todo = []
    for row in detections.itertuples(index=False):
        stats["requested"] += 1
        destination = stamp_path(out_dir, int(row.diaObjectId), int(row.diaSourceId))
        if destination.is_file() and not force:
            stats["skipped"] += 1
            continue
        todo.append((row, destination))

    reasons: collections.Counter[str] = collections.Counter()
    lacking_ids: list[int] = []
    refused = threading.Event()

    def one(item: tuple[Any, Path]) -> bool:
        row, destination = item
        if refused.is_set():
            reasons["not asked for: AMPEL had refused"] += 1
            return False
        try:
            planes = client.fetch_triplet(int(row.diaSourceId))
        except AmpelRefusedError as exc:
            if not refused.is_set():
                logger.error("AMPEL refused (%s); no further alerts will be asked for", exc)
            refused.set()
            reasons[f"AMPEL refused (HTTP {exc.status})"] += 1
            return False
        except AmpelStampError as exc:
            if exc.missing:
                reasons["AMPEL has no image for this alert"] += 1
                lacking_ids.append(int(row.diaSourceId))
            elif exc.status is None or exc.status >= 500:
                reasons["AMPEL error, worth re-running"] += 1
            else:
                reasons[f"AMPEL HTTP {exc.status}"] += 1
            logger.warning("stamps failed for %s: %s", int(row.diaSourceId), exc)
            return False
        _write_stamps(
            destination,
            planes,
            diaObjectId=int(row.diaObjectId),
            diaSourceId=int(row.diaSourceId),
            midpointMjdTai=float(row.midpointMjdTai),
            band=str(row.band),
        )
        return True

    started = time.perf_counter()
    iterator: Any
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        iterator = pool.map(one, todo)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, total=len(todo), desc="stamps", unit="det")
        for ok in iterator:
            stats["written" if ok else "failed"] += 1
    stats["seconds"] = round(time.perf_counter() - started, 1)
    stats["refused"] = refused.is_set()
    if reasons:
        stats["failure_reasons"] = dict(reasons)
        stats["lacking_alerts"] = sorted(lacking_ids)
        logger.warning(
            "%d stamp(s) not written: %s -- re-running the same command retries only these",
            stats["failed"],
            dict(reasons),
        )
    logger.info("stamps via ampel: %s", stats)
    return stats


def stamps_alerce(
    detections: pd.DataFrame,
    *,
    broker: Any,
    out_dir: Path,
    extra_layers: bool = True,
    max_alerts: int = 0,
    force: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Science/template/difference stamps for every detection, from ALeRCE.

    Three requests per detection, one after another at the pace set in
    ``pool.alerce``: ALeRCE answers HTTP 429 for about five minutes after too
    many requests. The route therefore suits a small set, or the few
    detections another broker lacks; it raises ``ValueError`` when more than
    ``max_alerts`` detections would be fetched (0 means no limit).

    ALeRCE's files also hold the uncertainty image, the mask and the PSF
    image; with ``extra_layers`` they are kept beside the three stamps
    (``science_uncertainty``, ``science_mask``, ``science_psf``, ...).
    """
    from lenssn.pools.base import PoolUnavailableError

    out_dir = Path(out_dir)
    stats: dict[str, Any] = {"requested": 0, "written": 0, "skipped": 0, "failed": 0}
    todo = []
    for row in detections.itertuples(index=False):
        stats["requested"] += 1
        destination = stamp_path(out_dir, int(row.diaObjectId), int(row.diaSourceId))
        if destination.is_file() and not force:
            stats["skipped"] += 1
            continue
        todo.append((row, destination))
    if max_alerts and len(todo) > max_alerts:
        raise ValueError(
            f"the ALeRCE stamp route would fetch {len(todo):,} alerts, over the "
            f"{max_alerts:,} it is set to allow (partc.alerce_max_alerts_per_run). Each "
            f"alert is three requests and ALeRCE limits requests per network address. "
            f"Use --route lasair for a whole Set B, or --max-objects for a sample."
        )

    reasons: collections.Counter[str] = collections.Counter()
    started = time.perf_counter()
    iterator: Any = todo
    if progress:
        from tqdm import tqdm

        iterator = tqdm(todo, desc="stamps", unit="det")
    stopped = False
    for row, destination in iterator:
        if stopped:
            reasons["not asked for: ALeRCE had closed"] += 1
            stats["failed"] += 1
            continue
        try:
            planes = broker.fetch_stamp_planes(
                int(row.diaObjectId), int(row.diaSourceId), extra_layers=extra_layers
            )
        except PoolUnavailableError as exc:
            status = getattr(exc, "status", None)
            if status == 429:
                stopped = True
                reasons["ALeRCE closed: too many requests (HTTP 429)"] += 1
                logger.error("ALeRCE stayed closed (%s); no further images asked for", exc)
            elif status == 404:
                reasons["ALeRCE has no image for this alert"] += 1
            elif status is None or status >= 500:
                reasons["ALeRCE error, worth re-running"] += 1
            else:
                reasons[f"ALeRCE HTTP {status}"] += 1
            stats["failed"] += 1
            continue
        _write_stamps(
            destination,
            planes,
            diaObjectId=int(row.diaObjectId),
            diaSourceId=int(row.diaSourceId),
            midpointMjdTai=float(row.midpointMjdTai),
            band=str(row.band),
            source="alerce",
        )
        stats["written"] += 1
    stats["seconds"] = round(time.perf_counter() - started, 1)
    stats["refused"] = stopped
    if reasons:
        stats["failure_reasons"] = dict(reasons)
        logger.warning(
            "%d stamp(s) not written: %s -- re-running the same command retries only these",
            stats["failed"],
            dict(reasons),
        )
    logger.info("stamps via alerce: %s", stats)
    return stats


def stamps_babamul(
    detections: pd.DataFrame,
    *,
    broker: Any,
    out_dir: Path,
    batch_size: int = 100,
    max_workers: int = 2,
    extra_layers: bool = True,
    force: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Science/template/difference stamps for every detection, from Babamul.

    ``batch_size`` detections go in each request (Babamul allows 100), and
    ``max_workers`` requests are in flight at once. Babamul's files are the
    complete Rubin stamps: with ``extra_layers`` the uncertainty image, the
    mask and the PSF image are kept beside each stamp
    (``science_uncertainty``, ``science_mask``, ``science_psf``, ...).
    A detection missing from Babamul's answer is counted with that reason.
    """
    out_dir = Path(out_dir)
    stats: dict[str, Any] = {"requested": 0, "written": 0, "skipped": 0, "failed": 0}
    todo = []
    for row in detections.itertuples(index=False):
        stats["requested"] += 1
        destination = stamp_path(out_dir, int(row.diaObjectId), int(row.diaSourceId))
        if destination.is_file() and not force:
            stats["skipped"] += 1
            continue
        todo.append((row, destination))
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    reasons: collections.Counter[str] = collections.Counter()
    refused = threading.Event()

    def one(batch: list[tuple[Any, Path]]) -> int:
        if refused.is_set():
            reasons["not asked for: Babamul had refused"] += len(batch)
            return 0
        try:
            found = broker.fetch_stamp_batch(
                [int(row.diaSourceId) for row, _ in batch], extra_layers=extra_layers
            )
        except Exception as exc:
            status = getattr(exc, "status", None)
            if status in (401, 403, 429):
                refused.set()
                reasons[f"Babamul refused (HTTP {status})"] += len(batch)
                logger.error("Babamul refused (%s); no further stamps asked for", exc)
            else:
                reasons["Babamul error, worth re-running"] += len(batch)
                logger.warning("stamp request for %d alerts failed: %s", len(batch), exc)
            return 0
        written = 0
        for row, destination in batch:
            planes = found.get(int(row.diaSourceId))
            if planes is None:
                reasons["Babamul has no image for this alert"] += 1
                continue
            _write_stamps(
                destination,
                planes,
                diaObjectId=int(row.diaObjectId),
                diaSourceId=int(row.diaSourceId),
                midpointMjdTai=float(row.midpointMjdTai),
                band=str(row.band),
                source="babamul",
            )
            written += 1
        return written

    started = time.perf_counter()
    iterator: Any
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        iterator = pool.map(one, batches)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, total=len(batches), desc="stamps", unit="request")
        for written in iterator:
            stats["written"] += written
    stats["failed"] = len(todo) - stats["written"]
    stats["seconds"] = round(time.perf_counter() - started, 1)
    stats["refused"] = refused.is_set()
    if reasons:
        stats["failure_reasons"] = dict(reasons)
        logger.warning(
            "%d stamp(s) not written: %s -- re-running the same command retries only these",
            stats["failed"],
            dict(reasons),
        )
    logger.info("stamps via babamul: %s", stats)
    return stats


def records_fink(ids: list[int], *, broker: Any, chunk_size: int = 1000) -> pd.DataFrame:
    """Every field of every detection (Rubin's ~104 plus Fink's outputs), from Fink."""
    frame = broker.fetch_source_histories(ids, chunk_size=chunk_size, columns="*")
    if frame.empty:
        return frame
    # Parquet cannot hold mixed-type columns (e.g. booleans and 'nan'): columns
    # that are fully numeric stay numeric, the rest become text.
    for column in frame.columns:
        if frame[column].dtype == object:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = (
                numeric
                if numeric.notna().sum() == frame[column].notna().sum()
                else frame[column].astype(str)
            )
    return frame


def download_full_alerts(
    setb: pd.DataFrame,
    *,
    config: PipelineConfig,
    out_dir: Path,
    route: str | None = None,
    lightcurve_route: str | None = None,
    max_objects: int | None = None,
    epochs_per_object: int | str | None = None,
    force: bool = False,
    progress: bool = True,
    broker: Any = None,
    stamp_client: Any = None,
    alerce_broker: Any = None,
    babamul_broker: Any = None,
    on_fallback: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Light curves, full records and the stamp series for Set B.

    ``lightcurve_route`` supplies the detection list and ``route`` the stamps;
    they may be different brokers. A stamp the broker cannot serve is counted
    as failed and the run continues.

    ``max_objects`` limits the run to the first N objects of Set B.
    ``epochs_per_object`` is ``"all"`` or an integer for the first N
    detections of each object. ``on_fallback`` is called with the number of
    alerts about to be fetched from the second broker, which is much slower.
    Returns the run's statistics, also written to ``manifest.json``.
    """
    route = route or config.partc.full_route
    if route not in STAMP_ROUTES:
        raise ValueError(f"unknown Part C stamp route {route!r}; known: {STAMP_ROUTES}")
    lightcurve_route = lightcurve_route or config.partc.lightcurve_route
    _check_route(lightcurve_route)
    epochs = config.partc.epochs_per_object if epochs_per_object is None else epochs_per_object
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subset = setb if max_objects is None else setb.head(max_objects)
    ids = _ids(subset)
    stats: dict[str, Any] = {
        "stamp_route": route,
        "lightcurve_route": lightcurve_route,
        "objects": len(ids),
        "epochs_per_object": epochs,
    }

    # 1. the detection list, from the light-curve route
    lc_path = download_lightcurves(
        subset,
        config=config,
        out_dir=out_dir,
        route=lightcurve_route,
        force=force,
        broker=broker,
    )
    # The light-curve file on disk may cover more objects than this run asks
    # for; keep only this run's objects.
    lightcurves = pd.read_parquet(lc_path)
    lightcurves = lightcurves[lightcurves["diaObjectId"].astype("int64").isin(ids)]
    stats["detections"] = len(lightcurves)

    # 2. the full per-detection records
    if route == "fink" or lightcurve_route == "fink":
        records = records_fink(
            ids, broker=broker or _fink(config), chunk_size=config.partc.fink_chunk_size
        )
        records_path = out_dir / "records_fink.parquet"
        records.to_parquet(records_path, index=False)
        stats["record_fields"] = int(records.shape[1])
    # On the Pitt-Google stamp route the records are inside the alert files.

    # 3. the stamp series
    chosen = choose_epochs(lightcurves, epochs)
    stamps_dir = out_dir / f"stamps_{route}"
    if route == "fink":
        stats["stamps"] = stamps_fink(
            chosen,
            broker=broker or _fink(config),
            out_dir=stamps_dir,
            max_workers=config.partc.max_workers,
            force=force,
            progress=progress,
        )
    elif route == "lasair":
        from lenssn.lasair_stamps import LasairStampClient

        stats["stamps"] = stamps_lasair(
            chosen,
            client=stamp_client or LasairStampClient.from_config(config),
            out_dir=stamps_dir,
            max_workers=config.partc.lasair_max_workers,
            give_up_after=config.partc.lasair_give_up_after,
            force=force,
            progress=progress,
        )
        # Alerts Lasair has no image for are fetched from a second broker into
        # the same folder; each such file records source="alerce".
        gaps = _lasair_gaps(stamps_dir, stats["stamps"].get("lacking_alerts", []))
        if gaps and config.partc.lasair_fallback != "alerce":
            logger.warning(
                "Lasair lacks %d alert(s) and no second broker is set (partc.lasair_fallback). "
                "Lasair's image for the NEXT alert of each such object is known to be wrong.",
                len(gaps),
            )
        if gaps and config.partc.lasair_fallback == "alerce":
            missing = chosen[
                [
                    not stamp_path(stamps_dir, int(o), int(s)).is_file()
                    for o, s in zip(chosen["diaObjectId"], chosen["diaSourceId"], strict=True)
                ]
            ]
            # Lasair's file for the alert that follows a lacking one holds the
            # wrong images (see lasair_suspects): delete those files and fetch
            # the alerts from the second broker. Only alerts Lasair reported
            # as lacking count; one missing after a refusal or an error says
            # nothing about its neighbour.
            suspects = lasair_suspects(chosen, chosen[chosen["diaSourceId"].isin(gaps)])
            files = [
                stamp_path(stamps_dir, int(o), int(s))
                for o, s in zip(suspects["diaObjectId"], suspects["diaSourceId"], strict=True)
            ]
            suspects = suspects[np.array([_is_lasair_file(f) for f in files], dtype=bool)]
            for o, s in zip(suspects["diaObjectId"], suspects["diaSourceId"], strict=True):
                stamp_path(stamps_dir, int(o), int(s)).unlink()
            stats["lasair_suspect_alerts"] = len(suspects)
            if len(suspects):
                logger.warning(
                    "%d alert(s) follow one Lasair lacks; Lasair's images for them are "
                    "not trusted and are refetched from ALeRCE",
                    len(suspects),
                )
            missing = pd.concat([missing, suspects], ignore_index=True)
            try:
                if len(missing):
                    if on_fallback is not None:
                        on_fallback(len(missing))
                    stats["stamps_fallback_alerce"] = stamps_alerce(
                        missing,
                        broker=alerce_broker or _alerce(config),
                        out_dir=stamps_dir,
                        extra_layers=config.partc.alerce_extra_layers,
                        max_alerts=config.partc.alerce_max_alerts_per_run,
                        force=force,
                        progress=progress,
                    )
            except Exception as exc:  # the fallback must not cost the main run
                logger.warning("ALeRCE fallback for %d alerts failed: %s", len(missing), exc)
                stats["stamps_fallback_alerce"] = {"error": str(exc)[:200]}
    elif route == "ampel":
        from lenssn.ampel_stamps import AmpelStampClient

        stats["stamps"] = stamps_ampel(
            chosen,
            client=stamp_client or AmpelStampClient.from_config(config),
            out_dir=stamps_dir,
            max_workers=config.partc.ampel_max_workers,
            force=force,
            progress=progress,
        )
    elif route == "babamul":
        settings = config.pool.babamul
        stats["stamps"] = stamps_babamul(
            chosen,
            broker=babamul_broker or _babamul(config),
            out_dir=stamps_dir,
            batch_size=settings.stamps_per_request,
            max_workers=settings.max_workers,
            extra_layers=config.partc.alerce_extra_layers,
            force=force,
            progress=progress,
        )
    elif route == "alerce":
        stats["stamps"] = stamps_alerce(
            chosen,
            broker=alerce_broker or _alerce(config),
            out_dir=stamps_dir,
            extra_layers=config.partc.alerce_extra_layers,
            max_alerts=config.partc.alerce_max_alerts_per_run,
            force=force,
            progress=progress,
        )
    else:
        stats["stamps"] = stamps_pittgoogle(
            chosen,
            config=config,
            out_dir=stamps_dir,
            max_workers=config.partc.max_workers,
            force=force,
            progress=progress,
        )
    missing = int(stats["stamps"].get("failed", 0))
    if missing:
        # The reasons are those the broker's status codes gave; a missing stamp
        # may be an alert the broker lacks or a transient error.
        logger.info(
            "%d of %d detections have no stamp: %s",
            missing,
            len(chosen),
            stats["stamps"].get("failure_reasons", {}),
        )
    write_manifest(out_dir, {"product": "full", **stats})
    return stats


# ---------------------------------------------------------------------------
# backward-compatible names
# ---------------------------------------------------------------------------


def download_photometry(
    setb: pd.DataFrame,
    pool_source: Any,
    *,
    out_dir: Path,
    chunk_size: int = 1000,
    force: bool = False,
) -> Path:
    """Old name for the Fink light curves; writes ``photometry.parquet``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "photometry.parquet"
    if destination.is_file() and not force:
        return destination
    frame = lightcurves_fink(_ids(setb), broker=pool_source, chunk_size=chunk_size)
    frame.to_parquet(destination, index=False)
    return destination


def download_cutouts(
    setb: pd.DataFrame,
    pool_source: Any,
    photometry: pd.DataFrame,
    *,
    out_dir: Path,
    max_objects: int | None = None,
    epochs_per_object: int | str = 1,
    force: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Old name for the Fink stamp series over a photometry table."""
    if photometry.empty:
        logger.error("no photometry, so no diaSourceIds -- cannot fetch cutouts")
        return {"requested": 0, "written": 0, "skipped": 0, "failed": 0}
    wanted = set(setb["diaObjectId"].astype("int64"))
    chosen = choose_epochs(
        photometry[photometry["diaObjectId"].astype("int64").isin(wanted)], epochs_per_object
    )
    if max_objects is not None:
        keep = list(dict.fromkeys(chosen["diaObjectId"].tolist()))[:max_objects]
        chosen = chosen[chosen["diaObjectId"].isin(keep)]
    if "band" not in chosen.columns:
        chosen = chosen.assign(band="")
    return stamps_fink(chosen, broker=pool_source, out_dir=out_dir, force=force, progress=progress)


def plan_bulk_route(setb: pd.DataFrame, *, config: PipelineConfig) -> dict[str, Any]:
    """Rough cost of each route for a Set B of this size, from fixed typical rates."""
    n_objects = len(setb)
    n_detections = (
        int(
            pd.to_numeric(setb.get("nDiaSources", pd.Series(dtype=float)), errors="coerce")
            .fillna(3)
            .sum()
        )
        or 3 * n_objects
    )
    fink_stamp_seconds = 0.21  # per detection, all three planes, 8 workers
    return {
        "n_objects": n_objects,
        "n_detections_estimate": n_detections,
        "lightcurves": {
            "fink": {
                "calls": int(np.ceil(n_objects / 1000)),
                "minutes": round(n_objects / 1000 * 5.6 / 60, 1),
                "cost": "free",
            },
            "pittgoogle": {"queries": 1, "minutes": 1.6, "gib_read": 1.2},
        },
        "full": {
            "fink": {
                "calls": n_detections + int(np.ceil(n_objects / 1000)),
                "hours": round(n_detections * fink_stamp_seconds / 3600, 1),
                "cost": "free",
            },
            "pittgoogle": {
                "files": n_detections,
                "needs": "Service Usage Consumer role on GCP_PROJECT_ID (requester-pays bucket)",
            },
        },
    }


def write_manifest(out_dir: Path, payload: dict[str, Any]) -> Path:
    """Write ``manifest.json``, a record of the run, beside the data."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "manifest.json"
    destination.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return destination


def _check_route(route: str) -> None:
    if route not in ROUTES:
        raise ValueError(f"unknown Part C route {route!r}; known: {ROUTES}")


def _fink(config: PipelineConfig) -> Any:
    from lenssn import pools

    return pools.get_pool(config, "fink")


def _alerce(config: PipelineConfig) -> Any:
    from lenssn import pools

    return pools.get_pool(config, "alerce")


def _babamul(config: PipelineConfig) -> Any:
    from lenssn import pools

    return pools.get_pool(config, "babamul")


__all__ = [
    "LIGHTCURVE_COLUMNS",
    "PRODUCTS",
    "ROUTES",
    "STAMP_ROUTES",
    "download_forced_photometry",
    "download_full_alerts",
    "download_lightcurves",
    "io",
]
