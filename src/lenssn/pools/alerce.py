"""ALeRCE: object searches, light curves, forced photometry and stamps.

Two public services, no account needed: a TAP query service (ADQL, schema
``alerce_tap``; object ids are sent as an uploaded table) and a stamp service
returning one FITS file per image. ALeRCE answers HTTP 429 for about five
minutes after too many requests from one address and states no limit, so
every request is paced by ``min_interval_s``.
"""

from __future__ import annotations

import io
import re
import threading
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from lenssn.logging_utils import get_logger
from lenssn.pools.base import (
    CutoutSet,
    PoolCapabilities,
    PoolStatus,
    PoolUnavailableError,
    empty_pool,
    normalise,
)
from lenssn.stamp_sky import sky_numbers

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import AlercePoolConfig, PipelineConfig

logger = get_logger("pools.alerce")

#: ALeRCE's survey number for LSST objects that are not solar-system objects.
LSST_SID = 1

#: Stamp name used here -> ALeRCE's ``stamp_type``.
STAMP_TYPES = {
    "science": "cutoutScience",
    "template": "cutoutTemplate",
    "difference": "cutoutDifference",
}

#: Extra layers of an ALeRCE stamp file -> the suffix they are stored under.
STAMP_EXTRA_LAYERS = {"UNCERT": "uncertainty", "MASKPLANE": "mask", "PSFIMAGE": "psf"}

LIGHTCURVE_SELECT = """
SELECT c.oid AS diaObjectId, c.measurement_id AS diaSourceId, c.mjd AS midpointMjdTai,
       c.band AS band, x.psfflux AS psfFlux, x.psffluxerr AS psfFluxErr,
       x.apflux AS apFlux, x.apfluxerr AS apFluxErr,
       x.scienceflux AS scienceFlux, x.sciencefluxerr AS scienceFluxErr,
       x.snr AS snr, c.ra AS ra, c.dec AS dec, x.has_stamp AS has_stamp
FROM TAP_UPLOAD.ids AS u
JOIN alerce_tap.detection AS c ON c.oid = u.oid AND c.sid = {sid}
JOIN alerce_tap.lsst_detection AS x
  ON x.oid = c.oid AND x.measurement_id = c.measurement_id AND x.sid = c.sid
"""

HISTORY_SELECT = """
SELECT c.oid AS diaObjectId, c.measurement_id AS diaSourceId, c.mjd AS midpointMjdTai,
       c.ra AS ra, c.dec AS dec, x.has_stamp AS has_stamp
FROM TAP_UPLOAD.ids AS u
JOIN alerce_tap.detection AS c ON c.oid = u.oid AND c.sid = {sid}
JOIN alerce_tap.lsst_detection AS x
  ON x.oid = c.oid AND x.measurement_id = c.measurement_id AND x.sid = c.sid
"""

FORCED_SELECT = """
SELECT c.oid AS diaObjectId, c.measurement_id AS diaForcedSourceId, c.mjd AS midpointMjdTai,
       c.band AS band, c.ra AS ra, c.dec AS dec, x.visit AS visit, x.detector AS detector,
       x.psfflux AS psfFlux, x.psffluxerr AS psfFluxErr,
       x.scienceflux AS scienceFlux, x.sciencefluxerr AS scienceFluxErr
FROM TAP_UPLOAD.ids AS u
JOIN alerce_tap.forced_photometry AS c ON c.oid = u.oid AND c.sid = {sid}
JOIN alerce_tap.lsst_forced_photometry AS x
  ON x.oid = c.oid AND x.measurement_id = c.measurement_id AND x.sid = c.sid
"""

OBJECT_SELECT = """
SELECT o.oid AS diaObjectId, o.meanra AS meanra, o.meandec AS meandec,
       d.ra AS dia_ra, d.dec AS dia_dec,
       o.firstmjd AS firstDiaSourceMjdTai, o.lastmjd AS lastDiaSourceMjdTai,
       o.n_det AS nDiaSources, o.n_forced AS n_forced
FROM TAP_UPLOAD.ids AS u
JOIN alerce_tap.object AS o ON o.oid = u.oid AND o.sid = {sid}
LEFT JOIN alerce_tap.lsst_dia_object AS d ON d.oid = o.oid
"""

#: Position search around uploaded positions (``TAP_UPLOAD.cat``). A survey
#: condition or a second table in this query makes ALeRCE slow (minutes
#: instead of seconds), so both are applied afterwards.
CONE_SELECT = (
    "SELECT c.anchor AS anchor, o.oid AS diaObjectId, o.sid AS sid, "
    "o.meanra AS meanra, o.meandec AS meandec, o.firstmjd AS firstDiaSourceMjdTai, "
    "o.lastmjd AS lastDiaSourceMjdTai, o.n_det AS nDiaSources "
    "FROM TAP_UPLOAD.cat AS c JOIN alerce_tap.object AS o "
    "ON 1 = CONTAINS(POINT('ICRS', o.meanra, o.meandec), "
    "CIRCLE('ICRS', c.ra, c.dec, {radius_deg:.8f}))"
)

#: Rubin's object position of uploaded objects.
DIA_POSITION_SELECT = """
SELECT d.oid AS diaObjectId, d.ra AS dia_ra, d.dec AS dia_dec
FROM TAP_UPLOAD.ids AS u
JOIN alerce_tap.lsst_dia_object AS d ON d.oid = u.oid
"""

WINDOW_SELECT = """
SELECT o.oid AS diaObjectId, o.meanra AS meanra, o.meandec AS meandec,
       d.ra AS dia_ra, d.dec AS dia_dec,
       o.firstmjd AS firstDiaSourceMjdTai, o.lastmjd AS lastDiaSourceMjdTai,
       o.n_det AS nDiaSources
FROM alerce_tap.object AS o
LEFT JOIN alerce_tap.lsst_dia_object AS d ON d.oid = o.oid
WHERE o.sid = {sid} AND o.firstmjd >= {start:.6f} AND o.firstmjd < {end:.6f}
"""


#: The query service returns column names in lower case; these restore them.
COLUMN_NAMES = {
    name.lower(): name
    for name in (
        "diaObjectId",
        "diaSourceId",
        "diaForcedSourceId",
        "midpointMjdTai",
        "psfFlux",
        "psfFluxErr",
        "apFlux",
        "apFluxErr",
        "scienceFlux",
        "scienceFluxErr",
        "firstDiaSourceMjdTai",
        "lastDiaSourceMjdTai",
        "nDiaSources",
    )
}


class AlerceRateLimitError(PoolUnavailableError):
    """ALeRCE answered 429 and kept doing so through every pause."""


def separation_arcsec(ra1: Any, dec1: Any, ra2: Any, dec2: Any) -> Any:
    """Angle between two positions in arcseconds; inputs in degrees."""
    r1, d1, r2, d2 = (np.radians(np.asarray(v, dtype="float64")) for v in (ra1, dec1, ra2, dec2))
    sin_half = np.sqrt(
        np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    )
    return np.degrees(2 * np.arcsin(np.clip(sin_half, 0, 1))) * 3600


def _id_table(ids: Sequence[int]) -> bytes:
    """A one-column table of object ids in the format a TAP upload takes."""
    from astropy.table import Table

    buffer = io.BytesIO()
    Table({"oid": np.asarray(list(ids), dtype="int64")}).write(buffer, format="votable")
    return buffer.getvalue()


def _position_table(numbers: Sequence[int], ras: Sequence[float], decs: Sequence[float]) -> bytes:
    """Numbered positions (degrees) in the format a TAP upload takes."""
    from astropy.table import Table

    buffer = io.BytesIO()
    Table(
        {
            "anchor": np.asarray(list(numbers), dtype="int64"),
            "ra": np.asarray(list(ras), dtype="float64"),
            "dec": np.asarray(list(decs), dtype="float64"),
        }
    ).write(buffer, format="votable")
    return buffer.getvalue()


def sent_as_alert(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows of ALeRCE's detections that were sent as alerts (``has_stamp``)."""
    sent = frame["has_stamp"].astype(str).str.lower().isin(["true", "t", "1"])
    return frame[sent].reset_index(drop=True)


class AlercePool:
    """ALeRCE's LSST database and stamp service."""

    name = "alerce"

    capabilities = PoolCapabilities(
        bulk_window=True,
        cone=True,
        cutouts=True,
        intervals_complete=True,  # first, last and count come from the alerts
        max_rows_per_call=1_000_000,
        metered=False,
        has_real_data=True,
        mean_positions=True,
    )

    def __init__(self, config: PipelineConfig, *, http: Any = None) -> None:
        self.config = config
        self.settings: AlercePoolConfig = config.pool.alerce
        self._http = http
        self._lock = threading.Lock()
        self._last_request = 0.0
        self._bands: dict[int, str] | None = None
        self.requests_sent = 0

    # -- requests: every call to ALeRCE goes through _request -------------------

    def _session(self) -> Any:
        if self._http is None:
            import requests

            self._http = requests.Session()
            self._http.headers["User-Agent"] = self.settings.user_agent
        return self._http

    def _pace(self) -> None:
        """Leave ``min_interval_s`` between any two requests, across threads."""
        with self._lock:
            wait = self._last_request + self.settings.min_interval_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            self.requests_sent += 1

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        """One request, paced; waits out a 429, retries a broker fault."""
        settings = self.settings
        last = "no attempt made"
        limited = 0
        faults = 0
        while True:
            self._pace()
            try:
                response = self._session().request(
                    method, url, timeout=settings.timeout_s, **kwargs
                )
            except Exception as exc:
                faults += 1
                last = f"{type(exc).__name__}: {exc}"
                allowed = settings.retries
                if (
                    type(exc).__name__ == "ReadTimeout"
                    and settings.retries_after_silence is not None
                ):
                    allowed = settings.retries_after_silence
                if faults > allowed:
                    raise PoolUnavailableError(f"ALeRCE: {last} ({url})") from exc
                time.sleep(settings.retry_pause_s * 3 ** (faults - 1))
                continue
            if response.status_code == 429:
                limited += 1
                if limited > settings.rate_limit_waits:
                    raise AlerceRateLimitError(
                        f"ALeRCE is still answering 'too many requests' (HTTP 429) after "
                        f"{settings.rate_limit_waits} pauses of "
                        f"{settings.rate_limit_pause_s:.0f} s",
                        status=429,
                    )
                logger.warning(
                    "ALeRCE says too many requests (HTTP 429); pausing %.0f s (%d of %d)",
                    settings.rate_limit_pause_s,
                    limited,
                    settings.rate_limit_waits,
                )
                time.sleep(settings.rate_limit_pause_s)
                continue
            if response.status_code >= 500:
                faults += 1
                last = f"HTTP {response.status_code}: {response.text[:200]}"
                if faults > settings.retries:
                    raise PoolUnavailableError(
                        f"ALeRCE: {last} ({url})", status=response.status_code
                    )
                time.sleep(settings.retry_pause_s * 3 ** (faults - 1))
                continue
            return response

    # -- the query service ------------------------------------------------------

    def run_adql(
        self, adql: str, *, ids: Sequence[int] | None = None, positions: bytes | None = None
    ) -> pd.DataFrame:
        """Run one ADQL query; ``ids`` are uploaded as the table ``TAP_UPLOAD.ids``,
        ``positions`` (see :func:`_position_table`) as ``TAP_UPLOAD.cat``."""
        data = {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "MAXREC": str(self.settings.max_rows),
            "QUERY": adql,
        }
        files = None
        if ids is not None:
            data["UPLOAD"] = "ids,param:ids"
            files = {"ids": ("ids.xml", _id_table(ids), "application/x-votable+xml")}
        elif positions is not None:
            data["UPLOAD"] = "cat,param:cat"
            files = {"cat": ("cat.xml", positions, "application/x-votable+xml")}
        response = self._request(
            "POST", self.settings.tap_url.rstrip("/") + "/sync", data=data, files=files
        )
        if response.status_code != 200:
            raise PoolUnavailableError(
                f"ALeRCE query refused (HTTP {response.status_code}): {response.text[:300]}",
                status=response.status_code,
            )
        text = response.text
        if not text.strip():
            return pd.DataFrame()
        # The first line of a table holds column names. Anything else (an error
        # page, a message) would be read as a table without rows.
        head = text.strip().splitlines()[0]
        if not re.fullmatch(r'"?\w+"?(,"?\w+"?)*', head.strip()):
            raise PoolUnavailableError(f"ALeRCE's answer is not a table: {head[:120]!r}")
        frame = pd.read_csv(io.StringIO(text))
        frame.columns = [COLUMN_NAMES.get(str(c).lower(), str(c)) for c in frame.columns]
        if len(frame) >= self.settings.max_rows:
            raise PoolUnavailableError(
                f"ALeRCE returned {len(frame):,} rows, its limit for one query; the "
                f"answer may be cut short. Ask for fewer objects per query."
            )
        return frame

    def _query_ids(self, select: str, ids: Sequence[int], chunk_size: int) -> pd.DataFrame:
        unique = list(dict.fromkeys(int(i) for i in ids))
        frames = [
            self.run_adql(select.format(sid=LSST_SID), ids=unique[i : i + chunk_size])
            for i in range(0, len(unique), chunk_size)
        ]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def band_names(self) -> dict[int, str]:
        """ALeRCE's band numbers -> letters, read once from its band table."""
        if self._bands is None:
            frame = self.run_adql(
                f"SELECT band, band_name FROM alerce_tap.band WHERE sid = {LSST_SID}"
            )
            self._bands = {
                int(b): str(n) for b, n in zip(frame["band"], frame["band_name"], strict=True)
            }
        return self._bands

    def _with_band_letters(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty or "band" not in frame.columns:
            return frame
        names = self.band_names()
        frame = frame.copy()
        frame["band"] = frame["band"].map(lambda b: names.get(int(b), str(b)))
        return frame

    # -- status -----------------------------------------------------------------

    def status(self) -> PoolStatus:
        try:
            row = self.run_adql(
                "SELECT COUNT(*) AS n_objects, MIN(firstmjd) AS mjd_first, "
                f"MAX(lastmjd) AS mjd_last FROM alerce_tap.object WHERE sid = {LSST_SID}"
            ).iloc[0]
        except Exception as exc:
            return PoolStatus(self.name, False, f"{type(exc).__name__}: {str(exc)[:120]}")
        return PoolStatus(
            name=self.name,
            available=True,
            detail=(
                f"{int(row['n_objects']):,} LSST objects, "
                f"MJD {row['mjd_first']:.1f} to {row['mjd_last']:.1f}"
            ),
            first_night=f"MJD {row['mjd_first']:.1f}",
            last_night=f"MJD {row['mjd_last']:.1f}",
        )

    # -- objects ----------------------------------------------------------------

    @staticmethod
    def _to_pool(frame: pd.DataFrame) -> pd.DataFrame:
        """ALeRCE object rows -> the shared object columns.

        The position is Rubin's object position where ALeRCE has it, otherwise
        ALeRCE's mean of the detections.
        """
        if frame.empty:
            return empty_pool()
        out = frame.copy()
        out["ra"] = out["dia_ra"].fillna(out["meanra"])
        out["dec"] = out["dia_dec"].fillna(out["meandec"])
        return out

    def fetch_objects(self, ids: Sequence[int]) -> pd.DataFrame:
        """Position, first/last detection and detection count for given objects."""
        frame = self._query_ids(OBJECT_SELECT, ids, self.settings.upload_chunk_size)
        if frame.empty:
            return empty_pool().assign(n_forced=pd.Series(dtype="int64"))
        extra = frame[["diaObjectId", "n_forced"]]
        pool = normalise(self._to_pool(frame), source=self.name)
        return pool.merge(extra, on="diaObjectId", how="left")

    def fetch_window(
        self,
        *,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Every LSST object first detected in ``[start_mjd, end_mjd)``.

        Queried in pieces of ``window_chunk_days`` so that no single answer
        reaches ALeRCE's row limit.
        """
        if start_mjd is None or end_mjd is None:
            raise ValueError("ALeRCE window search needs both start_mjd and end_mjd")
        step = self.settings.window_chunk_days
        frames = []
        lower = float(start_mjd)
        while lower < end_mjd:
            upper = min(lower + step, float(end_mjd))
            frames.append(self.run_adql(WINDOW_SELECT.format(sid=LSST_SID, start=lower, end=upper)))
            lower = upper
        frames = [f for f in frames if not f.empty]
        if not frames:
            return empty_pool()
        pool = normalise(self._to_pool(pd.concat(frames, ignore_index=True)), source=self.name)
        return pool.head(limit) if limit else pool

    # -- position searches --------------------------------------------------------

    def fetch_cone(
        self,
        ra: float,
        dec: float,
        radius_arcsec: float,
        *,
        limit: int | None = None,
        with_separation: bool = True,
        stop_mjd: float | None = None,
    ) -> pd.DataFrame:
        frames, _ = self.fetch_cones(
            [(0, ra, dec)],
            radius_arcsec,
            with_separation=with_separation,
            stop_mjds={0: stop_mjd} if stop_mjd is not None else None,
        )
        frame = frames.get(0, empty_pool())
        return frame.head(limit) if limit else frame

    def fetch_cones(
        self,
        centres: Sequence[tuple[Any, float, float]],
        radius_arcsec: float,
        *,
        with_separation: bool = True,
        stop_mjds: dict[Any, float] | None = None,
        max_workers: int = 1,
        progress: bool = False,
    ) -> tuple[dict[Any, pd.DataFrame], dict[str, int]]:
        """Many position searches: ``[(key, ra, dec), ...] -> {key: objects}``.

        The positions are sent as an uploaded table, ``positions_per_upload``
        per query. The search carries no survey condition and no second table
        (either makes ALeRCE slow): objects of other surveys are dropped here,
        and Rubin's object positions are read afterwards by object id. ALeRCE
        indexes its own mean position, so the search is widened by
        ``position_buffer_arcsec`` and the cut at ``radius_arcsec`` is made
        here on Rubin's object position (``separation_arcsec``).

        ``max_workers`` is accepted for the shared interface and ignored:
        requests go one after another at the configured pace.
        """
        settings = self.settings
        search_deg = (radius_arcsec + settings.position_buffer_arcsec) / 3600.0
        stops = stop_mjds or {}
        keyed = list(enumerate(centres))  # the query carries a number, not the key
        results: dict[Any, pd.DataFrame] = {}
        stats = {"cones": 0, "failed": 0, "requests": 0}

        step = settings.positions_per_upload
        batches = [keyed[i : i + step] for i in range(0, len(keyed), step)]
        iterator: Any = batches
        if progress:
            from tqdm import tqdm

            iterator = tqdm(batches, desc="ALeRCE searches", unit="query")
        found = []
        for batch in iterator:
            table = _position_table(
                [number for number, _ in batch],
                [float(centre[1]) for _, centre in batch],
                [float(centre[2]) for _, centre in batch],
            )
            stats["requests"] += 1
            try:
                frame = self.run_adql(CONE_SELECT.format(radius_deg=search_deg), positions=table)
            except Exception as exc:
                logger.warning("ALeRCE search of %d positions failed: %s", len(batch), exc)
                stats["failed"] += len(batch)
                continue
            stats["cones"] += len(batch)
            if not frame.empty:
                found.append(frame[frame["sid"] == LSST_SID].drop(columns=["sid"]))

        rows = pd.concat(found, ignore_index=True) if found else pd.DataFrame()
        if not rows.empty:
            rows["diaObjectId"] = rows["diaObjectId"].astype("int64")
            ids = sorted(set(rows["diaObjectId"]))
            stats["requests"] += -(-len(ids) // settings.upload_chunk_size)
            dia = self._query_ids(DIA_POSITION_SELECT, ids, settings.upload_chunk_size)
            if dia.empty:
                rows = rows.assign(dia_ra=np.nan, dia_dec=np.nan)
            else:
                dia["diaObjectId"] = dia["diaObjectId"].astype("int64")
                rows = rows.merge(dia, on="diaObjectId", how="left")
        by_anchor = {int(a): g for a, g in rows.groupby("anchor")} if not rows.empty else {}
        for number, (key, ra, dec) in keyed:
            group = by_anchor.get(number)
            if group is None:
                results[key] = empty_pool()
                continue
            stop = stops.get(key)
            if stop is not None:
                group = group[group["firstDiaSourceMjdTai"] <= float(stop)]
            pool = self._to_pool(group.drop(columns=["anchor"]))
            pool["separation_arcsec"] = separation_arcsec(ra, dec, pool["ra"], pool["dec"])
            pool = pool[pool["separation_arcsec"] <= radius_arcsec]
            separation = pool.set_index("diaObjectId")["separation_arcsec"]
            clean = normalise(pool, source=self.name)
            if with_separation:
                clean["separation_arcsec"] = clean["diaObjectId"].map(separation)
            results[key] = clean
        return results, stats

    # -- alerts -----------------------------------------------------------------

    def fetch_source_histories(
        self,
        dia_object_ids: Sequence[int],
        *,
        chunk_size: int | None = None,
        columns: str | None = None,
    ) -> pd.DataFrame:
        """Every alert of the given objects: id, time and position.

        ALeRCE also lists detections that were never sent as alerts; they
        carry no images and are left out here.
        """
        empty = pd.DataFrame(columns=["diaObjectId", "diaSourceId", "midpointMjdTai", "ra", "dec"])
        if not len(dia_object_ids):
            return empty
        frame = self._query_ids(HISTORY_SELECT, dia_object_ids, self.settings.upload_chunk_size)
        if frame.empty:
            return empty
        if "has_stamp" in frame.columns:
            frame = sent_as_alert(frame).drop(columns="has_stamp")
        return frame

    def fetch_lightcurves(self, dia_object_ids: Sequence[int]) -> pd.DataFrame:
        """Every alert of the given objects with its fluxes (nJy), one row each."""
        frame = self._query_ids(LIGHTCURVE_SELECT, dia_object_ids, self.settings.upload_chunk_size)
        return self._with_band_letters(frame)

    def fetch_forced_photometry(self, dia_object_ids: Sequence[int]) -> pd.DataFrame:
        """Forced photometry of the given objects, one row per measurement."""
        frame = self._query_ids(FORCED_SELECT, dia_object_ids, self.settings.upload_chunk_size)
        return self._with_band_letters(frame)

    # -- stamps -----------------------------------------------------------------

    def fetch_stamp_planes(
        self, dia_object_id: int, dia_source_id: int, *, extra_layers: bool = True
    ) -> dict[str, Any]:
        """The three stamps of one alert, as arrays.

        With ``extra_layers`` the uncertainty image, mask and PSF image of
        each stamp are returned too, named e.g. ``science_uncertainty``.
        Raises :class:`PoolUnavailableError` when an image is missing; ALeRCE
        signals that with a 404 or a body shorter than one FITS block.
        """
        from astropy.io import fits

        planes: dict[str, Any] = {}
        for name, stamp_type in STAMP_TYPES.items():
            response = self._request(
                "GET",
                self.settings.api_url.rstrip("/") + "/stamps_api/stamp",
                params={
                    "oid": str(int(dia_object_id)),
                    "measurement_id": str(int(dia_source_id)),
                    "survey_id": "lsst",
                    "file_format": "fits",
                    "stamp_type": stamp_type,
                    "is_compressed": "false",
                },
            )
            body = response.content
            if response.status_code != 200 or len(body) < 2880:
                raise PoolUnavailableError(
                    f"ALeRCE has no {name} stamp for alert {dia_source_id} "
                    f"(HTTP {response.status_code}, {len(body)} bytes)",
                    status=404 if response.status_code == 200 else response.status_code,
                )
            with fits.open(io.BytesIO(body)) as layers:
                planes[name] = np.asarray(layers[0].data, dtype="float32")
                sky = sky_numbers(layers[0].header) if name == "science" else None
                if sky is not None:
                    planes["sky"] = sky
                if extra_layers:
                    for layer in layers[1:]:
                        suffix = STAMP_EXTRA_LAYERS.get(layer.name)
                        if suffix and layer.data is not None:
                            planes[f"{name}_{suffix}"] = np.asarray(layer.data)
        return planes

    def fetch_cutouts(self, dia_source_id: int, dia_object_id: int | None = None) -> CutoutSet:
        """The three stamps of one alert; ALeRCE needs the object id as well."""
        if dia_object_id is None:
            raise PoolUnavailableError(
                "ALeRCE's stamp service needs the object id together with the alert id"
            )
        planes = self.fetch_stamp_planes(dia_object_id, dia_source_id, extra_layers=False)
        return CutoutSet(
            int(dia_source_id),
            planes["science"],
            planes["template"],
            planes["difference"],
            source=self.name,
        )


def build(config: PipelineConfig, **kwargs: Any) -> AlercePool:
    return AlercePool(config, **kwargs)
