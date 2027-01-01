"""Fink's LSST service: cone searches, alert histories and stamps over REST.

The service answers position searches only; it cannot return every object in
a time window, so :meth:`FinkPool.fetch_window` refuses. Fink prefixes its
columns (``r:`` Rubin fields, ``f:`` Fink's own, ``v:`` computed per query);
they are mapped to the LSST names here.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

from lenssn.logging_utils import get_logger
from lenssn.pools.base import (
    CutoutSet,
    PoolCapabilities,
    PoolStatus,
    PoolUnavailableError,
    PoolUnsupportedError,
    empty_pool,
    normalise,
)

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("pools.fink")

DEFAULT_BASE_URL = "https://api.lsst.fink-portal.org"

#: Pause before the first retry (s) and the factor between pauses: 2, 6, 18 s.
#: Fink's HTTP 502s come in bursts lasting tens of seconds, so the pauses
#: have to outlast a burst.
RETRY_BACKOFF_S = 2.0
RETRY_BACKOFF_FACTOR = 3.0

#: Fink's prefixed column names -> LSST alert field names.
COLUMN_MAP = {
    "r:diaObjectId": "diaObjectId",
    "r:diaSourceId": "diaSourceId",
    "r:ra": "ra",
    "r:dec": "dec",
    "r:band": "band",
    "r:midpointMjdTai": "midpointMjdTai",
    "r:firstDiaSourceMjdTai": "firstDiaSourceMjdTai",
    "r:lastDiaSourceMjdTai": "lastDiaSourceMjdTai",
    "r:nDiaSources": "nDiaSources",
    "f:firstDiaSourceMjdTaiFink": "firstDiaSourceMjdTai",
}

#: Columns requested from the cone search. Without an explicit list it returns
#: only Fink's classifier columns, with no id and no position.
REQUESTED_COLUMNS = ",".join(
    [
        "r:diaObjectId",
        "r:diaSourceId",  # stamps are keyed on this, not on diaObjectId
        "r:ra",
        "r:dec",
        "r:midpointMjdTai",
        "r:nDiaSources",
        # The object's first detection over its whole history. Fink refuses
        # `startdate`/`stopdate` filtering unless this column is requested.
        "f:firstDiaSourceMjdTaiFink",
    ]
)

#: Angular distance from the cone centre, in degrees. The cone search always
#: returns it, requested or not.
SEPARATION_COLUMN = "v:separation_degree"

#: Columns requested from ``/api/v1/sources``, the per-alert endpoint.
HISTORY_REQUESTED_COLUMNS = ",".join(
    [
        "r:diaObjectId",
        "r:diaSourceId",
        "r:midpointMjdTai",
        "r:ra",
        "r:dec",
        "r:band",
    ]
)

#: Columns of a source-history frame: one row per alert.
HISTORY_COLUMNS = ("diaObjectId", "diaSourceId", "midpointMjdTai", "ra", "dec", "band")


class FinkPool:
    """Companion pool served by Fink's LSST REST API."""

    name = "fink"
    capabilities = PoolCapabilities(
        bulk_window=False,  # cone search only
        cone=True,
        cutouts=True,
        # Cone results collapse to one epoch; rebuild_intervals restores the
        # interval from /api/v1/sources.
        intervals_complete=False,
        max_rows_per_call=None,
        max_calls_per_hour=None,  # no published hourly cap
        max_cone_radius_arcsec=18000.0,  # 5 deg, the server's cap
        metered=False,
        has_real_data=True,
        mean_positions=True,  # a cone returns the position of the latest alert
    )

    def __init__(
        self,
        config: PipelineConfig,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 90.0,
        min_interval_s: float = 0.2,
        cone_retries: int = 3,
    ) -> None:
        self.config = config
        self.cone_retries = cone_retries
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # Minimum spacing of serial requests; Fink publishes no rate limit.
        self.min_interval_s = min_interval_s
        self._last_call = 0.0
        self._cache: dict[tuple[Any, ...], pd.DataFrame] = {}
        # True while fetch_cones runs: the worker count then limits the rate
        # and the serial spacing is skipped.
        self._concurrent = False

    # -- HTTP --------------------------------------------------------------

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        wait = (
            0.0 if self._concurrent else self.min_interval_s - (time.monotonic() - self._last_call)
        )
        if wait > 0:
            time.sleep(wait)
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "User-Agent": "lenssn/0.1"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read(400).decode("utf-8", "replace")
            raise PoolUnavailableError(
                f"Fink HTTP {exc.code}: {detail[:200]}", status=exc.code
            ) from exc
        except Exception as exc:
            raise PoolUnavailableError(f"Fink unreachable: {type(exc).__name__}") from exc
        finally:
            self._last_call = time.monotonic()
        return json.loads(body) if body.strip() else []

    # -- interface ---------------------------------------------------------

    def status(self) -> PoolStatus:
        try:
            rows = [r for r in self._post("/api/v1/statistics", {"date": ""}) if r.get("f:night")]
        except Exception as exc:
            return PoolStatus(self.name, False, f"{type(exc).__name__}: {str(exc)[:120]}")
        if not rows:
            return PoolStatus(self.name, False, "statistics endpoint returned no nights")

        rows.sort(key=lambda r: str(r["f:night"]))
        total = sum(int(r.get("f:alerts", 0) or 0) for r in rows)
        return PoolStatus(
            name=self.name,
            available=True,
            detail=f"{len(rows)} nights of REAL Rubin/LSST alerts",
            n_alerts=total,
            first_night=str(rows[0]["f:night"]),
            last_night=str(rows[-1]["f:night"]),
            schema_version=str(rows[-1].get("f:lsst_schema_version", "")),
        )

    def fetch_window(
        self,
        *,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        raise PoolUnsupportedError(
            "Fink's LSST API is a cone-search service; it cannot return every "
            "object in a time window whole-sky. Drive fetch_cone per candidate "
            "instead (capabilities.bulk_window is False)."
        )

    def fetch_cone(
        self,
        ra: float,
        dec: float,
        radius_arcsec: float,
        *,
        limit: int | None = None,
        with_separation: bool = False,
        stop_mjd: float | None = None,
    ) -> pd.DataFrame:
        """Objects within ``radius_arcsec`` of a position.

        Args:
            with_separation: also return ``separation_arcsec``, the angular
                distance from the cone centre as computed by Fink.
            stop_mjd: accepted for the shared interface and not sent. Fink's
                date filter acts on an object's latest alert, so it would
                leave out every object seen again after that date; the caller
                cuts the alerts instead.
        """
        key = (round(ra, 6), round(dec, 6), round(radius_arcsec, 3), with_separation)
        if key in self._cache:
            return self._cache[key]
        retries = self.cone_retries

        payload: dict[str, Any] = {
            "ra": str(ra),
            "dec": str(dec),
            "radius": str(radius_arcsec),
            "columns": REQUESTED_COLUMNS,
        }
        if limit:
            payload["n"] = str(int(limit))

        # Server faults (5xx) are retried; a 4xx is not.
        rows: Any = None
        last_error: PoolUnavailableError | None = None
        for attempt in range(max(1, retries)):
            try:
                rows = self._post("/api/v1/conesearch", payload)
                break
            except PoolUnavailableError as exc:
                last_error = exc
                if not exc.transient:
                    raise
                if attempt + 1 < max(1, retries):
                    time.sleep(RETRY_BACKOFF_S * RETRY_BACKOFF_FACTOR**attempt)
        if rows is None:
            raise PoolUnavailableError(
                f"cone at ({ra:.5f}, {dec:.5f}) failed after {retries} attempts: {last_error}",
                status=getattr(last_error, "status", None),
            )
        frame = self._to_pool(rows, with_separation=with_separation)
        self._cache[key] = frame
        return frame

    def fetch_cones(
        self,
        centres: Sequence[tuple[Any, float, float]],
        radius_arcsec: float,
        *,
        with_separation: bool = True,
        stop_mjds: dict[Any, float] | None = None,
        max_workers: int = 8,
        progress: bool = False,
    ) -> tuple[dict[Any, pd.DataFrame], dict[str, int]]:
        """Many cones concurrently: ``[(key, ra, dec), ...] -> {key: frame}``.

        Cones that failed are asked once more at the end; those that fail
        again are counted in the returned statistics and skipped, not raised.
        ``max_workers`` limits the request rate; the serial spacing is not
        applied.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        results: dict[Any, pd.DataFrame] = {}
        stats = {"cones": 0, "failed": 0}

        def one(item: tuple[Any, float, float]) -> tuple[Any, pd.DataFrame | None]:
            key, ra, dec = item
            try:
                return key, self.fetch_cone(
                    float(ra),
                    float(dec),
                    radius_arcsec,
                    with_separation=with_separation,
                    stop_mjd=(stop_mjds or {}).get(key),
                )
            except Exception as exc:
                logger.warning("cone failed at (%.5f, %.5f): %s", ra, dec, exc)
                return key, None

        self._concurrent = True
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for again in (False, True):
                    items = [c for c in centres if c[0] not in results]
                    # Nothing came back at all: Fink is down, not to be asked again.
                    if again and (not items or not results):
                        break
                    futures = [pool.submit(one, item) for item in items]
                    iterator: Any = as_completed(futures)
                    if progress:
                        from tqdm import tqdm

                        iterator = tqdm(iterator, total=len(futures), desc="cones", unit="cone")
                    for future in iterator:
                        key, frame = future.result()
                        if frame is not None:
                            results[key] = frame
        finally:
            self._concurrent = False
        stats["cones"] = len(centres)
        stats["failed"] = sum(1 for c in centres if c[0] not in results)
        return results, stats

    def fetch_cutouts(self, dia_source_id: int, *, retries: int = 3) -> CutoutSet:
        """Science, template and difference stamps of one alert, in one call.

        The key is ``diaSourceId``; a ``diaObjectId`` returns HTTP 400. A
        server fault (5xx, or an unreachable host) is retried ``retries``
        times with a widening pause; a 4xx is not. For an alert it does not
        hold, Fink answers HTTP 200 with an empty body, and all three stamps
        come back as None.
        """
        import numpy as np

        payload: Any = None
        last_error: PoolUnavailableError | None = None
        attempts = max(1, retries)
        for attempt in range(attempts):
            try:
                payload = self._post(
                    "/api/v1/cutouts",
                    {
                        "diaSourceId": str(int(dia_source_id)),
                        "kind": "All",
                        "output-format": "array",
                    },
                )
                break
            except PoolUnavailableError as exc:
                last_error = exc
                if not exc.transient:
                    raise  # a 4xx: retrying does not help
                if attempt + 1 < attempts:
                    time.sleep(RETRY_BACKOFF_S * RETRY_BACKOFF_FACTOR**attempt)
        if payload is None:
            raise PoolUnavailableError(
                f"cutouts for {dia_source_id} failed after {attempts} attempts: {last_error}",
                status=getattr(last_error, "status", None),
            )

        planes: dict[str, Any] = {}
        for kind in ("Science", "Template", "Difference"):
            data = payload.get(f"b:cutout{kind}") if isinstance(payload, dict) else None
            # A missing stamp is None, not an array of zeros.
            planes[kind.lower()] = np.array(data, dtype=float) if data else None

        return CutoutSet(
            dia_source_id=int(dia_source_id),
            science=planes.get("science"),
            template=planes.get("template"),
            difference=planes.get("difference"),
            source=self.name,
        )

    def fetch_source_histories(
        self,
        dia_object_ids: Sequence[int],
        *,
        chunk_size: int = 1000,
        columns: str | None = None,
    ) -> pd.DataFrame:
        """Every alert of many objects, one row per alert.

        Uses ``/api/v1/sources``, which takes a comma-separated list of
        ``diaObjectId`` and is the Fink endpoint that returns per-alert
        epochs. Requests carry ``chunk_size`` ids each to stay inside the
        timeout. A server fault is tried again like a cone search; a chunk that
        still fails raises :class:`PoolUnavailableError`, since a list without
        it would look like objects without alerts.

        ``columns``: the default is the six in ``HISTORY_REQUESTED_COLUMNS``;
        a comma-separated ``r:`` list adds others such as fluxes; ``"*"`` asks
        for every field Fink holds, returned with the prefixed names.
        """
        ids = [int(i) for i in dia_object_ids]
        requested = HISTORY_REQUESTED_COLUMNS if columns is None else columns
        everything = requested == "*"
        if not ids:
            return pd.DataFrame(columns=list(HISTORY_COLUMNS))

        frames: list[pd.DataFrame] = []
        for start in range(0, len(ids), chunk_size):
            chunk = ids[start : start + chunk_size]
            request: dict[str, Any] = {"diaObjectId": ",".join(str(i) for i in chunk)}
            if not everything:
                request["columns"] = requested
            tries = max(1, self.cone_retries)
            for attempt in range(tries):
                try:
                    rows = self._post("/api/v1/sources", request)
                    break
                except PoolUnavailableError as exc:
                    logger.warning(
                        "source-history chunk %d-%d failed: %s", start, start + len(chunk), exc
                    )
                    if not exc.transient or attempt + 1 == tries:
                        raise
                    time.sleep(RETRY_BACKOFF_S * RETRY_BACKOFF_FACTOR**attempt)
            if rows:
                frame = pd.DataFrame(rows)
                if not everything:
                    # Strip Fink's prefix. The full-record request keeps it,
                    # since ``r:`` and ``f:`` fields can share a name.
                    frame = frame.rename(
                        columns={c: c.split(":", 1)[1] for c in frame.columns if ":" in c}
                    )
                frames.append(frame)

        if not frames:
            return pd.DataFrame(columns=list(HISTORY_COLUMNS))

        history = pd.concat(frames, ignore_index=True)
        for column in ("midpointMjdTai", "ra", "dec"):
            if column in history.columns:
                history[column] = pd.to_numeric(history[column], errors="coerce")
        id_column = "r:diaObjectId" if everything else "diaObjectId"
        logger.info(
            "source histories: %d detections for %d objects in %d chunk(s)",
            len(history),
            history[id_column].nunique() if id_column in history else 0,
            (len(ids) + chunk_size - 1) // chunk_size,
        )
        return history

    def rebuild_intervals(
        self,
        pool: pd.DataFrame,
        *,
        chunk_size: int = 1000,
    ) -> pd.DataFrame:
        """Replace single-epoch intervals with first and last alert times.

        A cone search gives one epoch per object, so first and last coincide;
        the true interval and alert count are computed from the alert
        histories. Objects with no history returned keep their values.
        """
        if pool.empty:
            return pool

        history = self.fetch_source_histories(pool["diaObjectId"].tolist(), chunk_size=chunk_size)
        if history.empty or "midpointMjdTai" not in history.columns:
            logger.warning("no source histories returned; intervals left uncorrected")
            return pool

        epochs = history.dropna(subset=["midpointMjdTai"])
        if epochs.empty:
            return pool

        aggregated = epochs.groupby("diaObjectId")["midpointMjdTai"].agg(["min", "max", "count"])

        out = pool.copy()
        mapped_first = out["diaObjectId"].map(aggregated["min"])
        mapped_last = out["diaObjectId"].map(aggregated["max"])
        mapped_count = out["diaObjectId"].map(aggregated["count"])

        # Overwrite only where a history was returned.
        out["firstDiaSourceMjdTai"] = mapped_first.fillna(out["firstDiaSourceMjdTai"])
        out["lastDiaSourceMjdTai"] = mapped_last.fillna(out["lastDiaSourceMjdTai"])
        out["nDiaSources"] = mapped_count.fillna(out["nDiaSources"]).astype("int64")

        covered = int(mapped_first.notna().sum())
        spans = (out["lastDiaSourceMjdTai"] - out["firstDiaSourceMjdTai"]).astype(float)
        logger.info(
            "intervals rebuilt for %d/%d objects; %d now span >0 d (max %.2f d)",
            covered,
            len(out),
            int((spans > 0).sum()),
            float(spans.max()) if len(spans) else 0.0,
        )
        return out

    def fetch_object_epochs(self, dia_object_id: int) -> pd.DataFrame:
        """Every stored epoch of one object: ``(mjd, ra, dec)``. One call each."""
        rows = self._post(
            "/api/v1/objects",
            {
                "diaObjectId": str(int(dia_object_id)),
                "columns": "r:diaObjectId,r:ra,r:dec,r:midpointMjdTai",
            },
        )
        if not rows:
            return pd.DataFrame(columns=["diaObjectId", "ra", "dec", "midpointMjdTai"])
        return pd.DataFrame(rows).rename(columns=COLUMN_MAP)

    def enrich_intervals(self, pool: pd.DataFrame, *, max_objects: int = 200) -> pd.DataFrame:
        """Replace single-epoch intervals, one request per object.

        Only the first ``max_objects`` rows are updated; the rest keep their
        single-epoch interval.
        """
        out = pool.copy()
        targets = out.head(max_objects)
        for position, row in targets.iterrows():
            try:
                epochs = self.fetch_object_epochs(int(row["diaObjectId"]))
            except PoolUnavailableError:
                continue
            if epochs.empty or "midpointMjdTai" not in epochs:
                continue
            mjd = pd.to_numeric(epochs["midpointMjdTai"], errors="coerce").dropna()
            if mjd.empty:
                continue
            out.loc[position, "firstDiaSourceMjdTai"] = float(mjd.min())
            out.loc[position, "lastDiaSourceMjdTai"] = float(mjd.max())
            out.loc[position, "nDiaSources"] = len(mjd)
        return out

    # -- shaping -----------------------------------------------------------

    def _to_pool(
        self, rows: list[dict[str, Any]], *, with_separation: bool = False
    ) -> pd.DataFrame:
        if not rows:
            frame = empty_pool()
            if with_separation:
                frame["separation_arcsec"] = pd.Series(dtype="float64")
            return frame
        raw = pd.DataFrame(rows).rename(columns=COLUMN_MAP)

        # Fink's separation is taken before normalise, which drops the column.
        # Degrees -> arcsec; the minimum per object, since a cone returns one
        # row per alert.
        separation: pd.Series | None = None
        if with_separation and SEPARATION_COLUMN in raw.columns and "diaObjectId" in raw.columns:
            degrees = pd.to_numeric(raw[SEPARATION_COLUMN], errors="coerce")
            separation = degrees.groupby(raw["diaObjectId"]).min() * 3600.0

        # Fink returns one row per alert; collapse to one row per object, with
        # the interval taken from the epochs.
        if "diaObjectId" not in raw.columns:
            raise PoolUnavailableError(
                f"Fink conesearch returned no object-id column; got {sorted(raw.columns)[:12]}"
            )
        if "midpointMjdTai" in raw.columns:
            raw["midpointMjdTai"] = pd.to_numeric(raw["midpointMjdTai"], errors="coerce")
        for column in ("firstDiaSourceMjdTai", "lastDiaSourceMjdTai"):
            if column in raw.columns:
                raw[column] = pd.to_numeric(raw[column], errors="coerce")

        epoch = (
            raw["midpointMjdTai"]
            if "midpointMjdTai" in raw.columns
            else raw.get("firstDiaSourceMjdTai")
        )
        raw = raw.assign(_epoch=epoch)

        # ``r:ra``/``r:dec`` in a cone result are an alert's position, not
        # Rubin's object position.
        grouped = raw.groupby("diaObjectId", as_index=False).agg(
            ra=("ra", "first"),
            dec=("dec", "first"),
            _first_seen=("_epoch", "min"),
            _last_seen=("_epoch", "max"),
            nDiaSources=("_epoch", "size"),
        )
        # Fink's first-detection field is preferred where present: it covers
        # the object's whole history, not only the alerts in this cone.
        if "firstDiaSourceMjdTai" in raw.columns:
            declared = raw.groupby("diaObjectId")["firstDiaSourceMjdTai"].min()
            grouped["firstDiaSourceMjdTai"] = (
                grouped["diaObjectId"].map(declared).fillna(grouped["_first_seen"])
            )
        else:
            grouped["firstDiaSourceMjdTai"] = grouped["_first_seen"]
        grouped["lastDiaSourceMjdTai"] = grouped["_last_seen"]

        out = normalise(grouped, source=self.name)
        if with_separation:
            out["separation_arcsec"] = (
                out["diaObjectId"].map(separation) if separation is not None else float("nan")
            )
        return out


def build(config: PipelineConfig, **kwargs: Any) -> FinkPool:
    return FinkPool(config, **kwargs)
