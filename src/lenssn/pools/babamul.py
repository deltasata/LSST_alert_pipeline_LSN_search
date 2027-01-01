"""Babamul: position searches for objects and alerts, light curves and stamps.

Needs a personal token, read from ``BABAMUL_API_TOKEN`` in ``.env``. Searches
take many positions per request and stamps many alerts per request.

* The object position Babamul reports is that of the object's first alert,
  up to about 3 arcsec from Rubin's object position.
* Alerts are found in bulk by position, not by object id.
* Babamul states no request limit; the pace (``min_interval_s``) is set here.
"""

from __future__ import annotations

import base64
import io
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
    PoolUnsupportedError,
    empty_pool,
)
from lenssn.stamp_sky import sky_numbers

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import BabamulPoolConfig, PipelineConfig

logger = get_logger("pools.babamul")

#: Stamp name used here -> Babamul's field.
STAMP_FIELDS = {
    "science": "cutoutScience",
    "template": "cutoutTemplate",
    "difference": "cutoutDifference",
}
#: Extra layers of a stamp file -> the suffix they are stored under.
STAMP_EXTRA_LAYERS = {"UNCERT": "uncertainty", "MASKPLANE": "mask", "PSFIMAGE": "psf"}

#: Fields of one alert kept for a light curve (column here <- Babamul's).
LIGHTCURVE_FIELDS = {
    "diaObjectId": "diaObjectId",
    "diaSourceId": "diaSourceId",
    "midpointMjdTai": "midpointMjdTai",
    "band": "band",
    "psfFlux": "psfFlux",
    "psfFluxErr": "psfFluxErr",
    "apFlux": "apFlux",
    "apFluxErr": "apFluxErr",
    "scienceFlux": "scienceFlux",
    "scienceFluxErr": "scienceFluxErr",
    "snr": "snr",
    "ra": "ra",
    "dec": "dec",
}
#: Babamul's own flags for an alert, kept beside the light curve.
FLAG_FIELDS = ("rock", "star", "near_brightstar", "stationary", "hosted")


class BabamulAuthError(PoolUnavailableError):
    """No token, or Babamul refused it."""


def separation_arcsec(ra1: Any, dec1: Any, ra2: Any, dec2: Any) -> Any:
    """Angle between two positions in arcseconds; inputs in degrees."""
    r1, d1, r2, d2 = (np.radians(np.asarray(v, dtype="float64")) for v in (ra1, dec1, ra2, dec2))
    sin_half = np.sqrt(
        np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    )
    return np.degrees(2 * np.arcsin(np.clip(sin_half, 0, 1))) * 3600


def decode_stamp(encoded: str, *, extra_layers: bool, name: str) -> dict[str, Any]:
    """One stamp as sent by Babamul (base64 FITS, sometimes gzipped) -> arrays."""
    import gzip

    from astropy.io import fits

    raw = base64.b64decode(encoded)
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    planes: dict[str, Any] = {}
    with fits.open(io.BytesIO(raw)) as layers:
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


class BabamulPool:
    """Babamul's LSST service: position searches, alerts, stamps."""

    name = "babamul"

    capabilities = PoolCapabilities(
        bulk_window=False,
        cone=True,
        cutouts=True,
        intervals_complete=False,  # the object search returns no dates
        metered=False,
        has_real_data=True,
        mean_positions=True,
    )

    def __init__(
        self, config: PipelineConfig, *, http: Any = None, token: str | None = None
    ) -> None:
        self.config = config
        self.settings: BabamulPoolConfig = config.pool.babamul
        self._http = http
        self._token = token
        self._lock = threading.Lock()
        self._last_request = 0.0
        self.requests_sent = 0
        self._positions = pd.DataFrame(columns=["diaObjectId", "ra", "dec"])

    # -- requests: every call to Babamul goes through _request ------------------

    def _session(self) -> Any:
        if self._http is None:
            import requests

            self._http = requests.Session()
            self._http.headers["User-Agent"] = self.settings.user_agent
        return self._http

    def _auth(self) -> dict[str, str]:
        if self._token is None:
            from lenssn.config import get_secrets

            token = get_secrets().babamul_api_token
            if token is None:
                raise BabamulAuthError(
                    "BABAMUL_API_TOKEN is not set. Create a token on your profile page at "
                    "https://babamul.caltech.edu/profile and add it to .env."
                )
            self._token = token.get_secret_value()
        return {"Authorization": f"Bearer {self._token}"}

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        """One request, paced and retried. Returns the decoded ``data`` part."""
        settings = self.settings
        url = settings.base_url.rstrip("/") + path
        last = "no attempt made"
        status: int | None = None
        cause: Exception | None = None
        for attempt in range(settings.retries + 1):
            if attempt:
                time.sleep(settings.retry_pause_s * 3 ** (attempt - 1))
            with self._lock:
                wait = self._last_request + settings.min_interval_s - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self._last_request = time.monotonic()
                self.requests_sent += 1
            try:
                response = self._session().request(
                    method, url, headers=self._auth(), timeout=settings.timeout_s, **kwargs
                )
            except BabamulAuthError:
                raise
            except Exception as exc:
                status, last, cause = None, f"{type(exc).__name__}: {exc}", exc
                if (
                    type(exc).__name__ == "ReadTimeout"
                    and settings.retries_after_silence is not None
                    and attempt >= settings.retries_after_silence
                ):
                    raise PoolUnavailableError(f"Babamul: {last} for {path}") from exc
                continue
            cause = None
            status = response.status_code
            if status == 401:
                raise BabamulAuthError(
                    "Babamul refused the token (HTTP 401). Tokens expire; create a new one "
                    "on https://babamul.caltech.edu/profile and put it in .env.",
                    status=401,
                )
            if status == 429 or status >= 500:
                last = f"HTTP {status}: {response.text[:160]}"
                continue
            if status != 200:
                raise PoolUnavailableError(
                    f"Babamul HTTP {status} for {path}: {response.text[:200]}", status=status
                )
            body = response.json()
            return body.get("data", body) if isinstance(body, dict) else body
        raise PoolUnavailableError(
            f"Babamul: {last} for {path}, after {settings.retries} retries", status=status
        ) from cause

    # -- status -----------------------------------------------------------------

    def status(self) -> PoolStatus:
        try:
            self._request("GET", "/profile")
        except Exception as exc:
            return PoolStatus(self.name, False, f"{type(exc).__name__}: {str(exc)[:120]}")
        return PoolStatus(self.name, True, "token accepted; LSST alerts served")

    def fetch_window(
        self,
        *,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        raise PoolUnsupportedError(
            "Babamul is searched by position here; it has no table of objects by "
            "first-detection date."
        )

    # -- position searches --------------------------------------------------------

    def _batches(self, items: Sequence[Any]) -> list[Sequence[Any]]:
        step = self.settings.positions_per_request
        return [items[i : i + step] for i in range(0, len(items), step)]

    def _search(
        self, kind: str, numbered: Sequence[tuple[int, float, float]], radius_arcsec: float
    ) -> dict[int, list[dict[str, Any]]]:
        """The objects or alerts (``kind``) at each position; keys are the given numbers.

        Babamul refuses an answer above 256 MB. How large an answer is depends
        on the alerts at the positions, which are not known beforehand, so a
        refused request is asked again in two halves, as often as needed.
        """
        payload = {
            "radius_arcsec": float(radius_arcsec),
            "coordinates": {str(n): [float(ra), float(dec)] for n, ra, dec in numbered},
        }
        try:
            data = self._request("POST", f"/surveys/LSST/{kind}/cone-search", json=payload)
        except PoolUnavailableError as exc:
            too_large = exc.status == 400 and "exceed" in str(exc)
            if not too_large or len(numbered) < 2:
                raise
            middle = len(numbered) // 2
            return {
                **self._search(kind, numbered[:middle], radius_arcsec),
                **self._search(kind, numbered[middle:], radius_arcsec),
            }
        return {int(k): list(v) for k, v in (data or {}).items()}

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
        frames, _ = self.fetch_cones([(0, ra, dec)], radius_arcsec, with_separation=with_separation)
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

        ``positions_per_request`` positions go in each request. The position
        returned for an object is that of its first alert; the search is
        widened by ``position_buffer_arcsec`` and the cut at ``radius_arcsec``
        is made here, so ``separation_arcsec`` is centre to first-alert
        position. Dates are not returned: ``firstDiaSourceMjdTai`` and
        ``lastDiaSourceMjdTai`` stay empty until rebuilt from the alerts
        (``capabilities.intervals_complete`` is False).

        ``stop_mjds`` and ``max_workers`` are accepted for the shared
        interface and ignored: the object search has no date filter, and
        requests go one after another.
        """
        search_radius = radius_arcsec + self.settings.position_buffer_arcsec
        keyed = list(enumerate(centres))
        results: dict[Any, pd.DataFrame] = {}
        stats = {"cones": 0, "failed": 0, "requests": 0}
        iterator: Any = self._batches(keyed)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc="Babamul searches", unit="request")
        for batch in iterator:
            stats["requests"] += 1
            try:
                found = self._search(
                    "objects", [(n, ra, dec) for n, (_, ra, dec) in batch], search_radius
                )
            except BabamulAuthError:
                raise
            except Exception as exc:
                logger.warning("Babamul search batch of %d failed: %s", len(batch), exc)
                stats["failed"] += len(batch)
                continue
            stats["cones"] += len(batch)
            for number, (key, ra, dec) in batch:
                # Solar-system entries have non-numeric ids ("sso...") and are dropped.
                rows = [o for o in found.get(number, []) if str(o.get("objectId", "")).isdigit()]
                if not rows:
                    results[key] = empty_pool()
                    continue
                frame = pd.DataFrame(
                    {
                        "diaObjectId": [int(o["objectId"]) for o in rows],
                        "ra": [float(o["ra"]) for o in rows],
                        "dec": [float(o["dec"]) for o in rows],
                    }
                ).drop_duplicates("diaObjectId")
                frame["firstDiaSourceMjdTai"] = np.nan
                frame["lastDiaSourceMjdTai"] = np.nan
                frame["nDiaSources"] = 0
                frame["separation_arcsec"] = separation_arcsec(ra, dec, frame["ra"], frame["dec"])
                frame = frame[frame["separation_arcsec"] <= radius_arcsec].reset_index(drop=True)
                self.remember_positions(frame)
                if not with_separation:
                    frame = frame.drop(columns=["separation_arcsec"])
                results[key] = frame
        return results, stats

    # -- alerts -----------------------------------------------------------------

    def fetch_alerts(
        self, objects: pd.DataFrame, *, progress: bool = False
    ) -> list[dict[str, Any]]:
        """Every alert of the given objects, as Babamul's records.

        ``objects`` needs ``diaObjectId``, ``ra``, ``dec``. A circle of
        ``history_radius_arcsec`` is searched round each object and only the
        alerts carrying that object's id are kept, each once.
        """
        numbered = [
            (int(o), float(ra), float(dec))
            for o, ra, dec in zip(
                objects["diaObjectId"], objects["ra"], objects["dec"], strict=True
            )
        ]
        kept: dict[int, dict[str, Any]] = {}
        iterator: Any = self._batches(numbered)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc="Babamul alerts", unit="request")
        for batch in iterator:
            found = self._search("alerts", batch, self.settings.history_radius_arcsec)
            for object_id, alerts in found.items():
                for alert in alerts:
                    if str(alert.get("objectId")) == str(object_id):
                        kept[int(alert["candid"])] = alert
        return list(kept.values())

    def fetch_lightcurves(self, objects: pd.DataFrame, *, progress: bool = False) -> pd.DataFrame:
        """One row per alert with its fluxes (nJy) and Babamul's flags."""
        rows = []
        for alert in self.fetch_alerts(objects, progress=progress):
            candidate = alert.get("candidate", {})
            row = {ours: candidate.get(theirs) for ours, theirs in LIGHTCURVE_FIELDS.items()}
            row["diaObjectId"] = int(alert["objectId"])
            row["diaSourceId"] = int(alert["candid"])
            properties = alert.get("properties") or {}
            for flag in FLAG_FIELDS:
                row[f"babamul_{flag}"] = properties.get(flag)
            rows.append(row)
        columns = [*LIGHTCURVE_FIELDS, *(f"babamul_{f}" for f in FLAG_FIELDS)]
        if not rows:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(rows)[columns]

    def fetch_source_histories(
        self,
        dia_object_ids: Sequence[int],
        *,
        chunk_size: int | None = None,
        columns: str | None = None,
        positions: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Every alert of the given objects: id, time and position.

        Babamul finds alerts by position, so the objects' positions are
        needed: from ``positions`` or, failing that, from those this pool has
        returned or been given (:meth:`remember_positions`).
        """
        empty = pd.DataFrame(columns=["diaObjectId", "diaSourceId", "midpointMjdTai", "ra", "dec"])
        ids = [int(i) for i in dia_object_ids]
        if not ids:
            return empty
        known = self._positions if positions is None else positions
        frame = known[known["diaObjectId"].isin(ids)].drop_duplicates("diaObjectId")
        absent = len(set(ids)) - len(frame)
        if absent:
            raise PoolUnavailableError(
                f"Babamul needs a position to look alerts up, and {absent} of {len(set(ids))} "
                f"objects have none known to this route"
            )
        lightcurves = self.fetch_lightcurves(frame)
        return lightcurves[list(empty.columns)] if not lightcurves.empty else empty

    def remember_positions(self, objects: pd.DataFrame) -> None:
        """Note the positions of objects whose alerts will be asked for by id."""
        fresh = objects[["diaObjectId", "ra", "dec"]].astype({"diaObjectId": "int64"})
        self._positions = pd.concat([self._positions, fresh], ignore_index=True).drop_duplicates(
            "diaObjectId", keep="last"
        )

    # -- stamps -----------------------------------------------------------------

    def fetch_stamp_batch(
        self, dia_source_ids: Sequence[int], *, extra_layers: bool = True
    ) -> dict[int, dict[str, Any]]:
        """The stamps of up to ``stamps_per_request`` alerts in one request.

        Returns ``{diaSourceId: planes}`` for the alerts Babamul holds; an
        alert it does not hold, or whose stamps are incomplete, is absent.
        """
        data = self._request(
            "POST", "/surveys/LSST/cutouts", json={"candids": [int(i) for i in dia_source_ids]}
        )
        out: dict[int, dict[str, Any]] = {}
        for item in (data or {}).get("cutouts", []):
            try:
                planes: dict[str, Any] = {}
                for name, field in STAMP_FIELDS.items():
                    planes.update(decode_stamp(item[field], extra_layers=extra_layers, name=name))
            except Exception as exc:
                logger.warning("Babamul stamps unreadable for %s: %s", item.get("candid"), exc)
                continue
            out[int(item["candid"])] = planes
        return out

    def fetch_cutouts(self, dia_source_id: int) -> CutoutSet:
        planes = self.fetch_stamp_batch([dia_source_id], extra_layers=False).get(int(dia_source_id))
        if planes is None:
            return CutoutSet(int(dia_source_id), None, None, None, source=self.name)
        return CutoutSet(
            int(dia_source_id),
            planes["science"],
            planes["template"],
            planes["difference"],
            source=self.name,
        )


def build(config: PipelineConfig, **kwargs: Any) -> BabamulPool:
    return BabamulPool(config, **kwargs)
