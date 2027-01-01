"""Postage stamps from AMPEL's LSST alert archive.

AMPEL serves the three images of an alert at one web address built from the
alert id alone::

    https://lsst-archive.ampel.zeuthen.desy.de/api/lsst/archive/v1/alert/<diaSourceId>/cutouts

The answer is JSON holding ``cutoutScience``, ``cutoutTemplate`` and
``cutoutDifference``, each a FITS file encoded in base64. No token is needed.

* Each worker thread keeps one connection open.
* HTTP 404 means AMPEL holds no such alert; it is reported as a missing image,
  not as a broker fault.
"""

from __future__ import annotations

import base64
import http.client
import json
import threading
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from lenssn.lasair_stamps import decode_fits_sky
from lenssn.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

    from lenssn.config import PipelineConfig

logger = get_logger("ampel_stamps")

#: Image name used here -> the key AMPEL uses in its answer.
PLANES: dict[str, str] = {
    "science": "cutoutScience",
    "template": "cutoutTemplate",
    "difference": "cutoutDifference",
}

#: Answers that mean "you may not" or "slow down". The run stops on the first.
REFUSALS = frozenset({401, 403, 429})


class AmpelStampError(RuntimeError):
    """One alert's images could not be had. ``status`` is AMPEL's HTTP code, if
    any; ``missing`` is True when AMPEL answered but holds no such alert."""

    def __init__(self, message: str, *, status: int | None = None, missing: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.missing = missing


class AmpelRefusedError(AmpelStampError):
    """AMPEL refused the request or asked for a slower rate; not retried."""


def cutout_url(base_url: str, dia_source_id: int) -> str:
    return f"{base_url.rstrip('/')}/alert/{int(dia_source_id)}/cutouts"


class AmpelStampClient:
    """Fetches image triplets, one kept-open connection per worker thread."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 120.0,
        retries: int = 3,
        retry_pause_s: float = 2.0,
        user_agent: str = "lenssn",
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError(f"not a web address: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self._scheme = parts.scheme
        self._host = parts.netloc
        self._path = parts.path.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries
        self.retry_pause_s = retry_pause_s
        self.user_agent = user_agent
        self._local = threading.local()

    @classmethod
    def from_config(cls, config: PipelineConfig) -> AmpelStampClient:
        partc = config.partc
        return cls(
            partc.ampel_stamp_url,
            timeout_s=partc.ampel_timeout_s,
            retries=partc.retries,
            retry_pause_s=partc.ampel_retry_pause_s,
        )

    # -- one HTTP exchange ---------------------------------------------------

    def _connection(self) -> http.client.HTTPConnection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            factory = (
                http.client.HTTPSConnection
                if self._scheme == "https"
                else http.client.HTTPConnection
            )
            connection = factory(self._host, timeout=self.timeout_s)
            self._local.connection = connection
        return connection

    def _drop_connection(self) -> None:
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            connection.close()
            self._local.connection = None

    def _get(self, path: str) -> tuple[int, bytes]:
        """One GET on this thread's connection. Overridden in tests."""
        connection = self._connection()
        try:
            connection.request(
                "GET", path, headers={"User-Agent": self.user_agent, "Connection": "keep-alive"}
            )
            response = connection.getresponse()
            return response.status, response.read()
        except Exception:
            # A connection that failed mid-exchange cannot be reused.
            self._drop_connection()
            raise

    # -- public --------------------------------------------------------------

    def fetch_triplet(self, dia_source_id: int) -> dict[str, np.ndarray]:
        """Science, template and difference image of one alert, in one request.

        Retries broker faults with growing pauses (x3 each time).
        """
        path = f"{self._path}/alert/{int(dia_source_id)}/cutouts"
        last = "no attempt made"
        status: int | None = None
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(self.retry_pause_s * 3 ** (attempt - 1))
            try:
                status, body = self._get(path)
            except (OSError, http.client.HTTPException) as exc:
                status, last = None, f"{type(exc).__name__}: {exc}"
                continue
            if status in REFUSALS:
                raise AmpelRefusedError(f"AMPEL HTTP {status} for {path}", status=status)
            if status >= 500:
                last = f"AMPEL HTTP {status}"
                continue
            if status == 404:
                raise AmpelStampError(
                    f"AMPEL HTTP 404 for {path}: no such alert held", status=status, missing=True
                )
            if status != 200:
                raise AmpelStampError(f"AMPEL HTTP {status} for {path}", status=status)
            try:
                answer = json.loads(body)
                got = {
                    plane: decode_fits_sky(base64.b64decode(answer[key]))
                    for plane, key in PLANES.items()
                }
                planes: dict[str, Any] = {plane: image for plane, (image, _) in got.items()}
                sky = got["science"][1]
                return planes if sky is None else {**planes, "sky": sky}
            except Exception as exc:
                raise AmpelStampError(
                    f"unreadable answer for {path}: {exc}", status=status, missing=True
                ) from exc
        raise AmpelStampError(f"{last} for {path}, after {self.retries} retries", status=status)


__all__ = [
    "PLANES",
    "AmpelRefusedError",
    "AmpelStampClient",
    "AmpelStampError",
    "cutout_url",
]
