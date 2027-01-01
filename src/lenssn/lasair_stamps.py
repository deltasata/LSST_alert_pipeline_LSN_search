"""Postage stamps from Lasair's image links.

Lasair serves the three images of every alert at a plain web address built
from the alert id alone::

    https://lasair.lsst.ac.uk/fits/<diaSourceId>_cutoutScience/
    https://lasair.lsst.ac.uk/fits/<diaSourceId>_cutoutTemplate/
    https://lasair.lsst.ac.uk/fits/<diaSourceId>_cutoutDifference/

Each answer is one FITS file; no token is needed, and Lasair's query service
(with its hourly call budget) is not used.

* Each worker thread keeps one connection open: reconnecting per image is about
  three times slower.
* Lasair answers HTTP 200 with a 4-byte body for an alert it holds no image of.
  That is reported as a missing image, not as a success or a broker fault.
"""

from __future__ import annotations

import http.client
import io
import threading
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import numpy as np

from lenssn.logging_utils import get_logger
from lenssn.stamp_sky import sky_numbers

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("lasair_stamps")

#: Image name used here -> the word Lasair uses in the link.
PLANES: dict[str, str] = {
    "science": "Science",
    "template": "Template",
    "difference": "Difference",
}

#: A FITS file is written in blocks of 2,880 bytes; anything shorter is not one.
FITS_BLOCK = 2880

#: Answers that mean "you may not" or "slow down". The run stops on the first.
REFUSALS = frozenset({401, 403, 429})


class LasairStampError(RuntimeError):
    """One image could not be had. ``status`` is Lasair's HTTP code, if any;
    ``missing`` is True when Lasair answered but holds no image."""

    def __init__(self, message: str, *, status: int | None = None, missing: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.missing = missing


class LasairRefusedError(LasairStampError):
    """Lasair refused the request or asked for a slower rate; not retried."""


def plane_url(base_url: str, dia_source_id: int, plane: str) -> str:
    return f"{base_url.rstrip('/')}/{int(dia_source_id)}_cutout{PLANES[plane]}/"


def decode_fits(body: bytes) -> np.ndarray:
    """The image inside one FITS answer, as 32-bit floats."""
    return decode_fits_sky(body)[0]


def decode_fits_sky(body: bytes) -> tuple[np.ndarray, np.ndarray | None]:
    """The image inside one FITS answer, and how it lies on the sky
    (:mod:`lenssn.stamp_sky`), where the header says so."""
    from astropy.io import fits

    with fits.open(io.BytesIO(body)) as hdus:
        for hdu in hdus:
            if hdu.data is not None:
                return np.asarray(hdu.data, dtype="float32"), sky_numbers(hdu.header)
    raise ValueError("FITS file holds no image")


class LasairStampClient:
    """Fetches image triplets, one kept-open connection per worker thread."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 60.0,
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
    def from_config(cls, config: PipelineConfig) -> LasairStampClient:
        partc = config.partc
        return cls(
            partc.lasair_stamp_url,
            timeout_s=partc.lasair_timeout_s,
            retries=partc.retries,
            retry_pause_s=partc.lasair_retry_pause_s,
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

    def fetch_plane(self, dia_source_id: int, plane: str) -> np.ndarray:
        """One image. Retries broker faults with growing pauses (x3 each time)."""
        return self.fetch_plane_sky(dia_source_id, plane)[0]

    def fetch_plane_sky(
        self, dia_source_id: int, plane: str
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """One image and how it lies on the sky."""
        path = f"{self._path}/{int(dia_source_id)}_cutout{PLANES[plane]}/"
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
                raise LasairRefusedError(f"Lasair HTTP {status} for {path}", status=status)
            if status >= 500:
                last = f"Lasair HTTP {status}"
                continue
            if status != 200:
                raise LasairStampError(f"Lasair HTTP {status} for {path}", status=status)
            if len(body) < FITS_BLOCK:
                raise LasairStampError(
                    f"Lasair answered with {len(body)} bytes for {path}: no image held",
                    status=status,
                    missing=True,
                )
            try:
                return decode_fits_sky(body)
            except Exception as exc:
                raise LasairStampError(
                    f"unreadable FITS for {path}: {exc}", status=status, missing=True
                ) from exc
        raise LasairStampError(f"{last} for {path}, after {self.retries} retries", status=status)

    def fetch_triplet(self, dia_source_id: int) -> dict[str, Any]:
        """Science, template and difference image of one alert, and how they lie
        on the sky (``sky``; the three images of an alert have the same pixels)."""
        got = {plane: self.fetch_plane_sky(dia_source_id, plane) for plane in PLANES}
        planes: dict[str, Any] = {plane: image for plane, (image, _) in got.items()}
        sky = got["science"][1]
        return planes if sky is None else {**planes, "sky": sky}


__all__ = [
    "PLANES",
    "LasairRefusedError",
    "LasairStampClient",
    "LasairStampError",
    "decode_fits",
    "decode_fits_sky",
    "plane_url",
]
