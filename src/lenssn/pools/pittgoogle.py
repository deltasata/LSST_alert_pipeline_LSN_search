"""Pitt-Google: objects from the BigQuery alert archive, stamps from alert files.

The real LSST alerts are in the project ``pitt-alert-broker``; the project
``ardent-cycling-243415`` holds only simulated LSST data. Queries go through
:func:`lenssn.bq.run_query`, so the cost limits apply. The alert files are in
a requester-pays bucket.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pandas as pd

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


class PittGooglePool:
    """Companion pool read from Pitt-Google's BigQuery tables."""

    name = "pittgoogle"
    capabilities = PoolCapabilities(
        bulk_window=True,
        cone=True,
        cutouts=True,  # stamps are inside the Avro alert files
        # Window and cone queries both aggregate over diaSource and
        # prvDiaSources, so the intervals are complete.
        intervals_complete=True,
        max_rows_per_call=None,
        max_calls_per_hour=None,
        max_cone_radius_arcsec=None,  # no server-side cap; the cost limit applies
        metered=True,  # bytes scanned are billed
        # Real alerts are in `pitt-alert-broker.lsst`; `ardent-cycling-243415`
        # holds only simulated data.
        has_real_data=True,
    )

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    # -- table -------------------------------------------------------------

    @property
    def table_fqn(self) -> str:
        """The table to query: ``bigquery.science_table_fqn`` if set, else the resolved one.

        Table discovery works from metadata and cannot see that a table's
        ``diaObject`` column is entirely NULL, hence the explicit setting.
        """
        return self.config.bigquery.science_table_fqn or self.config.bigquery.require_table_fqn()

    @property
    def _is_partitioned(self) -> bool:
        """True for the resolved table; an explicit science table may be unpartitioned."""
        return self.table_fqn == self.config.bigquery.table_fqn

    # -- interface ---------------------------------------------------------

    def status(self) -> PoolStatus:
        try:
            from lenssn import bq

            client = bq.get_client(self.config)
            table = client.get_table(self.table_fqn)
        except Exception as exc:  # status never raises
            return PoolStatus(self.name, False, f"{type(exc).__name__}: {str(exc)[:120]}")

        simulated = "ardent-cycling-243415" in self.table_fqn
        return PoolStatus(
            name=self.name,
            available=True,
            detail=(
                f"{self.table_fqn} reachable, but ardent-cycling-243415 holds only "
                f"SIMULATED LSST data -- point bigquery.source_project at "
                f"pitt-alert-broker for the real stream"
                if simulated
                else f"{self.table_fqn} reachable (real Rubin/LSST alerts)"
            ),
            n_alerts=table.num_rows,
            schema_version=self.table_fqn.rsplit(".", 1)[-1],
        )

    def fetch_window(
        self,
        *,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        return self._query(limit=limit, start_mjd=start_mjd, end_mjd=end_mjd)

    def fetch_cone(
        self, ra: float, dec: float, radius_arcsec: float, *, limit: int | None = None
    ) -> pd.DataFrame:
        # The query selects a bounding box; the caller applies the exact
        # great-circle cut.
        import math

        ddec = radius_arcsec / 3600.0
        dra = ddec / max(math.cos(math.radians(dec)), 1e-6)
        extra = (
            f"AND obj.ra BETWEEN {ra - dra} AND {ra + dra} "
            f"AND obj.dec BETWEEN {dec - ddec} AND {dec + ddec}"
        )
        return self._query(limit=limit, extra_where=extra)

    def fetch_cutouts(
        self,
        dia_source_id: int,
        *,
        dia_object_id: int | None = None,
        publish_date: str | None = None,
        schema_version: str | None = None,
    ) -> CutoutSet:
        """Stamps from the alert file in Pitt-Google's bucket.

        The bucket holds one Avro file per alert, named
        ``<version>/kafkaPublishTimestamp=<date>/diaObjectId=<id>/diaSourceId=<id>.avro``.
        All four parts are needed to name it; the Pitt-Google light curves
        carry the date and version. The bucket is requester-pays: the
        caller's project is billed, and its service account needs the
        "Service Usage Consumer" role on that project.
        """
        if dia_object_id is None or publish_date is None or schema_version is None:
            raise PoolUnsupportedError(
                "Pitt-Google alert files are named by schema version, publish date, "
                "diaObjectId and diaSourceId; pass all of them (the pittgoogle light "
                "curves carry publish_date and schema_version)."
            )
        raw = download_alert_avro(
            self.config,
            schema_version=schema_version,
            publish_date=publish_date,
            dia_object_id=int(dia_object_id),
            dia_source_id=int(dia_source_id),
        )
        planes = planes_from_avro(raw)
        return CutoutSet(
            dia_source_id=int(dia_source_id),
            science=planes.get("science"),
            template=planes.get("template"),
            difference=planes.get("difference"),
            source=self.name,
        )

    # -- implementation ----------------------------------------------------

    def _query(
        self,
        *,
        limit: int | None = None,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        extra_where: str = "",
    ) -> pd.DataFrame:
        from lenssn import bq

        # First, last and count are computed from the alerts (diaSource plus
        # the unnested prvDiaSources) rather than read from diaObject, where
        # these fields can be absent or empty.
        interval = ""
        if start_mjd is not None:
            interval += f" HAVING MAX(mjd) >= {start_mjd}"
        if end_mjd is not None:
            interval += (" AND" if interval else " HAVING") + f" MIN(mjd) <= {end_mjd}"

        sql = f"""
        WITH epochs AS (
          SELECT diaSource.diaObjectId AS diaObjectId, diaObject.ra AS ra,
                 diaObject.dec AS dec, diaSource.midpointMjdTai AS mjd
          FROM `{self.table_fqn}`
          WHERE diaSource.diaObjectId IS NOT NULL
          UNION ALL
          SELECT diaSource.diaObjectId, diaObject.ra, diaObject.dec, p.midpointMjdTai
          FROM `{self.table_fqn}`, UNNEST(prvDiaSources) AS p
          WHERE diaSource.diaObjectId IS NOT NULL
        ),
        obj AS (
          SELECT diaObjectId,
                 ANY_VALUE(ra)  AS ra,
                 ANY_VALUE(dec) AS dec,
                 MIN(mjd) AS firstDiaSourceMjdTai,
                 MAX(mjd) AS lastDiaSourceMjdTai,
                 COUNT(*) AS nDiaSources
          FROM epochs GROUP BY diaObjectId{interval}
        )
        SELECT diaObjectId, ra, dec, firstDiaSourceMjdTai, lastDiaSourceMjdTai, nDiaSources
        FROM obj
        WHERE TRUE {extra_where}
        {f"LIMIT {int(limit)}" if limit else ""}
        """

        try:
            frame = bq.run_query(
                sql,
                config=self.config,
                # An unpartitioned science table has no partition column to
                # filter on; the per-query size limit still applies.
                require_partition_filter=self._is_partitioned,
                label="pool:pittgoogle",
            )
        except Exception as exc:
            raise PoolUnavailableError(f"pittgoogle pool query failed: {exc}") from exc

        if frame.empty:
            return empty_pool()
        return normalise(frame, source=self.name)


def build(config: PipelineConfig, **_: Any) -> PittGooglePool:
    return PittGooglePool(config)


# ---------------------------------------------------------------------------
# the alert files (Avro, one per alert, stamps inside)
# ---------------------------------------------------------------------------

#: Pitt-Google's LSST alert-file bucket. Requester pays.
ALERT_BUCKET = "pitt-alert-broker-lsst_alerts"


def alert_object_name(
    *, schema_version: str, publish_date: str, dia_object_id: int, dia_source_id: int
) -> str:
    """The file name inside the bucket, in Pitt-Google's layout."""
    return (
        f"{schema_version}/kafkaPublishTimestamp={publish_date}/"
        f"diaObjectId={int(dia_object_id)}/diaSourceId={int(dia_source_id)}.avro"
    )


def download_alert_avro(
    config: PipelineConfig,
    *,
    schema_version: str,
    publish_date: str,
    dia_object_id: int,
    dia_source_id: int,
) -> bytes:
    """One alert file, as bytes. Raises PermissionError when access is refused."""
    from google.api_core import exceptions as gexc
    from google.auth.exceptions import DefaultCredentialsError

    from lenssn.config import get_secrets

    project = get_secrets().require_gcp_project()
    bucket_name = config.cutouts.bucket or ALERT_BUCKET
    client = _storage_client(project)
    bucket = client.bucket(bucket_name, user_project=project)  # requester pays
    name = alert_object_name(
        schema_version=schema_version,
        publish_date=publish_date,
        dia_object_id=dia_object_id,
        dia_source_id=dia_source_id,
    )
    try:
        data: bytes = bucket.blob(name).download_as_bytes()
    except (gexc.Unauthorized, DefaultCredentialsError) as exc:
        raise PermissionError(
            f"no usable Google credentials for the alert-file download: {str(exc)[:160]}"
        ) from exc
    except gexc.Forbidden as exc:
        raise PermissionError(
            f"{bucket_name} is a requester-pays bucket and the service account cannot "
            f"charge project {project}: grant it roles/serviceusage.serviceUsageConsumer "
            f"(Service Usage Consumer) on {project}. ({str(exc)[:120]})"
        ) from exc
    except gexc.NotFound as exc:
        raise PoolUnavailableError(f"no alert file {name} in {bucket_name}") from exc
    return data


_STORAGE_CLIENTS: dict[str, Any] = {}


def _storage_client(project: str) -> Any:
    """A Cloud Storage client built from the same key file BigQuery uses.

    Built explicitly because the library's default credential lookup does not
    see the key named in ``.env``.
    """
    from google.cloud import storage  # type: ignore[attr-defined]
    from google.oauth2 import service_account

    from lenssn.config import get_secrets

    if project not in _STORAGE_CLIENTS:
        secrets = get_secrets()
        if secrets.google_application_credentials is not None:
            credentials = service_account.Credentials.from_service_account_file(
                str(secrets.require_credentials())
            )
            _STORAGE_CLIENTS[project] = storage.Client(project=project, credentials=credentials)
        else:
            _STORAGE_CLIENTS[project] = storage.Client(project=project)
    return _STORAGE_CLIENTS[project]


def planes_from_avro(raw: bytes) -> dict[str, Any]:
    """The three stamps out of one alert file, as 2-D arrays.

    Each stamp is a FITS image, usually gzip-compressed, inside the Avro
    record (``cutoutScience`` etc.); a missing stamp is left out of the result.
    """
    import gzip
    import io

    import fastavro
    import numpy as np
    from astropy.io import fits

    from lenssn.stamp_sky import sky_numbers

    planes: dict[str, Any] = {}
    record = next(iter(fastavro.reader(io.BytesIO(raw))), None)
    if not isinstance(record, dict):
        return planes
    for key, field in (
        ("science", "cutoutScience"),
        ("template", "cutoutTemplate"),
        ("difference", "cutoutDifference"),
    ):
        blob = record.get(field)
        if not blob:
            continue
        if isinstance(blob, dict):
            blob = blob.get("stampData")
        if not blob:
            continue
        payload = gzip.decompress(blob) if bytes(blob[:2]) == b"\x1f\x8b" else bytes(blob)
        try:
            with fits.open(io.BytesIO(payload)) as hdul:
                hdu = next((h for h in hdul if getattr(h, "data", None) is not None), None)
                planes[key] = np.asarray(hdu.data, dtype=float) if hdu is not None else None
                sky = sky_numbers(hdu.header) if hdu is not None and key == "science" else None
                if sky is not None:
                    planes["sky"] = sky
        except Exception:  # not FITS: try a raw array
            try:
                planes[key] = np.array(json.loads(payload), dtype=float)
            except Exception:
                planes[key] = None
        if planes.get(key) is None:
            planes.pop(key, None)
    return planes
