"""Typed configuration for the pipeline.

Settings come from ``config/pipeline.yaml`` and are validated on load.
Secrets come from ``.env`` or the environment through :class:`Secrets` and
are held as ``SecretStr`` so that they do not appear in a printout.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/lenssn/config.py -> src/lenssn -> src -> <repo root>
REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Final[Path] = REPO_ROOT / "config" / "pipeline.yaml"
DEFAULT_ENV_PATH: Final[Path] = REPO_ROOT / ".env"


class _Base(BaseModel):
    """Base model that rejects unknown keys, so a misspelt setting is an error."""

    model_config = ConfigDict(extra="forbid")


class MissingDiscoveryError(RuntimeError):
    """A value that discovery fills in is still null; no default is assumed."""


# Paths


class PathsConfig(_Base):
    data_root: Path
    raw: Path
    interim: Path
    candidates: Path
    cutouts: Path
    catalogs: Path
    logs: Path
    docs: Path

    def resolved(self, root: Path) -> PathsConfig:
        """Return a copy with every path made absolute against ``root``."""
        return PathsConfig(**{name: root / value for name, value in self.model_dump().items()})

    def mkdirs(self) -> None:
        """Create every directory."""
        for value in self.model_dump().values():
            Path(value).mkdir(parents=True, exist_ok=True)


# BigQuery


class CostGuardConfig(_Base):
    """Limits on the bytes BigQuery may scan, which is what it bills for."""

    max_gb_scanned: float = Field(gt=0)
    monthly_budget_gb: float = Field(gt=0)
    daily_budget_gb: float | None = Field(default=None, gt=0)
    ledger_path: Path
    usd_per_tib: float = Field(gt=0)

    @model_validator(mode="after")
    def _budget_exceeds_single_query(self) -> CostGuardConfig:
        if self.monthly_budget_gb < self.max_gb_scanned:
            raise ValueError(
                f"monthly_budget_gb ({self.monthly_budget_gb}) is below "
                f"max_gb_scanned ({self.max_gb_scanned}): no single query could "
                f"ever run."
            )
        return self


class BigQueryConfig(_Base):
    source_project: str
    dataset: str
    table: str | None = None
    table_fqn: str | None = None
    #: The table whose diaObject records are populated. Discovery resolves
    #: `table_fqn` from metadata alone, which cannot tell that a column is
    #: entirely NULL.
    science_table_fqn: str | None = None
    location: str | None = None
    partition_column: str
    clustering_columns: list[str]
    use_storage_read_api: bool
    cost_guard: CostGuardConfig

    def require_table_fqn(self) -> str:
        """The fully-qualified alert table; raises if it has not been resolved."""
        if self.table_fqn:
            return self.table_fqn
        if self.table:
            return f"{self.source_project}.{self.dataset}.{self.table}"
        raise MissingDiscoveryError(
            "bigquery.table_fqn is not set in config/pipeline.yaml.\n"
            "The LSST alert table's version suffix changes with the alert "
            "schema, so it is resolved at runtime rather than hardcoded.\n"
            "Run:  lenssn discover-schema"
        )


# Lasair


class LasairKafkaConfig(_Base):
    broker: str
    topic: str | None = None
    group_id: str
    retention_days: int = Field(gt=0)
    poll_timeout_s: float = Field(gt=0)
    batch_size: int = Field(gt=0)

    def require_topic(self) -> str:
        if not self.topic:
            raise MissingDiscoveryError(
                "lasair.kafka.topic is not set in config/pipeline.yaml.\n"
                "Run:  lenssn discover-topics"
            )
        return self.topic


class LasairApiLimits(_Base):
    """Limits of a standard Lasair token."""

    max_calls_per_hour: int = Field(gt=0)
    max_rows_per_query: int = Field(gt=0)
    max_rows_per_call: int = Field(gt=0)
    notebook_call_hard_stop: int = Field(gt=0)

    @model_validator(mode="after")
    def _call_budget_is_coherent(self) -> LasairApiLimits:
        if self.max_rows_per_call > self.max_rows_per_query:
            raise ValueError(
                f"max_rows_per_call ({self.max_rows_per_call}) exceeds "
                f"max_rows_per_query ({self.max_rows_per_query})."
            )
        if self.notebook_call_hard_stop > self.max_calls_per_hour:
            raise ValueError(
                f"notebook_call_hard_stop ({self.notebook_call_hard_stop}) exceeds "
                f"the hourly budget ({self.max_calls_per_hour})."
            )
        return self


class LasairConfig(_Base):
    api_endpoint: str
    kafka: LasairKafkaConfig
    api_limits: LasairApiLimits

    @field_validator("api_endpoint")
    @classmethod
    def _must_be_the_lsst_instance(cls, value: str) -> str:
        """Reject an endpoint that names the ZTF instance of Lasair.

        The ZTF instance answers without error, for the other survey. The LSST
        API host is ``api.lasair.lsst.ac.uk``; the ZTF one is
        ``lasair-ztf.lsst.ac.uk``. Both lie under ``lsst.ac.uk``, so "contains
        lsst" is only a weak check and the test that decides is the absence of
        "ztf". For the Kafka broker, the survey is read from the broker itself
        by :func:`lenssn.discovery.identify_broker_survey`.
        """
        lowered = value.lower()

        if "ztf" in lowered:
            raise ValueError(
                f"lasair.api_endpoint = {value!r} names the ZTF instance.\n"
                "It does not error -- it returns well-formed results for the "
                "wrong survey. Use the LSST instance: "
                "https://api.lasair.lsst.ac.uk/api"
            )
        if "lsst" not in lowered:
            raise ValueError(
                f"lasair.api_endpoint = {value!r} does not contain 'lsst'.\n"
                "Point this at the LSST instance, e.g. "
                "https://api.lasair.lsst.ac.uk/api"
            )
        return value


# Brokers and pipeline parts


class FinkPoolConfig(_Base):
    base_url: str
    timeout_s: float = Field(gt=0)
    min_interval_s: float = Field(ge=0)
    #: Most requests one run may send to Fink. The cone route sends one per
    #: Set A object, and Fink asks for at most ~10,000 requests per run, and
    #: that rarely. 0 disables the guard.
    max_requests_per_run: int = Field(default=10000, ge=0)
    #: Attempts per cone before giving up. Fink's HTTP 502 answers are
    #: transient and come in bursts.
    cone_retries: int = Field(default=3, ge=1)


class AlercePoolConfig(_Base):
    """ALeRCE: the query service (TAP) and the stamp service. No account."""

    tap_url: str = "https://tap.alerce.online/tap"
    api_url: str = "https://api-lsst.alerce.online"
    user_agent: str = "lenssn"
    timeout_s: float = Field(default=600.0, gt=0)
    #: Shortest time between two requests to ALeRCE, of any kind. ALeRCE
    #: closes for ~5 min after too many requests from one address (about
    #: 1,400 in one minute is too many). 0.5 s is 600 requests per 5 minutes.
    min_interval_s: float = Field(default=0.5, ge=0)
    #: On "too many requests" (HTTP 429): pause this long, this many times.
    rate_limit_pause_s: float = Field(default=120.0, ge=0)
    rate_limit_waits: int = Field(default=4, ge=0)
    #: Retries of a broker fault; pauses of retry_pause_s x 1, 3, 9...
    retries: int = Field(default=3, ge=0)
    retry_pause_s: float = Field(default=2.0, ge=0)
    #: The same for a request that got no answer at all within timeout_s
    #: (null: as ``retries``).
    retries_after_silence: int | None = Field(default=None, ge=0)
    #: Positions sent in one uploaded table for Part B's position search.
    positions_per_upload: int = Field(default=5000, gt=0)
    #: The search runs on ALeRCE's mean position; the cut is made on Rubin's
    #: object position. They differ by up to ~1.2 arcsec, so the search is
    #: widened by this much.
    position_buffer_arcsec: float = Field(default=2.0, ge=0)
    #: Objects per uploaded list.
    upload_chunk_size: int = Field(default=20000, gt=0)
    #: Rows ALeRCE returns for one query at most (its stated hard limit).
    max_rows: int = Field(default=1_000_000, gt=0)
    #: A search by first-detection date is split into pieces this long.
    window_chunk_days: float = Field(default=2.0, gt=0)


class BabamulPoolConfig(_Base):
    """Babamul: position searches, alerts and stamps. Needs BABAMUL_API_TOKEN."""

    base_url: str = "https://babamul.caltech.edu/api/babamul"
    user_agent: str = "lenssn"
    timeout_s: float = Field(default=600.0, gt=0)
    #: Shortest time between two requests. Babamul states no limit.
    min_interval_s: float = Field(default=0.2, ge=0)
    retries: int = Field(default=3, ge=0)
    retry_pause_s: float = Field(default=2.0, ge=0)
    #: The same for a request that got no answer at all within timeout_s
    #: (null: as ``retries``).
    retries_after_silence: int | None = Field(default=None, ge=0)
    #: Positions per search request (Babamul allows 1 to 1,000).
    positions_per_request: int = Field(default=1000, gt=0, le=1000)
    #: Alerts per stamp request (Babamul allows 1 to 100).
    stamps_per_request: int = Field(default=100, gt=0, le=100)
    #: Stamp requests in flight at once.
    max_workers: int = Field(default=12, ge=1, le=12)
    #: Babamul's object position is its first alert's, up to ~3 arcsec from
    #: Rubin's object position; object searches are widened by this much.
    position_buffer_arcsec: float = Field(default=3.0, ge=0)
    #: Radius of the circle searched round an object to collect its alerts.
    history_radius_arcsec: float = Field(default=5.0, gt=0)


class AlertsConfig(_Base):
    """Where the candidate set (Set A) comes from."""

    source: str
    fallback: list[str] = Field(default_factory=list)

    @field_validator("source")
    @classmethod
    def _known(cls, value: str) -> str:
        known = {"lasair_rest", "lasair_kafka"}
        if value not in known:
            raise ValueError(f"alerts.source {value!r} not one of {sorted(known)}")
        return value

    @field_validator("fallback")
    @classmethod
    def _known_fallbacks(cls, value: list[str]) -> list[str]:
        known = {"lasair_rest", "lasair_kafka"}
        bad = [v for v in value if v not in known]
        if bad:
            raise ValueError(f"alerts.fallback has unknown sources {bad}; known {sorted(known)}")
        return value


class PoolConfig(_Base):
    """Which broker supplies the unfiltered companion pool."""

    provider: str
    fallback: list[str] = Field(default_factory=list)
    require_real_data: bool = True
    fink: FinkPoolConfig
    alerce: AlercePoolConfig = Field(default_factory=AlercePoolConfig)
    babamul: BabamulPoolConfig = Field(default_factory=BabamulPoolConfig)

    @field_validator("provider")
    @classmethod
    def _known(cls, value: str) -> str:
        known = {"fink", "pittgoogle", "alerce", "babamul"}
        if value not in known:
            raise ValueError(f"pool.provider {value!r} not one of {sorted(known)}")
        return value

    @field_validator("fallback")
    @classmethod
    def _known_fallbacks(cls, value: list[str]) -> list[str]:
        known = {"fink", "pittgoogle", "alerce", "babamul"}
        bad = [v for v in value if v not in known]
        if bad:
            raise ValueError(
                f"pool.fallback contains unknown providers {bad}; known {sorted(known)}"
            )
        return value


class CensusConfig(_Base):
    window_hours: float = Field(gt=0)
    min_window_hours: float = Field(gt=0)
    divergence_fraction: float = Field(gt=0, lt=1)
    trailing_nights: int = Field(gt=0)

    @model_validator(mode="after")
    def _floor_below_ceiling(self) -> CensusConfig:
        if self.min_window_hours > self.window_hours:
            raise ValueError(
                f"census.min_window_hours ({self.min_window_hours}) exceeds "
                f"window_hours ({self.window_hours}); the adaptive-T loop could "
                f"never terminate sensibly."
            )
        return self


class SherlockFilterConfig(_Base):
    glat_abs_min: float = Field(ge=0)
    n_dia_sources_min: int = Field(ge=1)
    first_detection_within_days: float = Field(gt=0)
    require_tns_null: bool
    exclude_classifications: list[str]
    host_sep_arcsec_min: float = Field(ge=0)
    host_sep_arcsec_max: float = Field(gt=0)
    #: Source of the detection count for the ``n_dia_sources_min`` cut.
    #: "pittgoogle": each object's alerts observed up to the end of the window,
    #: counted over the whole Pitt-Google archive (Babamul when Pitt-Google
    #: cannot answer); objects without a Sherlock row are kept, with no class;
    #: only objects with an alert inside the window (see ``lenssn.parta``).
    #: "lasair": Lasair's column, which is Rubin's own counter and runs low
    #: for objects seen in back-to-back visits. "alerce": an object below the
    #: cut at Lasair is kept if ALeRCE, which counts the alerts themselves,
    #: has enough. With "lasair" and "alerce", objects without a Sherlock row
    #: are left out.
    detection_count_from: str = "pittgoogle"
    #: Lasair calls the recount may use, out of 100 calls per hour.
    recount_call_limit: int = Field(default=60, ge=1, le=100)
    #: "pittgoogle" only: objects first detected up to this many days before
    #: the window are kept too, if they have an alert inside the window.
    lookback_days: float = Field(default=0.0, ge=0)
    #: "pittgoogle" only: Lasair calls one Set A may use, out of 100 per hour.
    lasair_call_limit: int = Field(default=60, ge=2, le=100)

    @field_validator("detection_count_from")
    @classmethod
    def _known_count_source(cls, value: str) -> str:
        known = {"pittgoogle", "lasair", "alerce"}
        if value not in known:
            raise ValueError(
                f"sherlock_filter.detection_count_from {value!r} not one of {sorted(known)}"
            )
        return value

    @field_validator("exclude_classifications")
    @classmethod
    def _normalise(cls, value: list[str]) -> list[str]:
        return [v.strip().upper() for v in value]

    @model_validator(mode="after")
    def _host_separation_window_is_ordered(self) -> SherlockFilterConfig:
        if self.host_sep_arcsec_min >= self.host_sep_arcsec_max:
            raise ValueError(
                f"host_sep_arcsec_min ({self.host_sep_arcsec_min}) must be below "
                f"host_sep_arcsec_max ({self.host_sep_arcsec_max})."
            )
        return self


class PairSearchConfig(_Base):
    radius_arcsec: float = Field(gt=0)
    radius_arcsec_min: float = Field(ge=0)
    time_gap_days_max: float = Field(gt=0)
    healpix_order: int = Field(ge=0, le=29)
    healpix_nside: int = Field(gt=0)
    healpix_nest: bool

    @model_validator(mode="after")
    def _check(self) -> PairSearchConfig:
        if self.radius_arcsec_min >= self.radius_arcsec:
            raise ValueError(
                f"pair_search.radius_arcsec_min ({self.radius_arcsec_min}) must be "
                f"below radius_arcsec ({self.radius_arcsec})."
            )
        if self.healpix_nside != 2**self.healpix_order:
            raise ValueError(
                f"healpix_nside ({self.healpix_nside}) is not 2**healpix_order "
                f"(2**{self.healpix_order} = {2**self.healpix_order})."
            )
        # A pixel and its 8 neighbours contain every pair only if the pixel is
        # much larger than the search radius. Order 9 pixels are ~6.9 arcmin.
        pixel_scale_arcsec = 58.6323 * 3600.0 / self.healpix_nside
        if pixel_scale_arcsec < 10.0 * self.radius_arcsec:
            raise ValueError(
                f'healpix_order {self.healpix_order} gives ~{pixel_scale_arcsec:.2f}" '
                f"pixels, which is not comfortably larger than the "
                f'{self.radius_arcsec}" search radius. The 8-neighbour join would '
                f"no longer be guaranteed to contain every true pair. Use order 9 "
                f"(nside 512, ~6.9')."
            )
        return self


class PittGoogleRouteConfig(_Base):
    """How the Pitt-Google route asks BigQuery. All strategies give the same Set B."""

    #: "pairs"  both tests inside BigQuery, only pairs returned (default, fastest).
    #: "cone"   cone search inside BigQuery, nearby detections returned, tests here.
    #: "pixels" everything in Set A's sky pixels returned, tests here.
    strategy: str = "pairs"

    @field_validator("strategy")
    @classmethod
    def _known_strategy(cls, value: str) -> str:
        allowed = {"pairs", "cone", "pixels"}
        if value not in allowed:
            raise ValueError(f"partb.pittgoogle.strategy {value!r} not one of {sorted(allowed)}")
        return value


class PartBConfig(_Base):
    """Which Part B implementation runs. See :mod:`lenssn.partb`."""

    #: For example "fink" (one cone search per Set A object, free) or
    #: "pittgoogle" (one bulk SQL query, metered). All return the same columns.
    backend: str
    pittgoogle: PittGoogleRouteConfig = Field(default_factory=PittGoogleRouteConfig)

    @field_validator("backend")
    @classmethod
    def _known_backend(cls, value: str) -> str:
        allowed = {"fink", "fink_xmatch", "pittgoogle", "alerce", "babamul"}
        if value not in allowed:
            raise ValueError(f"partb.backend {value!r} not one of {sorted(allowed)}")
        return value


class AssociateConfig(_Base):
    """Part B: how the association is carried out.

    The criteria themselves (radius, time gap) are in ``pair_search``.
    """

    #: "object" = Method 1, compare representative positions.
    #: "alert"  = Method 2, compare individual alert positions.
    spatial_method: str
    #: Method 2 only: added to the cone radius. The cone compares the two
    #: objects' representative positions while the criterion applies to
    #: individual alerts, so the radius must grow by the largest offset of an
    #: alert from its object's position, once for each member of a pair.
    #: That offset is up to ~0.9 arcsec, hence 2.0 arcsec. Method 1 needs no
    #: buffer.
    alert_buffer_arcsec: float = Field(ge=0)
    #: Concurrent cone requests.
    max_workers: int = Field(ge=1, le=64)
    #: Objects per /api/v1/sources call when fetching detection histories.
    history_chunk_size: int = Field(gt=0)

    @field_validator("spatial_method")
    @classmethod
    def _known_method(cls, value: str) -> str:
        allowed = {"object", "alert"}
        if value not in allowed:
            raise ValueError(f"associate.spatial_method {value!r} not one of {sorted(allowed)}")
        return value


class LightcurveConfig(_Base):
    id_batch_size: int = Field(gt=0)
    include_forced_photometry: bool
    include_non_detections: bool
    bands: list[str]
    max_epochs: int = Field(gt=0)


class AntaresConfig(_Base):
    """ANTARES: used to annotate Set B (catalogue matches, tags, grouping)."""

    base_url: str = "https://api.antares.noirlab.edu/v2"
    user_agent: str = "lenssn"
    timeout_s: float = Field(default=120.0, gt=0)
    #: Rubin object ids per search.
    ids_per_search: int = Field(default=500, gt=0, le=1000)
    #: Shortest time between two requests. ANTARES states no limit.
    min_interval_s: float = Field(default=0.5, ge=0)
    retries: int = Field(default=3, ge=0)
    retry_pause_s: float = Field(default=2.0, ge=0)


class AlertCountsConfig(_Base):
    """``lenssn count-alerts``: how many alerts LSST sent between two times."""

    #: Pitt-Google stores alerts by the date they were published, which can be
    #: later than the night they were observed. The query reads publish dates
    #: up to this many days after the end of the window, so late alerts are
    #: still counted.
    pittgoogle_publish_lag_days: float = Field(default=7.0, ge=0)
    #: Attempts per night at Fink's statistics service before reporting that
    #: night as unavailable.
    fink_attempts: int = Field(default=2, ge=1)
    #: Seconds to wait between those attempts.
    fink_retry_pause_s: float = Field(default=10.0, ge=0)
    #: Longest window accepted, in days. Lasair returns one row per day and
    #: class, and Fink is asked once per day; this keeps both bounded.
    max_window_days: float = Field(default=400.0, gt=0)


class PartCConfig(_Base):
    """Part C: which broker serves each product, and how the stamp series is fetched."""

    #: Broker for the light curves: "pittgoogle" (one metered query), "fink",
    #: "alerce" or "babamul".
    lightcurve_route: str = "pittgoogle"
    #: Broker for the stamps: "lasair" (three image links per alert, no
    #: token), "ampel" (one request per alert, no token), "fink" (one call per
    #: alert), "pittgoogle" (one alert file per alert from a requester-pays
    #: bucket), "alerce" or "babamul".
    full_route: str = "lasair"
    #: "all" for the whole stamp series, or an integer for the first N detections.
    epochs_per_object: int | str = "all"
    #: Ask the broker for every date it holds, rather than only Set B's
    #: recorded span. An object's recorded span comes from Part B's search
    #: window, so narrowing to it would truncate the light curve.
    full_history: bool = True
    #: Concurrent stamp requests / file downloads.
    max_workers: int = Field(default=8, ge=1, le=64)
    #: Retries per stamp request before it is counted as failed.
    retries: int = Field(default=3, ge=1)
    #: Objects per Fink per-detection call.
    fink_chunk_size: int = Field(default=1000, gt=0)
    #: Lasair stamp route: where the image links start.
    lasair_stamp_url: str = "https://lasair.lsst.ac.uk/fits"
    #: Lasair stamp route: connections held open at once.
    lasair_max_workers: int = Field(default=16, ge=1, le=64)
    #: Lasair stamp route: seconds to wait for one image.
    lasair_timeout_s: float = Field(default=60.0, gt=0)
    #: Lasair stamp route: first pause before a retry; each later one is 3x longer.
    lasair_retry_pause_s: float = Field(default=2.0, ge=0)
    #: Stop asking Lasair after this many alerts in a row without an answer (0: never).
    lasair_give_up_after: int = Field(default=50, ge=0)
    #: AMPEL stamp route: the archive's address.
    ampel_stamp_url: str = "https://lsst-archive.ampel.zeuthen.desy.de/api/lsst/archive/v1"
    #: AMPEL stamp route: requests at once.
    ampel_max_workers: int = Field(default=4, ge=1, le=64)
    #: AMPEL stamp route: seconds to wait for one alert's images.
    ampel_timeout_s: float = Field(default=120.0, gt=0)
    #: AMPEL stamp route: first pause before a retry; each later one is 3x longer.
    ampel_retry_pause_s: float = Field(default=2.0, ge=0)

    #: Lasair stamp route: where to ask for the alerts Lasair has no image
    #: for. "alerce" or "none".
    lasair_fallback: str = "alerce"
    #: ALeRCE and Babamul stamp routes: also keep the uncertainty image, the
    #: mask and the PSF image that their files carry.
    alerce_extra_layers: bool = True
    #: ALeRCE stamp route: refuse a run of more alerts than this. Each alert
    #: is three requests and ALeRCE limits requests; at the configured pace
    #: 2,000 alerts take about 50 minutes. 0 disables the guard.
    alerce_max_alerts_per_run: int = Field(default=2000, ge=0)

    @field_validator("lightcurve_route")
    @classmethod
    def _known_route(cls, value: str) -> str:
        if value not in {"pittgoogle", "fink", "alerce", "babamul"}:
            raise ValueError(
                f"partc route {value!r} not one of ['alerce', 'babamul', 'fink', 'pittgoogle']"
            )
        return value

    @field_validator("full_route")
    @classmethod
    def _known_stamp_route(cls, value: str) -> str:
        if value not in {"pittgoogle", "fink", "lasair", "ampel", "alerce", "babamul"}:
            raise ValueError(
                f"partc.full_route {value!r} not one of "
                f"['alerce', 'ampel', 'babamul', 'fink', 'lasair', 'pittgoogle']"
            )
        return value

    @field_validator("lasair_fallback")
    @classmethod
    def _known_fallback(cls, value: str) -> str:
        if value not in {"alerce", "none"}:
            raise ValueError(f"partc.lasair_fallback {value!r} not one of ['alerce', 'none']")
        return value

    @field_validator("epochs_per_object")
    @classmethod
    def _epochs(cls, value: int | str) -> int | str:
        if value == "all":
            return value
        if isinstance(value, int) and value > 0:
            return value
        raise ValueError("partc.epochs_per_object must be 'all' or a positive integer")


class CutoutConfig(_Base):
    #: Pitt-Google's LSST alert-file bucket (requester pays).
    bucket: str | None = None
    max_workers: int = Field(gt=0)
    skip_existing: bool
    n_pairs_in_notebook: int = Field(gt=0)
    planes: list[str]

    def require_bucket(self) -> str:
        if not self.bucket:
            raise MissingDiscoveryError(
                "cutouts.bucket is not set in config/pipeline.yaml.\nRun:  lenssn discover-schema"
            )
        return self.bucket


class ColourConsistencyConfig(_Base):
    max_phase_offset_days: float = Field(gt=0)


class ShapeSimilarityConfig(_Base):
    delay_grid_min_days: float
    delay_grid_max_days: float
    delay_grid_step_days: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> ShapeSimilarityConfig:
        if self.delay_grid_min_days >= self.delay_grid_max_days:
            raise ValueError("delay_grid_min_days must be below delay_grid_max_days.")
        return self


class FluxRatioConfig(_Base):
    min: float = Field(gt=0)
    max: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> FluxRatioConfig:
        if self.min >= self.max:
            raise ValueError("physics.flux_ratio.min must be below max.")
        return self


class PhysicsConfig(_Base):
    colour_consistency: ColourConsistencyConfig
    shape_similarity: ShapeSimilarityConfig
    flux_ratio: FluxRatioConfig


class LoggingConfig(_Base):
    level: str
    run_log: Path

    @field_validator("level")
    @classmethod
    def _valid_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = value.strip().upper()
        if upper not in allowed:
            raise ValueError(f"logging.level {value!r} not one of {sorted(allowed)}")
        return upper


# Root


class PipelineConfig(_Base):
    paths: PathsConfig
    alerts: AlertsConfig
    pool: PoolConfig
    bigquery: BigQueryConfig
    lasair: LasairConfig
    census: CensusConfig
    sherlock_filter: SherlockFilterConfig
    pair_search: PairSearchConfig
    partb: PartBConfig
    associate: AssociateConfig
    lightcurves: LightcurveConfig
    cutouts: CutoutConfig
    partc: PartCConfig = Field(default_factory=PartCConfig)
    alert_counts: AlertCountsConfig = Field(default_factory=AlertCountsConfig)
    antares: AntaresConfig = Field(default_factory=AntaresConfig)
    physics: PhysicsConfig
    logging: LoggingConfig

    # Not from the YAML: set at load, for resolving relative paths.
    repo_root: Path = Field(default=REPO_ROOT, exclude=True)

    @model_validator(mode="after")
    def _cross_stage_coherence(self) -> PipelineConfig:
        """Checks that span more than one section."""
        # The Set A window on first detection must be at least as long as the
        # time gap, or objects that could still gain a companion are cut.
        if self.sherlock_filter.first_detection_within_days < self.pair_search.time_gap_days_max:
            raise ValueError(
                f"sherlock_filter.first_detection_within_days "
                f"({self.sherlock_filter.first_detection_within_days}) is shorter "
                f"than pair_search.time_gap_days_max "
                f"({self.pair_search.time_gap_days_max}).\n"
                "A second lensed image arriving near the end of the companion "
                "window would then be cut before the pair search ever sees it -- "
                "which removes the systems the search is for."
            )
        return self


# Secrets


#: Default location for a Lasair token file, checked when LASAIR_TOKEN is unset.
DEFAULT_LASAIR_TOKEN_FILE: Final[Path] = REPO_ROOT / ".secrets" / "lasair_api.txt"

#: A Lasair API token: 40 hex characters.
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\b([0-9a-fA-F]{40})\b")


def read_token_file(path: Path) -> str:
    """Extract a Lasair token from a file, without logging its value.

    Accepts a bare token on its own line, ``LASAIR_TOKEN=<token>`` or
    ``token: <token>``, or the profile block shown by the Lasair web site.
    The error raised for an unreadable file describes it without quoting it.
    """
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"Lasair token file not found: {path}")

    mode = path.stat().st_mode & 0o777
    if mode & 0o077:
        # Readable by others: warned about, not fatal.
        from lenssn.logging_utils import get_logger

        get_logger("config").warning(
            "%s is mode %o; a credential should be 0600. Fix with: chmod 600 %s",
            path,
            mode,
            path,
        )

    text = path.read_text(encoding="utf-8")

    # 1. An explicit key=value or key: value assignment takes precedence.
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for separator in ("=", ":"):
            if separator in stripped:
                key, _, value = stripped.partition(separator)
                if "token" in key.strip().lower():
                    candidate = value.strip().strip("\"'")
                    if candidate:
                        return candidate

    # 2. Otherwise the first thing shaped like a token.
    match = _TOKEN_RE.search(text)
    if match:
        return match.group(1)

    # 3. A single non-comment line is assumed to be the token.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) == 1:
        return lines[0]

    raise RuntimeError(
        f"could not find a Lasair token in {path}: {len(lines)} non-empty line(s), "
        f"none matching a 40-hex token or a 'token=' assignment. Put the bare "
        f"token on its own line, or write LASAIR_TOKEN=<token>."
    )


class Secrets(BaseSettings):
    """Secrets from ``.env`` or the process environment.

    Every field is optional, so work that needs no credentials runs without
    them. The ``require_*`` methods raise when a needed secret is missing.
    """

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    lasair_token: SecretStr | None = None
    #: Babamul's personal token (starts ``bbml_``), from the website profile page.
    babamul_api_token: SecretStr | None = None
    #: Path to a file holding the Lasair token; used only when LASAIR_TOKEN
    #: is unset.
    lasair_token_file: Path | None = None
    google_application_credentials: Path | None = None
    gcp_project_id: str | None = None
    google_cloud_project: str | None = None

    @field_validator("*", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: Any) -> Any:
        """Treat a blank ``KEY=`` line in ``.env`` as unset."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def _token_file(self) -> Path | None:
        """The token file to read, if one exists: the configured one, else the default."""
        if self.lasair_token_file is not None:
            explicit = Path(self.lasair_token_file)
            return explicit if explicit.is_file() else None
        if DEFAULT_LASAIR_TOKEN_FILE.is_file():
            return DEFAULT_LASAIR_TOKEN_FILE
        return None

    @property
    def has_lasair_token(self) -> bool:
        """True if a token is set or a token file exists; the file is not read."""
        return self.lasair_token is not None or self._token_file() is not None

    @property
    def lasair_token_origin(self) -> str:
        """Where the token would come from: a description or a path, not the value."""
        if self.lasair_token is not None:
            return "LASAIR_TOKEN environment/.env"
        token_file = self._token_file()
        return str(token_file) if token_file else "(none)"

    @property
    def has_gcp(self) -> bool:
        return bool(self.gcp_project_id) and self.google_application_credentials is not None

    def require_lasair_token(self) -> str:
        """The token, from the environment or a token file; not kept on the instance."""
        if self.lasair_token is not None:
            return self.lasair_token.get_secret_value()

        token_file = self._token_file()
        if token_file is not None:
            return read_token_file(token_file)

        raise RuntimeError(
            "No Lasair token. Either set LASAIR_TOKEN in .env, or save the token "
            f"to {DEFAULT_LASAIR_TOKEN_FILE} (the file may be the profile block "
            "the Lasair web UI shows; the token is picked out of it). Do not put "
            "it in code or committed config."
        )

    def require_gcp_project(self) -> str:
        if not self.gcp_project_id:
            raise RuntimeError(
                "GCP_PROJECT_ID is not set. This is YOUR billing project -- alert "
                "data lives in Pitt-Google's public project, but the bytes are "
                "billed to yours."
            )
        return self.gcp_project_id

    def require_credentials(self) -> Path:
        if self.google_application_credentials is None:
            raise RuntimeError(
                "GOOGLE_APPLICATION_CREDENTIALS is not set. Point it at a service "
                "account JSON key with BigQuery Job User + Storage Object Viewer."
            )
        path = Path(self.google_application_credentials)
        if not path.is_file():
            raise RuntimeError(
                f"GOOGLE_APPLICATION_CREDENTIALS points at {path}, which does not exist."
            )
        return path


# Loading


def load_config(
    path: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> PipelineConfig:
    """Load and validate ``config/pipeline.yaml``.

    Paths in the YAML are relative to the repository root and are returned
    absolute.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    yaml_path = Path(path) if path is not None else root / "config" / "pipeline.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"pipeline config not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    cfg = PipelineConfig.model_validate({**raw, "repo_root": root})
    cfg.paths = cfg.paths.resolved(root)
    cfg.bigquery.cost_guard.ledger_path = root / cfg.bigquery.cost_guard.ledger_path
    cfg.logging.run_log = root / cfg.logging.run_log
    return cfg


@lru_cache(maxsize=1)
def get_config() -> PipelineConfig:
    """The configuration, loaded once per process."""
    return load_config()


@lru_cache(maxsize=1)
def get_secrets() -> Secrets:
    return Secrets()
