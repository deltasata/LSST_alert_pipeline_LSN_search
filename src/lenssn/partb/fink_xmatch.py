"""Part B via Fink's crossmatch service: one job for the whole of Set A.

Fink matches an uploaded catalogue of positions (up to 100,000 rows) against
individual detection positions and delivers the alerts near them. A job is
submitted through a web form; there is no API for it. The route has three steps:

1. :func:`write_catalogue` writes Set A's positions and the settings to enter.
2. The job is submitted by hand at :data:`SUBMIT_URL` and fetched with
   ``finkctl transfer -survey lsst -topic <topic> -outdir <dir>``.
3. :func:`read_delivery` and :meth:`FinkXmatchPartB.run` apply the criteria of
   :mod:`lenssn.associate` to the delivered Parquet.

Fink filters must be left unselected, since the companion side is unfiltered.

Caveat: a delivery may hold only the detections inside the radius rather than
an object's whole history, so observing spans derived from it are lower bounds.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from lenssn import associate
from lenssn.logging_utils import get_logger
from lenssn.partb.base import PartBError, PartBResult, PartBUnavailableError, check_set_a

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("partb.fink_xmatch")

#: Row limit of an uploaded catalogue; a larger Set A is split across jobs.
MAX_CATALOGUE_ROWS = 100_000

#: Web form where a job is submitted.
SUBMIT_URL = "https://lsst.fink-portal.org/download"

#: Columns of the written catalogue. The form asks which column is which, so
#: the names are free.
CATALOGUE_COLUMNS = ["objectId", "ra", "dec"]

#: Formats the form accepts; the catalogue is written as CSV.
ACCEPTED_UPLOAD_FORMATS = ("csv", "fits", "parquet", "votable")

#: Units the form expects.
RADIUS_UNITS = "arcsec"
POSITION_UNITS = "degrees (J2000)"

#: Detection columns Part B needs out of a delivery.
DELIVERY_COLUMNS = ["diaObjectId", "diaSourceId", "ra", "dec", "midpointMjdTai"]


def write_catalogue(
    set_a: pd.DataFrame,
    destination: Path | str,
    *,
    config: PipelineConfig,
) -> dict[str, Any]:
    """Write Set A's positions as the catalogue to upload.

    Returns the settings for the manual step. The radius is the search radius
    plus ``associate.alert_buffer_arcsec``: the crossmatch is centred on object
    positions, while Method 2 compares detections of two objects.
    """
    check_set_a(set_a)
    if len(set_a) > MAX_CATALOGUE_ROWS:
        raise PartBError(
            f"Set A has {len(set_a):,} rows; Fink's crossmatch accepts at most "
            f"{MAX_CATALOGUE_ROWS:,}. Split it and submit "
            f"one job per part."
        )
    frame = pd.DataFrame(
        {
            "objectId": set_a["diaObjectId"].astype("int64"),
            "ra": set_a["ra"].astype(float),
            "dec": set_a["dec"].astype(float),
        }
    )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)

    pair = config.pair_search
    radius = pair.radius_arcsec + config.associate.alert_buffer_arcsec
    _, t2 = associate.set_a_window(set_a)
    plan = {
        "catalogue": str(destination),
        "rows": len(frame),
        "submit_at": SUBMIT_URL,
        "radius_arcsec": radius,
        "mjd_range_to_request": [
            None,
            None if t2 >= associate.OPEN_END_MJD else round(t2, 3),
        ],
        "upload_formats_accepted": list(ACCEPTED_UPLOAD_FORMATS),
        "column_mapping": (
            "the form asks which column is RA, which is Dec (both J2000 degrees) "
            "and which is the identifier -- so these names need not match anything"
        ),
        "fields_to_select": [
            "diaSource (positions, epochs, fluxes)",
            "diaObject -- REQUIRED for Method 1, which compares object positions; "
            "a diaSource-only delivery can only answer Method 2",
        ],
        "filters_to_select": (
            "NONE. The companion side must be unfiltered -- a companion that failed "
            "a filter is exactly what the search exists to find."
        ),
        "then": "finkctl transfer -survey lsst -topic <topic> -outdir <dir>",
        "note": ("Submission is a web form by design; Fink exposes no API for it "),
    }
    logger.info("catalogue written: %d rows -> %s", len(frame), destination)
    return plan


def read_delivery(directory: Path | str) -> pd.DataFrame:
    """Flatten a Fink data-transfer delivery into one row per detection.

    The delivery is Parquet with a nested ``diaSource`` column and, if selected
    in the job, a ``diaObject`` column, whose fields get the prefix ``object_``.
    """
    directory = Path(directory)
    files = sorted(directory.glob("**/*.parquet"))
    if not files:
        raise PartBUnavailableError(
            f"no Parquet files under {directory}. Poll the topic first: "
            f"finkctl transfer -survey lsst -topic <topic> -outdir {directory}"
        )
    frames = []
    for path in files:
        frame = pd.read_parquet(path)
        flat = pd.json_normalize(frame["diaSource"]) if "diaSource" in frame.columns else frame
        if "diaObject" in frame.columns:
            objects = pd.json_normalize(frame["diaObject"]).add_prefix("object_")
            flat = pd.concat([flat.reset_index(drop=True), objects.reset_index(drop=True)], axis=1)
        frames.append(flat)
    delivery = pd.concat(frames, ignore_index=True)

    missing = [c for c in DELIVERY_COLUMNS if c not in delivery.columns]
    if missing:
        raise PartBError(
            f"the delivery is missing {missing}; select the diaSource fields "
            f"{DELIVERY_COLUMNS} when submitting the job"
        )
    logger.info(
        "delivery: %d detections, %d objects, from %d file(s)",
        len(delivery),
        delivery["diaObjectId"].nunique(),
        len(files),
    )
    return delivery


class FinkXmatchPartB:
    """Part B from a Fink crossmatch delivery."""

    name = "fink_xmatch"

    def describe(self, config: PipelineConfig) -> dict[str, Any]:
        return {
            "backend": self.name,
            "broker": "Fink data transfer, crossmatch against an uploaded catalogue",
            "access": "one job for the whole of Set A, up to 100,000 rows",
            "requests_per_run": "1 job (submitted by hand) + one Kafka poll",
            "manual_steps": f"YES -- the job is submitted at {SUBMIT_URL}; Fink exposes no API",
            "coverage": "2025-10-25 onward",
            "intervals": "from the delivered detections themselves",
            "matches_on": "DIASource positions, radius configurable ",
            "metered": False,
            "why": "the cone route needs one request per Set A object, which Fink "
            "considers acceptable only rarely and at most ~10,000",
        }

    def run(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        progress: bool = False,
        delivery: Path | str | pd.DataFrame | None = None,
    ) -> PartBResult:
        """Build Set B from Set A and a delivery.

        ``delivery`` is the directory written by ``finkctl transfer``, or an
        already-loaded detection table.
        """
        check_set_a(set_a)
        if delivery is None:
            raise PartBError(
                "this route needs a delivery. Write the catalogue with "
                "write_catalogue, submit the job at "
                f"{SUBMIT_URL}, poll it with finkctl, then pass delivery=<dir>."
            )
        detections = delivery if isinstance(delivery, pd.DataFrame) else read_delivery(delivery)
        method = cast("associate.SpatialMethod", config.associate.spatial_method)
        pair = config.pair_search
        anchors = {int(i) for i in set_a["diaObjectId"]}

        detections = detections.drop_duplicates(subset=["diaObjectId", "diaSourceId"])
        try:
            _, t2 = associate.set_a_window(set_a)
            window = associate.window_stats(set_a)
        except ValueError as exc:
            raise PartBError(str(exc)) from exc
        delivered = len(detections)
        detections = associate.alerts_up_to(detections, t2)
        objects, photometry = _objects_from_delivery(detections, set_a, method=method)

        links = associate.spatial_links(
            objects,
            photometry,
            method=method,
            radius_arcsec=pair.radius_arcsec,
            radius_arcsec_min=pair.radius_arcsec_min,
            anchors=anchors,
        )
        links = associate.apply_temporal(
            links, objects, time_window_days=pair.time_gap_days_max, anchors=anchors
        )
        groups = associate._build_groups(objects, links, method=method, anchors=anchors)
        set_b = associate.assemble_setb(set_a, objects, links, method=method)

        stats: dict[str, Any] = {
            "backend": self.name,
            "method": method,
            "candidates": len(set_a),
            "detections_delivered": delivered,
            "detections_up_to_t2": len(detections),
            "objects_retrieved": int(objects["diaObjectId"].nunique()),
            "companions_beyond_set_a": int((~objects["diaObjectId"].isin(anchors)).sum()),
            "pairs": len(links),
            "requests_to_fink": 0,
            **window,
        }
        stats.update(associate.setb_summary(set_b))
        return PartBResult(setb=set_b, pairs=links, groups=groups, stats=stats)


def _objects_from_delivery(
    detections: pd.DataFrame, set_a: pd.DataFrame, *, method: str
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Return the object table and, for Method 2, the detection table.

    Set A keeps its own positions; every span, Set A's included, comes from
    the delivered detections. A companion's object position comes from the
    delivery's ``diaObject`` fields; Method 1 requires them, because the mean
    of the detections is a different quantity.
    """
    keep = ["diaObjectId", "ra", "dec", "firstDiaSourceMjdTai", "lastDiaSourceMjdTai"]
    a_rows = associate.spans_from_alerts(set_a.drop_duplicates(subset="diaObjectId"), detections)
    a_rows = a_rows[[*keep, "nDiaSources"]]

    ordered = detections.sort_values("midpointMjdTai")
    if method == "object":
        if "object_ra" not in ordered.columns:
            raise PartBError(
                "Method 1 compares object positions and this delivery carries only "
                "detections. Re-submit the job with the diaObject fields selected, "
                "or run Method 2 (--spatial-method alert), which the crossmatch "
                "matches on natively."
            )
        companions = ordered.groupby("diaObjectId", as_index=False).agg(
            ra=("object_ra", "last"),
            dec=("object_dec", "last"),
            firstDiaSourceMjdTai=("midpointMjdTai", "min"),
            lastDiaSourceMjdTai=("midpointMjdTai", "max"),
            nDiaSources=("diaSourceId", "size"),
        )
    else:
        companions = ordered.groupby("diaObjectId", as_index=False).agg(
            ra=("ra", "last"),
            dec=("dec", "last"),
            firstDiaSourceMjdTai=("midpointMjdTai", "min"),
            lastDiaSourceMjdTai=("midpointMjdTai", "max"),
            nDiaSources=("diaSourceId", "size"),
        )
    companions = companions[~companions["diaObjectId"].isin(a_rows["diaObjectId"])]
    objects = pd.concat([a_rows, companions[[*keep, "nDiaSources"]]], ignore_index=True)
    objects["diaObjectId"] = objects["diaObjectId"].astype("int64")

    photometry = (
        detections[["diaObjectId", "diaSourceId", "ra", "dec", "midpointMjdTai"]]
        if method == "alert"
        else None
    )
    return objects, photometry


def build(**_: Any) -> FinkXmatchPartB:
    return FinkXmatchPartB()


__all__ = [
    "CATALOGUE_COLUMNS",
    "MAX_CATALOGUE_ROWS",
    "SUBMIT_URL",
    "FinkXmatchPartB",
    "build",
    "np",
    "read_delivery",
    "write_catalogue",
]
