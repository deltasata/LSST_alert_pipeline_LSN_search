"""ANTARES annotations for the objects of Set B.

ANTARES (NOIRLab) answers without an account at ``https://api.antares.noirlab.edu/v2``.
For each Rubin object it supplies its own catalogue matches, its tags, and its
"locus": ANTARES groups alerts by position, independently of Rubin's object ids,
so two nearby Rubin objects (closer than ~2.6 arcsec) can share one locus.

ANTARES only annotates Set B: its images are PNG, not FITS, and a search returns
at most 10,000 results. One search takes up to ``ids_per_search`` object ids.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

from lenssn.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import AntaresConfig, PipelineConfig

logger = get_logger("antares")

#: One row per Rubin object. Lists are stored as comma-separated text.
ANNOTATION_COLUMNS = [
    "diaObjectId",
    "antares_locus_id",
    "antares_ra",
    "antares_dec",
    "antares_num_alerts",
    "antares_oldest_mjd",
    "antares_newest_mjd",
    "antares_tags",
    "antares_catalogs",
    "antares_same_locus_ids",
    "antares_ztf_ids",
]


class AntaresError(RuntimeError):
    """ANTARES could not answer."""


class AntaresClient:
    """Looks Rubin objects up at ANTARES by their ``diaObjectId``."""

    def __init__(self, config: PipelineConfig, *, http: Any = None) -> None:
        self.settings: AntaresConfig = config.antares
        self._http = http
        self._last_request = 0.0
        self.requests_sent = 0

    def _session(self) -> Any:
        if self._http is None:
            import requests

            self._http = requests.Session()
            self._http.headers["User-Agent"] = self.settings.user_agent
        return self._http

    def _search(self, ids: Sequence[int]) -> list[dict[str, Any]]:
        """One search for up to ``ids_per_search`` objects; retried on a fault."""
        settings = self.settings
        query = {
            "query": {
                "bool": {
                    "filter": {
                        "terms": {
                            "properties.survey.lsst.dia_object_id": [str(int(i)) for i in ids]
                        }
                    }
                }
            }
        }
        params = {
            # A locus can hold several of the ids asked for, never more loci
            # than ids, so this limit cannot cut the answer short.
            "limit": len(ids),
            "sort": "-properties.newest_alert_observation_time",
            "elasticsearch_query": json.dumps(query),
        }
        last = "no attempt made"
        for attempt in range(settings.retries + 1):
            if attempt:
                time.sleep(settings.retry_pause_s * 3 ** (attempt - 1))
            wait = self._last_request + settings.min_interval_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            self.requests_sent += 1
            try:
                response = self._session().request(
                    "GET",
                    settings.base_url.rstrip("/") + "/loci",
                    params=params,
                    timeout=settings.timeout_s,
                )
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last = f"HTTP {response.status_code}"
                continue
            if response.status_code != 200:
                raise AntaresError(
                    f"ANTARES refused the search (HTTP {response.status_code}): "
                    f"{response.text[:200]}"
                )
            body = response.json()
            if (body.get("links") or {}).get("next"):
                raise AntaresError("ANTARES returned a partial answer; lower ids_per_search")
            return list(body.get("data", []))
        raise AntaresError(f"ANTARES: {last}, after {settings.retries} retries")

    def annotate(self, dia_object_ids: Sequence[int], *, progress: bool = False) -> pd.DataFrame:
        """What ANTARES holds for each object, one row per object found.

        An object ANTARES does not hold is simply absent from the answer.
        """
        wanted = list(dict.fromkeys(int(i) for i in dia_object_ids))
        step = self.settings.ids_per_search
        batches = [wanted[i : i + step] for i in range(0, len(wanted), step)]
        iterator: Any = batches
        if progress:
            from tqdm import tqdm

            iterator = tqdm(batches, desc="ANTARES", unit="search")
        rows: dict[int, dict[str, Any]] = {}
        asked = set(wanted)
        for batch in iterator:
            for item in self._search(batch):
                locus = item["locus"]
                properties = locus.get("properties", {})
                survey = properties.get("survey", {})
                members = [int(i) for i in survey.get("lsst", {}).get("dia_object_id", [])]
                for member in members:
                    if member not in asked:
                        continue
                    rows[member] = {
                        "diaObjectId": member,
                        "antares_locus_id": str(locus["locus_id"]),
                        "antares_ra": float(locus["ra"]),
                        "antares_dec": float(locus["dec"]),
                        "antares_num_alerts": properties.get("num_alerts"),
                        "antares_oldest_mjd": properties.get("oldest_alert_observation_time"),
                        "antares_newest_mjd": properties.get("newest_alert_observation_time"),
                        "antares_tags": ",".join(sorted(locus.get("tags", []))),
                        "antares_catalogs": ",".join(sorted(locus.get("catalogs", []))),
                        "antares_same_locus_ids": ",".join(
                            str(m) for m in sorted(members) if m != member
                        ),
                        "antares_ztf_ids": ",".join(survey.get("ztf", {}).get("id", [])),
                    }
        if not rows:
            return pd.DataFrame(columns=ANNOTATION_COLUMNS)
        frame = pd.DataFrame([rows[i] for i in wanted if i in rows])[ANNOTATION_COLUMNS]
        frame["antares_num_alerts"] = frame["antares_num_alerts"].astype("Int64")
        logger.info(
            "ANTARES: %d of %d objects found in %d request(s)",
            len(frame),
            len(wanted),
            self.requests_sent,
        )
        return frame


def pairs_sharing_a_locus(pairs: pd.DataFrame, annotation: pd.DataFrame) -> pd.Series:
    """For each pair, whether ANTARES holds both objects in one locus."""
    locus = annotation.set_index("diaObjectId")["antares_locus_id"]
    first = pairs["object_id_1"].map(locus)
    second = pairs["object_id_2"].map(locus)
    return (first.notna() & (first == second)).rename("antares_same_locus")


__all__ = ["ANNOTATION_COLUMNS", "AntaresClient", "AntaresError", "pairs_sharing_a_locus"]
