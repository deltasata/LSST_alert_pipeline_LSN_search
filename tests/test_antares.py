"""ANTARES annotation of Set B. ANTARES is not contacted here."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from lenssn.antares import ANNOTATION_COLUMNS, AntaresClient, AntaresError, pairs_sharing_a_locus
from lenssn.config import PipelineConfig, load_config


@pytest.fixture
def cfg() -> PipelineConfig:
    config = load_config()
    config.antares.min_interval_s = 0.0
    config.antares.retry_pause_s = 0.0
    return config


def locus(locus_id: str, dia: list[int], catalogs: list[str] | None = None) -> dict[str, Any]:
    return {
        "locus": {
            "locus_id": locus_id,
            "ra": 10.0,
            "dec": -5.0,
            "tags": ["young_rubin_transients", "extragalactic"],
            "catalogs": catalogs or [],
            "properties": {
                "num_alerts": 7,
                "oldest_alert_observation_time": 61350.0,
                "newest_alert_observation_time": 61357.0,
                "survey": {
                    "lsst": {"dia_object_id": [str(i) for i in dia]},
                    "ztf": {"id": []},
                },
            },
        }
    }


class Reply:
    def __init__(self, status: int, body: Any) -> None:
        self.status_code, self._body = status, body
        self.text = json.dumps(body)

    def json(self) -> Any:
        return self._body


class FakeHttp:
    def __init__(self, loci: list[dict[str, Any]], script: list[Reply] | None = None) -> None:
        self.headers: dict[str, str] = {}
        self.loci, self.script = loci, script or []
        self.asked: list[list[str]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> Reply:
        if self.script:
            return self.script.pop(0)
        query = json.loads(kwargs["params"]["elasticsearch_query"])
        ids = query["query"]["bool"]["filter"]["terms"]["properties.survey.lsst.dia_object_id"]
        self.asked.append(ids)
        hits = [
            item
            for item in self.loci
            if set(item["locus"]["properties"]["survey"]["lsst"]["dia_object_id"]) & set(ids)
        ]
        return Reply(200, {"data": hits, "links": {"next": None}})


def test_one_row_per_object_and_objects_sharing_a_locus_name_each_other(
    cfg: PipelineConfig,
) -> None:
    cfg.antares.ids_per_search = 2
    http = FakeHttp([locus("ANT1", [1, 2], ["gaia_dr3_variability"]), locus("ANT3", [3])])
    client = AntaresClient(cfg, http=http)
    frame = client.annotate([1, 2, 3, 4])

    assert list(frame.columns) == ANNOTATION_COLUMNS
    assert frame["diaObjectId"].tolist() == [1, 2, 3], "4 is not held by ANTARES: absent"
    assert http.asked == [["1", "2"], ["3", "4"]] and client.requests_sent == 2
    by_id = frame.set_index("diaObjectId")
    assert by_id.loc[1, "antares_same_locus_ids"] == "2"
    assert by_id.loc[3, "antares_same_locus_ids"] == ""
    assert by_id.loc[1, "antares_catalogs"] == "gaia_dr3_variability"
    assert by_id.loc[1, "antares_tags"] == "extragalactic,young_rubin_transients"

    pairs = pd.DataFrame({"object_id_1": [1, 1, 3], "object_id_2": [2, 3, 4]})
    assert pairs_sharing_a_locus(pairs, frame).tolist() == [True, False, False]


def test_a_fault_is_retried_and_a_partial_answer_is_refused(cfg: PipelineConfig) -> None:
    http = FakeHttp([locus("ANT1", [1])], script=[Reply(502, {}), Reply(429, {})])
    assert len(AntaresClient(cfg, http=http).annotate([1])) == 1

    partial = Reply(200, {"data": [], "links": {"next": "http://more"}})
    with pytest.raises(AntaresError, match="partial"):
        AntaresClient(cfg, http=FakeHttp([], script=[partial])).annotate([1])

    with pytest.raises(AntaresError, match="HTTP 422"):
        AntaresClient(cfg, http=FakeHttp([], script=[Reply(422, {"detail": "bad"})])).annotate([1])
