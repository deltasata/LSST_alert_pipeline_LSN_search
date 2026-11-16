"""Discovery logic that needs no network: table choice, schema flattening,
and telling the LSST Kafka broker from the ZTF one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from lenssn import discovery

# --------------------------------------------------------------------------
# version parsing and table choice
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("table_id", "expected"),
    [
        ("alerts_v10_0", (10, 0)),
        ("alerts_v7_4", (7, 4)),
        ("alerts_v7", (7, 0)),
        ("alerts_v11_2", (11, 2)),
        ("alerts", None),
        ("SuperNNova", None),
    ],
)
def test_parse_version(table_id: str, expected: tuple[int, int] | None) -> None:
    assert discovery.parse_version(table_id) == expected


def test_version_ordering_is_numeric_not_lexicographic() -> None:
    """'v10_0' sorts before 'v9_0' as a string; versions are compared as numbers."""
    assert discovery.parse_version("alerts_v10_0") > discovery.parse_version("alerts_v9_0")  # type: ignore[operator]
    assert "alerts_v10_0" < "alerts_v9_0"  # the string order is the wrong one


def _candidate(table_id: str) -> discovery.TableCandidate:
    return discovery.TableCandidate(
        table_id=table_id,
        full_id=f"proj.lsst.{table_id}",
        version=discovery.parse_version(table_id),
    )


def test_chooses_the_newest_alert_table() -> None:
    candidates = [_candidate(t) for t in ("alerts_v9_0", "alerts_v10_0", "alerts_v7_4")]
    chosen = discovery.choose_alert_table(candidates)
    assert chosen is not None
    assert chosen.table_id == "alerts_v10_0"


def test_choice_is_independent_of_listing_order() -> None:
    ids = ("alerts_v7_4", "alerts_v10_0", "alerts_v9_0")
    forward = discovery.choose_alert_table([_candidate(t) for t in ids])
    backward = discovery.choose_alert_table([_candidate(t) for t in reversed(ids)])
    assert forward is not None and backward is not None
    assert forward.table_id == backward.table_id == "alerts_v10_0"


def test_ignores_non_alert_tables() -> None:
    candidates = [_candidate(t) for t in ("SuperNNova", "alerts_v10_0", "classifications")]
    chosen = discovery.choose_alert_table(candidates)
    assert chosen is not None
    assert chosen.table_id == "alerts_v10_0"


def test_returns_none_when_no_alert_table_present() -> None:
    assert discovery.choose_alert_table([_candidate("SuperNNova")]) is None


def test_prefers_a_versioned_table_over_an_unversioned_one() -> None:
    candidates = [_candidate("alerts"), _candidate("alerts_v10_0")]
    chosen = discovery.choose_alert_table(candidates)
    assert chosen is not None
    assert chosen.table_id == "alerts_v10_0"


@pytest.mark.parametrize(
    ("table_id", "expected"),
    [
        ("alerts_v10_0", True),
        ("alerts", True),
        ("alerts_schema", False),
        ("SuperNNova", False),
    ],
)
def test_looks_like_alert_table(table_id: str, expected: bool) -> None:
    assert discovery.looks_like_alert_table(table_id) is expected


# --------------------------------------------------------------------------
# nested schema flattening
# --------------------------------------------------------------------------


@dataclass
class FakeField:
    """Stands in for google.cloud.bigquery.SchemaField."""

    name: str
    field_type: str = "FLOAT"
    mode: str = "NULLABLE"
    fields: list[FakeField] = field(default_factory=list)


def test_flatten_schema_produces_real_dotted_paths() -> None:
    """LSST alert fields are nested records; 'ra' alone does not exist."""
    schema = [
        FakeField("alertId", "INTEGER", "REQUIRED"),
        FakeField(
            "diaSource",
            "RECORD",
            "NULLABLE",
            [FakeField("ra"), FakeField("dec"), FakeField("midpointMjdTai")],
        ),
        FakeField(
            "diaObject",
            "RECORD",
            "NULLABLE",
            [FakeField("nDiaSources", "INTEGER"), FakeField("firstDiaSourceMjdTai")],
        ),
    ]
    paths = [p for p, _, _ in discovery.flatten_schema(schema)]
    assert "diaSource.ra" in paths
    assert "diaObject.nDiaSources" in paths
    assert "ra" not in paths


def test_flatten_schema_recurses_arbitrarily_deep() -> None:
    schema = [
        FakeField(
            "a", "RECORD", "NULLABLE", [FakeField("b", "RECORD", "NULLABLE", [FakeField("c")])]
        )
    ]
    paths = [p for p, _, _ in discovery.flatten_schema(schema)]
    assert "a.b.c" in paths


def test_flatten_schema_keeps_type_and_mode() -> None:
    rows = discovery.flatten_schema([FakeField("alertId", "INTEGER", "REQUIRED")])
    assert rows == [("alertId", "INTEGER", "REQUIRED")]


# --------------------------------------------------------------------------
# Kafka topics
# --------------------------------------------------------------------------


def test_broker_self_identification_is_the_authoritative_check() -> None:
    """The survey is read from the host name the broker advertises.

    The host name dialled does not tell: ``kafka.lsst.ac.uk`` serves ZTF.
    """
    assert discovery.identify_broker_survey(["lasair-lsst-kafka_pub.lsst.ac.uk:9092"]) == "lsst"
    assert discovery.identify_broker_survey(["lasair-ztf-kafka_pub.lsst.ac.uk:9092"]) == "ztf"


def test_unrecognised_broker_is_unknown_not_assumed_good() -> None:
    assert discovery.identify_broker_survey(["kafka.example.org:9092"]) == "unknown"
    assert discovery.identify_broker_survey([]) == "unknown"


def test_a_broker_claiming_both_surveys_is_unknown() -> None:
    """An ambiguous broker is 'unknown', not 'lsst'."""
    both = ["lasair-lsst-kafka_pub.lsst.ac.uk:9092", "lasair-ztf-kafka_pub.lsst.ac.uk:9092"]
    assert discovery.identify_broker_survey(both) == "unknown"


def test_topic_names_carry_no_survey_information() -> None:
    """Lasair topic names do not say which survey they belong to."""
    real_topics = [
        "lasair_127Test_Query_Clusters_nDiaSourcesGEQ2",  # on the LSST broker
        "lasair_1321filter_watchmap_all_SNs",  # on the ZTF broker
        "lasair_2SN-likecandidates",  # on the ZTF broker
    ]
    assert not any("lsst" in t.lower() or "ztf" in t.lower() for t in real_topics)


# --------------------------------------------------------------------------
# message decoding
# --------------------------------------------------------------------------


def test_decode_json_message() -> None:
    payload = json.dumps({"objectId": "abc", "sherlock_classification": "SN"}).encode()
    assert discovery.decode_message(payload)["objectId"] == "abc"


def test_sherlock_fields_are_found_in_a_nested_message() -> None:
    message: dict[str, Any] = {
        "diaObjectId": 123,
        "sherlock_classifications": {
            "classification": "SN",
            "classificationReliability": 1,
        },
        "annotations": [{"separationArcsec": 1.2, "hostName": "NGC 1234"}],
        "tns_name": None,
        "unrelated": 5,
    }
    found = discovery.sherlock_fields(message)
    assert "sherlock_classifications" in found
    assert "sherlock_classifications.classification" in found
    assert "annotations.separationArcsec" in found
    assert "tns_name" in found
    assert "unrelated" not in found


def test_sherlock_fields_on_an_empty_message() -> None:
    assert discovery.sherlock_fields({}) == []
