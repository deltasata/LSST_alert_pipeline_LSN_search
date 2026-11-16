"""YAML edits that change one value and keep every comment in the file."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from lenssn import yaml_edit
from lenssn.yaml_edit import KeyNotFoundError, format_scalar, set_scalar

SAMPLE = """\
# top comment
bigquery:
  source_project: ardent-cycling-243415
  dataset: lsst
  table: null # resolved by: lenssn discover-schema
  location: null

lasair:
  # the ZTF/LSST trap lives here
  api_endpoint: https://lasair-lsst.lsst.ac.uk/api/
  kafka:
    broker: kafka.lsst.ac.uk:9092
    topic: null # resolved by: lenssn discover-topics
    group_id: lenssn-sherlock-v1
"""


def test_sets_a_top_level_nested_scalar() -> None:
    out = set_scalar(SAMPLE, "bigquery.table", "alerts_v10_0")
    assert "table: alerts_v10_0" in out
    assert yaml.safe_load(out)["bigquery"]["table"] == "alerts_v10_0"


def test_sets_a_deeply_nested_scalar() -> None:
    out = set_scalar(SAMPLE, "lasair.kafka.topic", "lasair_lsst_alerts")
    assert yaml.safe_load(out)["lasair"]["kafka"]["topic"] == "lasair_lsst_alerts"


def test_trailing_comment_survives() -> None:
    out = set_scalar(SAMPLE, "bigquery.table", "alerts_v10_0")
    assert "table: alerts_v10_0 # resolved by: lenssn discover-schema" in out


def test_every_other_comment_survives() -> None:
    out = set_scalar(SAMPLE, "bigquery.table", "alerts_v10_0")
    assert "# top comment" in out
    assert "# the ZTF/LSST trap lives here" in out
    assert out.count("#") == SAMPLE.count("#")


def test_nothing_else_changes() -> None:
    out = set_scalar(SAMPLE, "bigquery.table", "alerts_v10_0")
    before = SAMPLE.splitlines()
    after = out.splitlines()
    assert len(before) == len(after)
    differing = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    assert len(differing) == 1


def test_indentation_is_preserved() -> None:
    out = set_scalar(SAMPLE, "lasair.kafka.topic", "t")
    line = next(ln for ln in out.splitlines() if ln.strip().startswith("topic:"))
    assert line.startswith("    topic:")


def test_ambiguous_short_key_resolves_by_full_path() -> None:
    """'topic' only matches under lasair.kafka, not as a bare key anywhere."""
    with pytest.raises(KeyNotFoundError):
        set_scalar(SAMPLE, "topic", "t")


def test_missing_path_raises_instead_of_appending() -> None:
    """A path that does not exist raises; nothing is appended."""
    with pytest.raises(KeyNotFoundError, match=r"bigquery\.tabel"):
        set_scalar(SAMPLE, "bigquery.tabel", "x")


def test_setting_null_back() -> None:
    out = set_scalar(SAMPLE, "bigquery.dataset", None)
    assert yaml.safe_load(out)["bigquery"]["dataset"] is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "null"),
        (True, "true"),
        (False, "false"),
        (10, "10"),
        (1.5, "1.5"),
        ("alerts_v10_0", "alerts_v10_0"),
        ("us-central1", "us-central1"),
        ("a.b.c", "a.b.c"),
        ("", '""'),
        ("has space", '"has space"'),
        ("yes", '"yes"'),  # would otherwise parse as boolean True
        ("null", '"null"'),
        ("has # hash", '"has # hash"'),
    ],
)
def test_scalar_formatting(value: object, expected: str) -> None:
    assert format_scalar(value) == expected


def test_quoted_value_round_trips_as_a_string() -> None:
    out = set_scalar(SAMPLE, "bigquery.dataset", "yes")
    assert yaml.safe_load(out)["bigquery"]["dataset"] == "yes"


def test_hash_inside_a_value_is_not_treated_as_a_comment() -> None:
    text = 'a:\n  b: "keep # this"\n'
    out = set_scalar(text, "a.b", "new")
    assert yaml.safe_load(out)["a"]["b"] == "new"
    assert "#" not in out


def test_update_file_applies_several_keys(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.yaml"
    path.write_text(SAMPLE, encoding="utf-8")
    yaml_edit.update_file(
        path,
        {
            "bigquery.table": "alerts_v10_0",
            "bigquery.location": "us-central1",
            "lasair.kafka.topic": "lasair_lsst",
        },
    )
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert parsed["bigquery"]["table"] == "alerts_v10_0"
    assert parsed["bigquery"]["location"] == "us-central1"
    assert parsed["lasair"]["kafka"]["topic"] == "lasair_lsst"


def test_update_file_is_all_or_nothing(tmp_path: Path) -> None:
    """If one key fails, the file is left unchanged."""
    path = tmp_path / "pipeline.yaml"
    path.write_text(SAMPLE, encoding="utf-8")
    with pytest.raises(KeyNotFoundError):
        yaml_edit.update_file(path, {"bigquery.table": "ok", "bigquery.nope": "x"})
    assert path.read_text(encoding="utf-8") == SAMPLE
    assert not list(tmp_path.glob("*.tmp"))


def test_the_real_pipeline_yaml_survives_a_write_back(tmp_path: Path) -> None:
    """On the shipped configuration file: values change, comments do not."""
    from lenssn.config import DEFAULT_CONFIG_PATH

    original = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    path = tmp_path / "pipeline.yaml"
    path.write_text(original, encoding="utf-8")

    yaml_edit.update_file(
        path,
        {
            "bigquery.table": "alerts_v10_0",
            "bigquery.table_fqn": "ardent-cycling-243415.lsst.alerts_v10_0",
            "bigquery.location": "us-central1",
            "lasair.kafka.topic": "lasair_lsst_test",
            "cutouts.bucket": "ardent-cycling-243415-lsst-alerts",
        },
    )
    updated = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(updated)

    assert parsed["bigquery"]["table_fqn"] == "ardent-cycling-243415.lsst.alerts_v10_0"
    assert parsed["cutouts"]["bucket"] == "ardent-cycling-243415-lsst-alerts"
    # Every comment is still there.
    assert updated.count("#") == original.count("#")
    assert "HEALPix order 9" in updated
    assert "BigQuery bills on bytes scanned" in updated
