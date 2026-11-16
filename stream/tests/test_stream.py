"""The stream pipeline's own pieces: reading a message, and the filter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lsn_stream as s

VETO = SimpleNamespace(
    glat_abs_min=10.0,
    n_dia_sources_min=2,
    first_detection_within_days=100.0,
    require_tns_null=True,
    exclude_classifications=["VS", "AGN"],
    host_sep_arcsec_min=0.0,
    host_sep_arcsec_max=5.0,
)
GOOD = {
    "glat": -45.0,
    "nDiaSources": 2,
    "firstDiaSourceMjdTai": 61350.0,
    "tns_name": None,
    "classification": "SN",
    "separationArcsec": 1.0,
}
NOW = 61359.0


def test_a_good_row_passes_and_each_clause_can_reject_it() -> None:
    assert s.passes_filter(GOOD, VETO, NOW)
    for change in (
        {"glat": 5.0},
        {"glat": None},
        {"nDiaSources": 1},
        {"tns_name": "2026abc"},
        {"classification": "VS"},
        {"separationArcsec": 7.0},
        {"firstDiaSourceMjdTai": NOW - 101},
    ):
        assert not s.passes_filter(GOOD | change, VETO, NOW), change


def test_unclassified_objects_are_kept() -> None:
    # No Sherlock class, no host separation: kept, as in the archive pipeline.
    row = GOOD | {"classification": None, "separationArcsec": float("nan")}
    assert s.passes_filter(row, VETO, NOW)


def test_a_full_lasair_message_needs_no_lookup_and_a_bare_one_does() -> None:
    full = {"diaObjectId": 7, "ra": 1.0, "decl": 2.0, "lastDiaSourceMjdTai": 61359.0} | GOOD
    trigger = s.decode_lasair(json.dumps(full).encode(), 100.0)
    assert trigger is not None and trigger.dia_object_id == 7 and trigger.row is not None
    assert trigger.row["decl"] == 2.0
    bare = s.decode_lasair(b'{"o": 9, "r": 1.0, "d": 2.0, "UTC": "x"}', 100.0)
    assert bare is not None and bare.dia_object_id == 9 and bare.row is None
    assert s.decode_lasair(b"not json", 100.0) is None


def test_exposure_time_is_converted_from_tai() -> None:
    # MJD 40587.0 TAI is 37 s before the Unix epoch in UTC.
    assert s.mjd_tai_to_unix(40587.0) == -37.0
