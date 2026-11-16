"""``lenssn count-alerts``: alert counts per broker for a time window.

No broker is contacted: Fink and Lasair are replaced by recorded answers, and
the Pitt-Google query is checked as text.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import pytest

from lenssn import alert_counts
from lenssn.config import PipelineConfig, load_config
from lenssn.pools.base import PoolUnavailableError


@pytest.fixture
def cfg() -> PipelineConfig:
    config = load_config()
    config.alert_counts.fink_retry_pause_s = 0.0
    return config


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)  # type: ignore[misc,arg-type]


# --------------------------------------------------------------------------
# the window
# --------------------------------------------------------------------------


def test_bare_dates_mean_whole_days_both_ends_included() -> None:
    start, end = alert_counts.parse_window("2026-11-12", "2026-11-13", max_days=400)
    assert (start, end) == (utc(2026, 11, 12), utc(2026, 11, 14))
    assert alert_counts.utc_days(start, end) == [date(2026, 11, 12), date(2026, 11, 13)]
    assert alert_counts.is_whole_days(start, end)


def test_times_within_a_day_are_kept_as_given() -> None:
    start, end = alert_counts.parse_window(
        "2026-11-12T06:00:00", "2026-11-12T18:30:00", max_days=400
    )
    assert (start, end) == (utc(2026, 11, 12, 6), utc(2026, 11, 12, 18, 30))
    assert alert_counts.utc_days(start, end) == [date(2026, 11, 12)]
    assert not alert_counts.is_whole_days(start, end)


@pytest.mark.parametrize(
    ("t1", "t2"),
    [("2026-11-13", "2026-11-12"), ("yesterday", "2026-11-12"), ("2025-01-01", "2026-11-12")],
)
def test_bad_windows_are_refused(t1: str, t2: str) -> None:
    with pytest.raises(alert_counts.AlertCountError):
        alert_counts.parse_window(t1, t2, max_days=400)


def test_utc_midnight_is_37_seconds_later_in_tai() -> None:
    # MJD 61356 = 2026-11-12. Rubin's times are TAI, 37 s ahead of UTC.
    mjd = alert_counts.utc_to_mjd_tai(utc(2026, 11, 12))
    assert mjd == pytest.approx(61356 + 37 / 86400, abs=1e-9)
    assert alert_counts.mjd_day_to_date(61356.0) == date(2026, 11, 12)


# --------------------------------------------------------------------------
# Pitt-Google
# --------------------------------------------------------------------------


def test_pittgoogle_query_joins_every_table_and_counts_by_observing_day(
    cfg: PipelineConfig,
) -> None:
    sql = alert_counts.pittgoogle_sql(cfg, ["alerts_v11_1", "alerts_v11_2"])
    assert sql.count("alerts_v11_") == 2
    assert "UNION ALL" in sql
    # Filters on publish date (cost) and on observing date (the answer).
    assert "kafkaPublishTimestamp >= TIMESTAMP(@pub_start)" in sql
    assert "obs >= TIMESTAMP(@start) AND obs < TIMESTAMP(@end)" in sql
    assert "- 37000000 MICROSECOND" in sql
    assert "ROLLUP(day)" in sql
    assert "SELECT *" not in sql.upper()
    for band in alert_counts.BANDS:
        assert f"AS alerts_{band}" in sql


# --------------------------------------------------------------------------
# Fink
# --------------------------------------------------------------------------

FINK_1112 = {
    "f:alerts": "235039",
    "f:alerts_g": "0",
    "f:alerts_i": "157600",
    "f:alerts_r": "15606",
    "f:alerts_u": "0",
    "f:alerts_y": "0",
    "f:alerts_z": "61833",
    "f:in_tns": "1237",
    "f:is_first": "48606",
    "f:is_sso": "68919",
    "f:objects": "112817",
    "f:visits": "145",
    "f:night": "20261112",
}


class FakeFink:
    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.asked: list[str] = []

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        assert path == "/api/v1/statistics"
        self.asked.append(payload["date"])
        answer = self.answers[payload["date"]]
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_fink_asks_once_per_night_and_sums_only_what_adds_up(cfg: PipelineConfig) -> None:
    fake = FakeFink({"20261112": [FINK_1112], "20261113": []})
    result = alert_counts.count_fink(cfg, utc(2026, 11, 12), utc(2026, 11, 14), pool=fake)

    assert fake.asked == ["20261112", "20261113"]
    assert result.ok
    rows = result.per_day.set_index("day")
    assert rows.loc["2026-11-12", "alerts"] == 235039
    assert rows.loc["2026-11-12", "asteroid_alerts"] == 68919
    assert rows.loc["2026-11-13", "status"] == "no entry at Fink"
    assert rows.loc["whole window", "alerts"] == 235039
    # One object seen on two nights is one object: never summed.
    assert pd.isna(rows.loc["whole window", "objects"])


def test_a_fink_night_that_fails_is_retried_then_reported_not_zeroed(
    cfg: PipelineConfig,
) -> None:
    down = PoolUnavailableError("Fink HTTP 504: Gateway Time-out", status=504)
    fake = FakeFink({"20261112": [FINK_1112], "20261113": down})
    result = alert_counts.count_fink(cfg, utc(2026, 11, 12), utc(2026, 11, 14), pool=fake)

    assert fake.asked == ["20261112", "20261113", "20261113"]  # fink_attempts = 2
    rows = result.per_day.set_index("day")
    assert "504" in rows.loc["2026-11-13", "status"]
    assert pd.isna(rows.loc["2026-11-13", "alerts"])
    assert "incomplete" in rows.loc["whole window", "status"]


def test_fink_down_for_every_night_is_a_failure(cfg: PipelineConfig) -> None:
    down = PoolUnavailableError("Fink HTTP 504", status=504)
    fake = FakeFink({"20261112": down})
    result = alert_counts.count_fink(cfg, utc(2026, 11, 12), utc(2026, 11, 13), pool=fake)
    assert not result.ok
    assert "504" in result.error


def test_fink_says_when_partial_days_are_counted_whole(cfg: PipelineConfig) -> None:
    fake = FakeFink({"20261112": [FINK_1112]})
    result = alert_counts.count_fink(cfg, utc(2026, 11, 12, 6), utc(2026, 11, 12, 18), pool=fake)
    assert "counted in full" in result.note


# --------------------------------------------------------------------------
# Lasair
# --------------------------------------------------------------------------


class FakeLasair:
    """Answers the four aggregate calls with the shapes Lasair returns."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def query(self, *, selected: str, tables: str, conditions: str, limit: int) -> Any:
        self.calls.append({"selected": selected, "tables": tables, "conditions": conditions})
        if "sherlock" not in tables:
            return [{"day": 61356.0, "n": 100}, {"day": 61357.0, "n": 10}]
        return [
            {"day": 61356.0, "cls": "VS", "n": 50},
            {"day": 61356.0, "cls": "NT", "n": 5},
            {"day": 61357.0, "cls": "SN", "n": 4},
        ]


def test_lasair_costs_four_calls_whatever_the_window(cfg: PipelineConfig) -> None:
    for end in (utc(2026, 11, 14), utc(2027, 11, 1)):
        fake = FakeLasair()
        result = alert_counts.count_lasair(cfg, utc(2026, 11, 12), end, lasair_client=fake)
        assert len(fake.calls) == 4
        assert result.cost == "4 calls"
        assert all("GROUP BY" in c["conditions"] for c in fake.calls)


def test_lasair_reports_objects_by_class_and_keeps_the_unclassified(
    cfg: PipelineConfig,
) -> None:
    fake = FakeLasair()
    result = alert_counts.count_lasair(
        cfg, utc(2026, 11, 12), utc(2026, 11, 14), lasair_client=fake
    )

    assert result.ok
    assert "OBJECTS, not alerts" in result.note
    last = result.per_day[result.per_day["detection"] == "last"].set_index("day")
    assert last.loc["2026-11-12", "objects"] == 100
    assert last.loc["2026-11-12", "VS"] == 50
    assert last.loc["2026-11-12", "NT"] == 5
    assert last.loc["2026-11-12", "no_sherlock_row"] == 45
    assert last.loc["2026-11-13", "SN"] == 4
    assert last.loc["2026-11-13", "no_sherlock_row"] == 6
    # Each object has one last-detection day, so the days add up.
    assert last.loc["whole window", "objects"] == 110


def test_lasair_window_is_in_tai(cfg: PipelineConfig) -> None:
    fake = FakeLasair()
    alert_counts.count_lasair(cfg, utc(2026, 11, 12), utc(2026, 11, 14), lasair_client=fake)
    assert "lastDiaSourceMjdTai >= 61356.00042824" in fake.calls[0]["conditions"]
    assert "FLOOR(objects.lastDiaSourceMjdTai - 37/86400)" in fake.calls[0]["selected"]


def test_lasair_failure_is_reported_not_raised(cfg: PipelineConfig) -> None:
    class Refusing:
        def query(self, **_: Any) -> Any:
            raise RuntimeError("Bad Request")

    result = alert_counts.count_lasair(
        cfg, utc(2026, 11, 12), utc(2026, 11, 14), lasair_client=Refusing()
    )
    assert not result.ok
    assert "Bad Request" in result.error


def test_unknown_broker_is_an_error(cfg: PipelineConfig) -> None:
    with pytest.raises(alert_counts.AlertCountError):
        alert_counts.count_all(cfg, utc(2026, 11, 12), utc(2026, 11, 13), ["antares"])
