"""Part A (``lenssn.parta``): A00, A0, the detection count up to T2, the filters.

No broker is contacted: Lasair, Pitt-Google and Babamul are replaced by stand-ins.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pytest
from astropy.time import Time

from lenssn import bulk, parta
from lenssn.associate import WINDOW_END, WINDOW_START
from lenssn.config import PipelineConfig, load_config
from lenssn.sources.base import SourceUnavailableError

BIG = 170028500582924412  # a real 18-digit object id: must survive every step exactly


@pytest.fixture
def cfg() -> PipelineConfig:
    return load_config()


def row(**over: Any) -> dict[str, Any]:
    base = {
        "diaObjectId": BIG,
        "ra": 150.0,
        "decl": 2.0,
        "firstDiaSourceMjdTai": 61381.5,
        "lastDiaSourceMjdTai": 61381.6,
        "nDiaSources": 1,
        "glat": 40.0,
        "tns_name": None,
        "classification": "SN",
        "separationArcsec": 1.0,
        "alerts_to_t2": 3,
    }
    return {**base, **over}


@pytest.mark.parametrize(
    "over, kept",
    [
        ({}, True),
        ({"glat": 4.0}, False),
        ({"glat": -40.0}, True),
        ({"glat": None}, False),
        ({"alerts_to_t2": 1}, False),
        ({"alerts_to_t2": 2}, True),
        ({"alerts_to_t2": None}, False),
        ({"nDiaSources": 1}, True),  # Lasair's counter is not used
        ({"tns_name": "2026abc"}, False),
        ({"classification": "AGN"}, False),
        ({"classification": "VS"}, False),
        ({"classification": None}, True),
        ({"classification": None, "separationArcsec": None}, True),  # no Sherlock row
        ({"separationArcsec": 0.4}, False),
        ({"separationArcsec": 0.5}, True),
        ({"separationArcsec": 10.0}, True),
        ({"separationArcsec": 10.1}, False),
    ],
)
def test_filters(cfg: PipelineConfig, over: dict[str, Any], kept: bool) -> None:
    out, _ = parta.apply_filters(pd.DataFrame([row(**over)]), cfg)
    assert (len(out) == 1) is kept


def test_filters_report_what_each_one_removed(cfg: PipelineConfig) -> None:
    changes: list[dict[str, Any]] = [{}, {"glat": 1.0}, {"alerts_to_t2": 1}]
    rows = pd.DataFrame([row(diaObjectId=i, **o) for i, o in enumerate(changes)])
    _, steps = parta.apply_filters(rows, cfg)
    assert [s["filter"] for s in steps][:2] == ["|Galactic latitude|", "alerts up to T2"]
    assert [s["removed"] for s in steps][:2] == [1, 1]


def test_lasair_is_read_in_a_fixed_order_and_never_cut_short(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lenssn.sources import lasair_rest

    page = min(cfg.lasair.api_limits.max_rows_per_call, cfg.lasair.api_limits.max_rows_per_query)
    asked: list[str] = []

    class FullPages:
        def query(self, **kw: Any) -> list[dict[str, Any]]:
            asked.append(kw["conditions"])
            start = len(asked) * 10 * page
            return [{"diaObjectId": start + i} for i in range(page)]

    monkeypatch.setattr(lasair_rest.LasairRestSource, "_lasair", lambda self: FullPages())
    with pytest.raises(SourceUnavailableError, match="more than"):
        parta.lasair_query(cfg, "objects.diaObjectId", "objects", "x = 1", 3)
    assert len(asked) == 3 and all(c.endswith("ORDER BY objects.diaObjectId") for c in asked)
    # each page starts after the last id of the one before
    assert asked[0] == "(x = 1) ORDER BY objects.diaObjectId"
    assert f"objects.diaObjectId > {10 * page + page - 1} " in asked[1]


def test_a_row_removed_between_pages_does_not_skip_another(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lenssn.sources import lasair_rest

    monkeypatch.setattr(cfg.lasair.api_limits, "max_rows_per_call", 2)
    table = [10, 20, 30, 40, 50]

    class Lasair:
        def query(self, **kw: Any) -> list[dict[str, Any]]:
            after = (
                int(kw["conditions"].split("> ")[1].split()[0]) if ">" in kw["conditions"] else -1
            )
            got = [{"diaObjectId": i} for i in table if i > after][: kw["limit"]]
            if after == -1:
                table.remove(10)  # Lasair drops a row already read
            return got

    monkeypatch.setattr(lasair_rest.LasairRestSource, "_lasair", lambda self: Lasair())
    rows, _ = parta.lasair_query(cfg, "objects.diaObjectId", "objects", "x = 1", 10)
    assert rows["diaObjectId"].tolist() == [10, 20, 30, 40, 50]


def _lasair_stand_in(
    monkeypatch: pytest.MonkeyPatch, objs: pd.DataFrame, sherlock: pd.DataFrame
) -> None:
    answers = iter([(objs, 1), (sherlock, 1)])
    monkeypatch.setattr(parta, "lasair_query", lambda *a: next(answers))


def _objects() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diaObjectId": [BIG, BIG + 1, BIG + 2, BIG + 3],
            "ra": 150.0,
            "decl": 2.0,
            "firstDiaSourceMjdTai": 61381.5,
            "lastDiaSourceMjdTai": 61381.6,
            "nDiaSources": 1,
            "glat": 40.0,
            "tns_name": None,
        }
    )


def test_set_a_with_pitt_google(cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    sherlock = pd.DataFrame(
        {
            "diaObjectId": [BIG + 1, BIG + 2],
            "classification": ["SN", "AGN"],
            "separationArcsec": 1.0,
        }
    )
    _lasair_stand_in(monkeypatch, _objects(), sherlock)
    # BIG+3 is not in A00 (no alert in the window at Pitt-Google)
    monkeypatch.setattr(
        parta, "a00", lambda *a: pd.DataFrame({"diaObjectId": [BIG, BIG + 1, BIG + 2]})
    )
    seen: dict[str, Any] = {}

    def count(c: Any, ids: list[int], t2: Time) -> tuple[pd.DataFrame, dict[str, Any]]:
        seen["ids"] = ids
        return pd.DataFrame({"diaObjectId": ids, "alerts_to_t2": [2, 5, 4]}), {
            "broker": "Pitt-Google"
        }

    monkeypatch.setattr(parta, "count_to_t2", count)
    start, end = datetime(2026, 12, 7, 12, tzinfo=UTC), datetime(2026, 12, 8, 12, tzinfo=UTC)
    frame, s = parta.build_seta(cfg, start, end)
    assert seen["ids"] == [BIG, BIG + 1, BIG + 2]
    # BIG: no Sherlock row, kept; BIG+1: SN, kept; BIG+2: AGN, removed
    assert frame["diaObjectId"].tolist() == [BIG, BIG + 1]
    assert frame["has_sherlock_row"].tolist() == [False, True]
    assert frame["alerts_to_t2"].tolist() == [2, 5]
    assert s["a0_objects"] == 3 and s["lasair_not_in_a00"] == 1
    assert s["kept_without_sherlock_row"] == 1 and s["seta_objects"] == 2
    # the window carried to Part B is in TAI, like the alert times
    assert frame[WINDOW_END].iloc[0] == pytest.approx(Time(end).tai.mjd, abs=1e-9)
    assert frame[WINDOW_START].iloc[0] == pytest.approx(Time(start).tai.mjd, abs=1e-9)


class FakeBabamul:
    """Alerts per object: (alert id, time, TAI MJD)."""

    def __init__(self, alerts_of: dict[int, list[tuple[int, float]]]) -> None:
        self.alerts_of = alerts_of

    def fetch_lightcurves(self, frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"diaObjectId": o, "diaSourceId": a, "midpointMjdTai": t}
                for o in frame["diaObjectId"]
                for a, t in self.alerts_of.get(int(o), [])
            ]
        )


def test_babamul_replaces_pitt_google_when_it_is_down(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    t1, t2 = Time(61381.0, format="mjd", scale="tai"), Time(61382.0, format="mjd", scale="tai")
    monkeypatch.setattr(cfg.sherlock_filter, "lookback_days", 20.0)  # T1 - L = 61361
    objs = _objects().iloc[:3].copy()
    objs["firstDiaSourceMjdTai"] = [61381.5, 61370.0, 61370.0]  # new; older; older
    _lasair_stand_in(monkeypatch, objs, pd.DataFrame())
    babamul = FakeBabamul(
        {  # BIG+1 has an alert in the window, BIG+2 has none; the alert after T2 is not counted
            BIG: [(1, 61381.5), (2, 61381.7), (3, 61383.0)],
            BIG + 1: [(4, 61370.0), (5, 61381.2)],
            BIG + 2: [(6, 61370.0), (7, 61375.0)],
        }
    )
    monkeypatch.setattr(bulk, "_babamul", lambda c: babamul)
    rows, s = parta.a0(cfg, t1, t2, None)
    assert dict(zip(rows["diaObjectId"], rows["alerts_to_t2"], strict=True)) == {
        BIG: 2,
        BIG + 1: 2,
    }
    assert s["count"]["broker"] == "Babamul" and s["lasair_not_in_a00"] is None


def test_the_count_falls_back_to_babamul(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    t1, t2 = Time(61381.0, format="mjd", scale="tai"), Time(61382.0, format="mjd", scale="tai")
    _lasair_stand_in(monkeypatch, _objects().iloc[:1].copy(), pd.DataFrame())

    def down(*a: Any) -> None:
        raise RuntimeError("no answer")

    monkeypatch.setattr(parta, "count_to_t2", down)
    monkeypatch.setattr(
        bulk, "_babamul", lambda c: FakeBabamul({BIG: [(1, 61381.5), (2, 61381.6)]})
    )
    rows, s = parta.a0(cfg, t1, t2, pd.DataFrame({"diaObjectId": [BIG]}))
    assert rows["alerts_to_t2"].tolist() == [2]
    assert s["count"]["broker"] == "Babamul" and "unavailable" in s["count"]["note"]


def test_both_down_stops_part_a(cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    t1, t2 = Time(61381.0, format="mjd", scale="tai"), Time(61382.0, format="mjd", scale="tai")
    _lasair_stand_in(monkeypatch, _objects().iloc[:1].copy(), pd.DataFrame())

    class Down:
        def fetch_lightcurves(self, frame: pd.DataFrame) -> pd.DataFrame:
            raise RuntimeError("no answer")

    monkeypatch.setattr(bulk, "_babamul", lambda c: Down())
    with pytest.raises(SourceUnavailableError, match="both unavailable"):
        parta.a0(cfg, t1, t2, None)


def test_the_count_is_sent_in_parts(cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    from lenssn import alert_counts, bq
    from lenssn.partb import pittgoogle

    monkeypatch.setattr(parta, "IDS_PER_QUERY", 2)
    monkeypatch.setattr(
        pittgoogle, "discover_table_windows", lambda c: {"t": ("2026-02-12", "2026-12-31")}
    )
    monkeypatch.setattr(parta, "_union", lambda *a: "SELECT 1")
    monkeypatch.setattr(alert_counts, "_ledger_gib", lambda c: 0.0)
    sent: list[list[int]] = []

    def run_query(sql: str, **kw: Any) -> pd.DataFrame:
        sent.append(kw["params"]["ids"])
        return pd.DataFrame({"diaObjectId": kw["params"]["ids"][:1], "alerts_to_t2": [7]})

    monkeypatch.setattr(bq, "run_query", run_query)
    ids = [BIG, BIG + 1, BIG + 2, BIG + 3, BIG + 4]
    counts, info = parta.count_to_t2(cfg, ids, Time(61382.0, format="mjd", scale="tai"))
    assert sent == [[BIG, BIG + 1], [BIG + 2, BIG + 3], [BIG + 4]] and info["queries"] == 3
    assert dict(zip(counts["diaObjectId"], counts["alerts_to_t2"], strict=True)) == {
        BIG: 7,
        BIG + 1: 0,
        BIG + 2: 7,
        BIG + 3: 0,
        BIG + 4: 7,
    }


def test_an_object_whose_first_alert_is_before_the_window_is_not_new(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Lasair says all three were first detected in the window; Pitt-Google holds an
    # alert of BIG+1 from a year earlier, so BIG+1 is not new and leaves A0.
    _lasair_stand_in(monkeypatch, _objects().iloc[:3].copy(), pd.DataFrame())
    monkeypatch.setattr(
        parta, "a00", lambda *a: pd.DataFrame({"diaObjectId": [BIG, BIG + 1, BIG + 2]})
    )
    first = pd.to_datetime(["2026-12-07T13:00:00Z", "2025-11-10T03:00:00Z", None], utc=True)

    def count(c: Any, ids: list[int], t2: Time) -> tuple[pd.DataFrame, dict[str, Any]]:
        out = pd.DataFrame(
            {"diaObjectId": ids, "alerts_to_t2": [2, 2, 2], "first_alert_utc": first}
        )
        out["first_alert_mjd_tai"] = parta.first_alert_mjd_tai(out)
        return out, {"broker": "Pitt-Google"}

    monkeypatch.setattr(parta, "count_to_t2", count)
    start, end = datetime(2026, 12, 7, 12, tzinfo=UTC), datetime(2026, 12, 8, 12, tzinfo=UTC)
    frame, s = parta.build_seta(cfg, start, end)
    assert frame["diaObjectId"].tolist() == [BIG, BIG + 2]  # no alert found: kept
    assert s["first_alert_before_window"] == 1 and s["a0_objects"] == 2


def test_first_alert_time_is_tai() -> None:
    got = parta.first_alert_mjd_tai(pd.DataFrame({"first_alert_utc": ["2026-12-08T00:00:00Z"]}))
    assert got.iloc[0] == pytest.approx(Time("2026-12-08T00:00:00", scale="utc").tai.mjd, abs=1e-9)
