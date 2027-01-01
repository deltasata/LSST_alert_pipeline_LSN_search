"""Part B backends: interchangeable, and independent of each other.

The association criteria are shared and are tested in ``test_associate.py``.
Checked here: no backend imports another, all return the same columns, and
an unknown backend name is an error.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from lenssn import associate, partb
from lenssn.config import PipelineConfig, load_config
from lenssn.partb.base import PartBError

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


def as_detections(objects: pd.DataFrame) -> pd.DataFrame:
    """An object table reshaped into what DETECTION_SQL returns.

    One row per detection, with the object's position and the detection's own.
    Two epochs per object, so that the interval is not a single point.
    """
    rows = []
    for row in objects.itertuples(index=False):
        for k, mjd in enumerate((row.firstDiaSourceMjdTai, row.lastDiaSourceMjdTai)):
            rows.append(
                {
                    "diaObjectId": row.diaObjectId,
                    "object_ra": row.ra,
                    "object_dec": row.dec,
                    "diaSourceId": row.diaObjectId * 10 + k,
                    "ra": row.ra,
                    "dec": row.dec,
                    "midpointMjdTai": mjd,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def _set_a_alerts_from_the_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pitt-Google's first query (the Set A objects' own alerts), from the test frame."""
    from lenssn.partb.pittgoogle import PittGooglePartB

    def own_alerts(self: Any, frame: pd.DataFrame, **_: Any) -> tuple[pd.DataFrame, dict]:
        rows = as_detections(frame)[["diaObjectId", "diaSourceId", "midpointMjdTai"]]
        return rows, {"query_seconds": 0.0}

    monkeypatch.setattr(PittGooglePartB, "fetch_set_a_alerts", own_alerts)


def set_a(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diaObjectId": np.arange(1, n + 1, dtype="int64"),
            "ra": np.linspace(150.0, 150.002, n),
            "dec": np.linspace(2.0, 2.002, n),
            "firstDiaSourceMjdTai": np.full(n, 61220.0),
            "lastDiaSourceMjdTai": np.full(n, 61230.0),
            "nDiaSources": np.full(n, 3, dtype="int64"),
        }
    )


# --------------------------------------------------------------------------
# independence
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("lenssn.partb.fink", "lenssn.partb.pittgoogle"),
        ("lenssn.partb.fink", "lenssn.partb.fink_xmatch"),
        ("lenssn.partb.pittgoogle", "lenssn.partb.fink"),
        ("lenssn.partb.pittgoogle", "lenssn.partb.fink_xmatch"),
        ("lenssn.partb.fink_xmatch", "lenssn.partb.fink"),
        ("lenssn.partb.fink_xmatch", "lenssn.partb.pittgoogle"),
    ],
)
def test_backends_do_not_import_each_other(module: str, forbidden: str) -> None:
    """Importing one backend does not load another.

    Checked in a fresh interpreter, because earlier tests may already have
    loaded both in this one.
    """
    code = (
        f"import importlib, sys; importlib.import_module({module!r}); "
        f"sys.exit(1 if {forbidden!r} in sys.modules else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, (
        f"{module} pulled in {forbidden}; the backends must be independent.\n{result.stderr}"
    )


def test_backend_source_files_do_not_reference_each_other() -> None:
    """No backend file names another; this also catches an import inside a function."""
    pairs = [
        ("fink", "pittgoogle"),
        ("fink", "fink_xmatch"),
        ("pittgoogle", "fink"),
        ("pittgoogle", "fink_xmatch"),
        ("fink_xmatch", "fink"),
        ("fink_xmatch", "pittgoogle"),
    ]
    import re

    for name, other in pairs:
        text = (REPO / "src" / "lenssn" / "partb" / f"{name}.py").read_text()
        # A :mod: cross-reference in a docstring is not a dependency.
        prose = text.replace(f":mod:`lenssn.partb.{other}`", "")
        # Whole module name only: "partb.fink" is a prefix of "partb.fink_xmatch".
        hits = re.findall(rf"partb\.{other}(?![A-Za-z0-9_])", prose)
        assert not hits, f"partb/{name}.py references partb.{other}"


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------


def test_get_backend_by_name(cfg: PipelineConfig) -> None:
    assert partb.get_backend("fink").name == "fink"
    assert partb.get_backend("pittgoogle").name == "pittgoogle"


def test_get_backend_from_config(cfg: PipelineConfig) -> None:
    assert partb.get_backend(config=cfg).name == cfg.partb.backend


def test_unknown_backend_is_an_error_not_a_default() -> None:
    """A misspelt backend name raises; it does not fall back to another broker."""
    with pytest.raises(PartBError, match="unknown Part B backend"):
        partb.get_backend("finkk")


def test_every_registered_backend_satisfies_the_protocol(cfg: PipelineConfig) -> None:
    for name in partb.REGISTRY:
        backend = partb.get_backend(name)
        assert backend.name == name
        assert callable(backend.run)
        described = backend.describe(cfg)
        assert described["backend"] == name
        for key in ("broker", "access", "coverage", "intervals", "metered"):
            assert key in described, f"{name} does not describe {key}"


def test_describe_all_covers_the_registry(cfg: PipelineConfig) -> None:
    names = {d["backend"] for d in partb.describe_all(cfg)}
    assert names == set(partb.REGISTRY)


# --------------------------------------------------------------------------
# the shared contract
# --------------------------------------------------------------------------


def test_set_a_is_validated_by_name(cfg: PipelineConfig) -> None:
    """A missing Set A column is reported before any broker is contacted."""
    for name in partb.REGISTRY:
        with pytest.raises(PartBError, match="missing"):
            partb.get_backend(name).run(pd.DataFrame({"ra": [1.0]}), config=cfg)


def test_empty_set_a_is_refused(cfg: PipelineConfig) -> None:
    for name in partb.REGISTRY:
        with pytest.raises(PartBError, match="empty"):
            partb.get_backend(name).run(set_a().iloc[:0], config=cfg)


def test_both_backends_return_the_same_columns(cfg: PipelineConfig, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The output tables have the same columns whichever backend ran."""
    objects = set_a(4)
    close = objects.copy()
    close["diaObjectId"] = close["diaObjectId"] + 100

    # Fink: a broker whose cones return the neighbourhood.
    class _Broker:
        name = "fake"
        capabilities = type("C", (), {"intervals_complete": True})()

        def fetch_cones(self, centres, radius, **kw):  # type: ignore[no-untyped-def]
            frame = close.copy()
            frame["separation_arcsec"] = 3.0
            return {k: frame for k, _, _ in centres}, {"cones": len(centres), "failed": 0}

        def fetch_source_histories(self, ids, *, chunk_size=1000):  # type: ignore[no-untyped-def]
            rows = pd.concat([objects, close], ignore_index=True)
            return pd.DataFrame(
                {
                    "diaObjectId": rows["diaObjectId"],
                    "diaSourceId": rows["diaObjectId"] * 10,
                    "ra": rows["ra"],
                    "dec": rows["dec"],
                    "midpointMjdTai": rows["firstDiaSourceMjdTai"],
                }
            )

    fink_result = partb.get_backend("fink").run(objects, config=cfg, broker=_Broker())

    # Pitt-Google: replace the one method that queries BigQuery.
    backend: Any = partb.get_backend("pittgoogle")
    monkeypatch.setattr(
        backend,
        "fetch_pixels",
        lambda *a, **k: (
            as_detections(pd.concat([objects, close], ignore_index=True)),
            {"pixels": 9},
        ),
    )
    pg_result = backend.run(objects, config=cfg, strategy="pixels")

    for result in (fink_result, pg_result):
        assert list(result.setb.columns) == associate.SETB_COLUMNS
        assert list(result.groups.columns) == associate.GROUP_COLUMNS
        assert {"object_id_1", "object_id_2", "separation_arcsec", "time_gap_days"} <= set(
            result.pairs.columns
        )
    assert pg_result.stats["backend"] == "pittgoogle"
    # the result also unpacks as (table, stats)
    setb, stats = pg_result
    assert setb is pg_result.setb and stats is pg_result.stats


class _PoorPositions:
    """A broker whose object position is that of the first alert."""

    name = "fake"
    capabilities = type("C", (), {"intervals_complete": True, "mean_positions": True})()

    def __init__(self) -> None:
        step = 1 / 3600
        # object 1 and 2: 9.6 arcsec apart by their means, 10.4 by their first alerts;
        # object 3: 10.4 from object 1 by its mean, 9.6 by its first alert
        self.alerts = pd.DataFrame(
            [
                (1, 11, 10.0, 0.0, 61300.0),
                (1, 12, 10.0, 0.0, 61301.0),
                (2, 21, 10.0, 10.4 * step, 61300.0),
                (2, 22, 10.0, 8.8 * step, 61301.0),
                (2, 22, 10.0, 8.8 * step, 61301.0),  # the same alert, held twice
                (3, 31, 10.0, -9.6 * step, 61300.0),
                (3, 32, 10.0, -11.2 * step, 61301.0),
            ],
            columns=["diaObjectId", "diaSourceId", "ra", "dec", "midpointMjdTai"],
        )
        self.radius = 0.0

    def fetch_cones(self, centres, radius, **kw):  # type: ignore[no-untyped-def]
        self.radius = radius
        first = self.alerts.drop_duplicates("diaObjectId")[["diaObjectId", "ra", "dec"]]
        rows = first.assign(firstDiaSourceMjdTai=1.0, lastDiaSourceMjdTai=1.0, nDiaSources=0)
        return {k: rows.copy() for k, _, _ in centres}, {"cones": len(centres), "failed": 0}

    def fetch_source_histories(self, ids, *, chunk_size=1000):  # type: ignore[no-untyped-def]
        return self.alerts[self.alerts["diaObjectId"].isin(ids)]


@pytest.mark.parametrize("moved", [0.0, 1.0 / 3600])
def test_method_1_compares_mean_positions_where_a_broker_has_only_poor_ones(
    cfg: PipelineConfig, moved: float
) -> None:
    """The pairs do not depend on the position Set A came with, and the table shows
    the positions that were compared."""
    broker = _PoorPositions()
    a = set_a(1).assign(diaObjectId=1, ra=10.0, dec=moved)
    result = partb.get_backend("fink").run(a, config=cfg, broker=broker)
    assert broker.radius == pytest.approx(10 + cfg.associate.alert_buffer_arcsec)
    pairs = result.pairs[["object_id_1", "object_id_2"]].to_numpy().tolist()
    assert pairs == [[1, 2]]
    assert result.pairs["separation_arcsec"].iloc[0] == pytest.approx(9.6, abs=1e-3)
    at = result.setb.set_index("diaObjectId")
    assert at.loc[1, "dec"] == pytest.approx(0.0, abs=1e-9)
    assert at.loc[2, "dec"] * 3600 == pytest.approx(9.6, abs=1e-3)


def test_an_alert_held_twice_counts_once() -> None:
    rows = _PoorPositions().alerts
    spans = associate._intervals_from_history(rows)
    assert spans.loc[2, "nDiaSources"] == 2


def test_the_mean_right_ascension_across_zero() -> None:
    assert associate._mean_ra(pd.Series([359.9, 0.1])) % 360 == pytest.approx(0.0, abs=1e-9)
    assert associate._mean_ra(pd.Series([10.0, 20.0])) == pytest.approx(15.0)


def test_groups_and_set_b_use_the_same_numbers() -> None:
    """Objects without a match are left out of the groups: the numbers stay in step."""
    objects = set_a(6)
    links = pd.DataFrame(
        {
            "object_id_1": [objects["diaObjectId"][1], objects["diaObjectId"][3]],
            "object_id_2": [objects["diaObjectId"][2], objects["diaObjectId"][5]],
            "separation_arcsec": [1.0, 2.0],
            "time_gap_days": [0.0, 0.0],
        }
    )
    a = objects.iloc[[1, 4, 5]]
    setb = associate.assemble_setb(a, objects, links, method="object")
    groups = associate._build_groups(
        objects, links, method="object", anchors=set(a["diaObjectId"].astype(int))
    )
    for g in groups.itertuples():
        members = {int(x) for x in str(g.dia_object_ids).split(",")}
        assert members == set(setb["diaObjectId"][setb["assoc_id"] == g.assoc_id].astype(int))
    assert len(groups) == setb["assoc_id"].nunique() == 3


# --------------------------------------------------------------------------
# Pitt-Google specifics: the date->table map, read from Pitt-Google
# --------------------------------------------------------------------------

#: An example table list: each table covers its own range of dates.
WINDOWS = {
    "alerts_v10_0": ("2026-02-12", "2026-05-02"),
    "alerts_v11_0": ("2026-05-12", "2026-07-07"),
    "alerts_v11_1": ("2026-07-09", "2026-11-10"),
    "alerts_v11_2": ("2026-11-11", "2026-11-13"),
}


def test_table_is_chosen_by_date_not_by_recency() -> None:
    from lenssn.partb.pittgoogle import table_for_window

    assert table_for_window("2026-03-01", "2026-03-02", WINDOWS) == ["alerts_v10_0"]
    assert table_for_window("2026-06-01", "2026-06-02", WINDOWS) == ["alerts_v11_0"]
    assert table_for_window("2026-07-10", "2026-07-11", WINDOWS) == ["alerts_v11_1"]


def test_a_window_spanning_two_versions_returns_both() -> None:
    from lenssn.partb.pittgoogle import table_for_window

    assert table_for_window("2026-07-01", "2026-07-14", WINDOWS) == [
        "alerts_v11_0",
        "alerts_v11_1",
    ]
    assert table_for_window("2026-10-30", "2026-11-13", WINDOWS) == [
        "alerts_v11_1",
        "alerts_v11_2",
    ]


def test_a_window_entirely_inside_a_gap_is_an_error() -> None:
    """A date covered by no table is an error, not an empty answer."""
    from lenssn.partb.pittgoogle import table_for_window

    with pytest.raises(PartBError, match="no Pitt-Google alert table covers"):
        table_for_window("2026-07-08", "2026-07-08", WINDOWS)


def test_the_table_list_is_read_from_pittgoogle_not_remembered(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table list is queried from Pitt-Google, once per run, so new tables are found."""
    from lenssn import bq
    from lenssn.partb import pittgoogle

    seen: list[str] = []

    def fake_run_query(sql: str, **kwargs: object) -> pd.DataFrame:
        seen.append(sql)
        assert kwargs.get("require_partition_filter") is False
        return pd.DataFrame(
            {
                "table_name": ["alerts_v11_1", "alerts_v11_2"],
                "first_day": ["20260709", "20261111"],
                "last_day": ["20261110", "20261113"],
            }
        )

    monkeypatch.setattr(bq, "run_query", fake_run_query)
    monkeypatch.setattr(pittgoogle, "_DISCOVERED", {})
    windows = pittgoogle.discover_table_windows(cfg)
    assert windows == {
        "alerts_v11_1": ("2026-07-09", "2026-11-10"),
        "alerts_v11_2": ("2026-11-11", "2026-11-13"),
    }
    assert "INFORMATION_SCHEMA.PARTITIONS" in seen[0]
    pittgoogle.discover_table_windows(cfg)
    assert len(seen) == 1, "read once per run, not once per query"


def test_no_tables_found_is_an_error_not_an_empty_list(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lenssn import bq
    from lenssn.partb import pittgoogle

    monkeypatch.setattr(bq, "run_query", lambda sql, **kwargs: pd.DataFrame())
    monkeypatch.setattr(pittgoogle, "_DISCOVERED", {})
    with pytest.raises(PartBError, match="no alert tables"):
        pittgoogle.discover_table_windows(cfg)


def test_one_query_serves_both_spatial_methods(cfg: PipelineConfig) -> None:
    """Either spatial method needs one fetch: each row carries both positions."""
    objects = set_a(4)
    calls: list[str] = []
    backend: Any = partb.get_backend("pittgoogle")

    def stub(*a: Any, **k: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
        calls.append("fetch")
        return as_detections(objects), {"pixels": 9}

    for method in ("object", "alert"):
        tuned = cfg.model_copy(
            update={"associate": cfg.associate.model_copy(update={"spatial_method": method})}
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(backend, "fetch_pixels", stub)
            set_b, stats = backend.run(objects, config=tuned, strategy="pixels")
        assert list(set_b.columns) == associate.SETB_COLUMNS
        assert stats["method"] == method
    assert len(calls) == 2, "one fetch per run, not one per method"


def test_detection_sql_never_reads_the_history_array(cfg: PipelineConfig) -> None:
    """prvDiaSources costs ~50x more per field than a scalar column and is not needed.

    Every detection arrives as its own alert row, so MIN/MAX over the rows is
    the interval.
    """
    from lenssn.partb.pittgoogle import DETECTION_SQL

    assert "prvDiaSources" not in DETECTION_SQL
    assert "UNNEST(prvDiaSources)" not in DETECTION_SQL
    # One scan of the table: a self-union would be billed twice.
    assert DETECTION_SQL.upper().count("UNION ALL") == 0
    assert DETECTION_SQL.count("FROM `{table}`") == 1
    # Method 1 needs the object position, Method 2 the detection position.
    for column in ("object_ra", "object_dec", "diaSource.ra", "diaSource.dec"):
        assert column in DETECTION_SQL


def test_intervals_survive_without_the_history_array(cfg: PipelineConfig) -> None:
    """First and last dates come from the detection rows; no interval is a single point."""
    objects = set_a(3)
    backend: Any = partb.get_backend("pittgoogle")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(backend, "fetch_pixels", lambda *a, **k: (as_detections(objects), {"pixels": 9}))
        set_b, _ = backend.run(objects, config=cfg, strategy="pixels")
    assert (set_b["lastDiaSourceMjdTai"] > set_b["firstDiaSourceMjdTai"]).all(), (
        "intervals collapsed to a point"
    )


def test_search_pixels_covers_own_pixel_plus_neighbours(cfg: PipelineConfig) -> None:
    """Order-9 pixels are 6.87' wide, far more than the 10" radius, so 9 pixels suffice."""
    from lenssn.partb.pittgoogle import search_pixels

    pixels = search_pixels(set_a(1), cfg)
    assert 1 < len(pixels) <= 9
    assert (pixels >= 0).all(), "hpgeom marks a missing neighbour as -1; it must be dropped"


def test_set_b_excludes_retrieved_objects_that_matched_nothing(cfg: PipelineConfig) -> None:
    """Set B = X union Y. A retrieved object that matched nothing is in neither.

    Set B does not depend on how many unrelated objects a route retrieves.
    """
    anchors_frame = set_a(2)
    far = anchors_frame.copy()
    far["diaObjectId"] = far["diaObjectId"] + 500
    far["ra"] = far["ra"] + 1.0  # nowhere near Set A
    retrieved = pd.concat([anchors_frame, far], ignore_index=True)

    backend: Any = partb.get_backend("pittgoogle")
    import pytest as _pytest

    with _pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            backend, "fetch_pixels", lambda *a, **k: (as_detections(retrieved), {"pixels": 9})
        )
        set_b, _ = backend.run(anchors_frame, config=cfg, strategy="pixels")

    members = set(set_b["diaObjectId"].astype(int))
    assert members == {1, 2}, f"unmatched pool objects leaked into Set B: {members}"
    assert len(set_b) == 2


# --------------------------------------------------------------------------
# Pitt-Google: three retrieval strategies, one Set B
# --------------------------------------------------------------------------


def as_pairs(set_a_frame: pd.DataFrame, companions: pd.DataFrame, sep: float = 3.0) -> pd.DataFrame:
    """What the ``pairs`` strategy returns: one row per (Set A object, companion)."""
    rows = []
    for a, b in zip(
        set_a_frame.itertuples(index=False), companions.itertuples(index=False), strict=False
    ):
        rows.append(
            {
                "seta_id": a.diaObjectId,
                "diaObjectId": b.diaObjectId,
                "object_ra": b.ra,
                "object_dec": b.dec,
                "b_first": b.firstDiaSourceMjdTai,
                "b_last": b.lastDiaSourceMjdTai,
                "n_det": 2,
                "sep_arcsec": sep,
                "gap_days": 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_default_strategy_is_the_fastest_one(cfg: PipelineConfig) -> None:
    from lenssn.partb.pittgoogle import STRATEGIES

    assert cfg.partb.pittgoogle.strategy == "pairs"
    assert STRATEGIES[0] == "pairs"


def test_unknown_strategy_is_an_error(cfg: PipelineConfig) -> None:
    with pytest.raises(PartBError, match="unknown Pitt-Google strategy"):
        partb.get_backend("pittgoogle").run(set_a(), config=cfg, strategy="cones")


def test_fink_route_rejects_a_strategy(cfg: PipelineConfig) -> None:
    """A strategy is a Pitt-Google option; the Fink route rejects it."""
    with pytest.raises(PartBError, match="strateg"):
        partb.get_backend("fink").run(set_a(), config=cfg, strategy="pairs")


def test_run_dispatches_to_the_chosen_strategy(cfg: PipelineConfig) -> None:
    objects = set_a(3)
    companions = objects.copy()
    companions["diaObjectId"] = companions["diaObjectId"] + 100
    called: list[str] = []
    backend: Any = partb.get_backend("pittgoogle")
    stubs = {
        "fetch_pairs": lambda *a, **k: (as_pairs(objects, companions), {"pixels": 9}),
        "fetch_cone": lambda *a, **k: (
            as_detections(pd.concat([objects, companions])).assign(seta_id=1, sep_arcsec=3.0),
            {"pixels": 9},
        ),
        "fetch_pixels": lambda *a, **k: (
            as_detections(pd.concat([objects, companions])),
            {"pixels": 9},
        ),
    }

    def recording(name: str, stub: Any) -> Any:
        def wrapped(*a: Any, **k: Any) -> Any:
            called.append(name)
            return stub(*a, **k)

        return wrapped

    for strategy, name in (
        ("pairs", "fetch_pairs"),
        ("cone", "fetch_cone"),
        ("pixels", "fetch_pixels"),
    ):
        with pytest.MonkeyPatch.context() as mp:
            for stub_name, stub in stubs.items():
                mp.setattr(backend, stub_name, recording(stub_name, stub))
            result = backend.run(objects, config=cfg, strategy=strategy)
        assert called[-1] == name
        assert result.stats["strategy"] == strategy
        assert list(result.setb.columns) == associate.SETB_COLUMNS
        # every Set A object once; companions once
        assert set(result.setb["diaObjectId"]) >= set(objects["diaObjectId"])
        assert not result.setb["diaObjectId"].duplicated().any()


def test_all_strategies_read_all_covering_tables_in_one_query(cfg: PipelineConfig) -> None:
    """All covering tables are read in one query, each with its own date filter.

    A query per table would lose pairs whose two objects are in different tables.
    """
    from lenssn.partb.pittgoogle import build_sql

    tables = ["alerts_v10_0", "alerts_v11_0", "alerts_v11_1"]
    for strategy in ("pairs", "cone", "pixels"):
        for method in ("object", "alert"):
            sql = build_sql(strategy, method, tables, project="p", dataset="d")
            assert sql.upper().count("UNION ALL") == len(tables) - 1, (strategy, method)
            assert sql.count("kafkaPublishTimestamp >=") == len(tables), (strategy, method)
            assert "prvDiaSources" not in sql
            assert "SELECT *" not in sql.upper()
            for table in tables:
                assert f"`p.d.{table}`" in sql


def test_pairs_sql_applies_both_tests_with_the_shared_definitions(cfg: PipelineConfig) -> None:
    """The time test in SQL: Set A object's first alert minus companion's last."""
    from lenssn.partb.pittgoogle import PAIRS_ALERT_SQL, PAIRS_OBJECT_SQL

    for sql, gap in (
        (PAIRS_OBJECT_SQL, "GREATEST(0, a.first_mjd - b.last_det) <= @t_days"),
        (PAIRS_ALERT_SQL, "GREATEST(0, i.a_first - i.b_last) <= @t_days"),
    ):
        assert gap in sql
        assert "@radius_min_m" in sql, "the inner floor must be applied"
    # Method 1: the latest alert's object position, not an arbitrary one
    assert "ORDER BY midpointMjdTai DESC" in PAIRS_OBJECT_SQL and "rn = 1" in PAIRS_OBJECT_SQL
    # Method 2: the object's own detections against the companion's, at exactly x
    assert "ST_DWITHIN(o.a_det, c.det, @radius_m)" in PAIRS_ALERT_SQL
    assert "@radius_wide_m" in PAIRS_ALERT_SQL
    # Method 2: a companion's dates and count come from all its alerts, not only
    # from those inside the circle
    dates = PAIRS_ALERT_SQL.split("bint AS (")[1].split("pairs AS (")[0]
    assert "JOIN alerts USING (diaObjectId)" in dates and "DISTINCT" in dates


def test_fink_route_refuses_an_incomplete_search(cfg: PipelineConfig) -> None:
    """A failed position search would leave Set A objects without their companions."""
    from lenssn.partb.base import PartBUnavailableError

    class _Broker:
        name = "fink"

        def fetch_cones(self, centres, radius, **_):  # type: ignore[no-untyped-def]
            return {}, {"cones": len(centres), "failed": 1}

        def fetch_source_histories(self, ids, **_):  # type: ignore[no-untyped-def]
            return as_detections(set_a()).query("diaObjectId in @ids")

    with pytest.raises(PartBUnavailableError, match="incomplete"):
        partb.get_backend("fink").run(set_a(), config=cfg, broker=_Broker())


def test_pairs_strategy_keeps_a_companion_once_with_all_its_ties(cfg: PipelineConfig) -> None:
    """The same historical object tied to two Set A objects appears once in Set B."""
    objects = set_a(2)
    shared = pd.DataFrame(
        {
            "diaObjectId": [900, 900],
            "ra": [150.0005, 150.0005],
            "dec": [2.0005, 2.0005],
            "firstDiaSourceMjdTai": [61221.0, 61221.0],
            "lastDiaSourceMjdTai": [61229.0, 61229.0],
        }
    )
    backend: Any = partb.get_backend("pittgoogle")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            backend, "fetch_pairs", lambda *a, **k: (as_pairs(objects, shared), {"pixels": 9})
        )
        result = backend.run(objects, config=cfg, strategy="pairs")
    setb = result.setb
    assert len(setb) == 3 and not setb["diaObjectId"].duplicated().any()
    row = setb.set_index("diaObjectId").loc[900]
    assert row["set_tag"] == "X" and not row["in_set_a"] and row["n_companions"] == 2
    assert row["companion_ids"] == "1,2"
    assert set(setb.loc[setb["in_set_a"], "set_tag"]) == {"X"}
    assert result.stats["n_X"] == 3 and result.stats["n_Y"] == 0 and result.stats["n_set_b"] == 3


def test_set_a_objects_with_no_pair_are_tagged_y(cfg: PipelineConfig) -> None:
    objects = set_a(3)
    backend: Any = partb.get_backend("pittgoogle")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            backend,
            "fetch_pairs",
            lambda *a, **k: (
                pd.DataFrame(columns=as_pairs(objects, objects).columns),
                {"pixels": 9},
            ),
        )
        result = backend.run(objects, config=cfg, strategy="pairs")
    assert len(result.setb) == 3 and set(result.setb["set_tag"]) == {"Y"}
    assert result.stats == {**result.stats, "n_X": 0, "n_Y": 3, "n_set_b": 3}
    assert result.pairs.empty and len(result.groups) == 3


# --------------------------------------------------------------------------
# the Fink crossmatch route, and Fink's request limit
# --------------------------------------------------------------------------


def delivery(n: int = 3, *, with_objects: bool = False) -> pd.DataFrame:
    """What `finkctl transfer` delivers, flattened: one row per detection."""
    rows = []
    for i in range(1, n + 1):
        for k, mjd in enumerate((61220.0, 61230.0)):
            row = {
                "diaObjectId": i,
                "diaSourceId": i * 10 + k,
                "ra": 150.0 + 0.001 * i,
                "dec": 2.0,
                "midpointMjdTai": mjd,
                "band": "r",
            }
            if with_objects:
                row["object_ra"] = 150.0 + 0.001 * i
                row["object_dec"] = 2.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_the_cone_route_refuses_a_set_a_larger_than_fink_allows(cfg: PipelineConfig) -> None:
    """Fink asks for at most ~10,000 requests per run; above the limit the route refuses."""
    big = set_a(3)
    tuned = cfg.model_copy(
        update={
            "pool": cfg.pool.model_copy(
                update={"fink": cfg.pool.fink.model_copy(update={"max_requests_per_run": 2})}
            )
        }
    )
    with pytest.raises(PartBError, match="over the"):
        partb.get_backend("fink").run(big, config=tuned)


def test_the_limit_can_be_lifted_deliberately(cfg: PipelineConfig) -> None:
    tuned = cfg.model_copy(
        update={
            "pool": cfg.pool.model_copy(
                update={"fink": cfg.pool.fink.model_copy(update={"max_requests_per_run": 0})}
            )
        }
    )
    # 0 disables the limit, so the run passes the check and fails later, on the broker.
    with pytest.raises(PartBError, match=r"fetch_source_histories|Fink"):
        partb.get_backend("fink").run(set_a(2), config=tuned, broker=object())


def test_catalogue_is_written_with_the_radius_and_the_manual_step(
    cfg: PipelineConfig, tmp_path: Path
) -> None:
    from lenssn.partb.fink_xmatch import SUBMIT_URL, write_catalogue

    plan = write_catalogue(set_a(4), tmp_path / "cat.csv", config=cfg)
    written = pd.read_csv(tmp_path / "cat.csv")
    assert list(written.columns) == ["objectId", "ra", "dec"] and len(written) == 4
    # Method 2's radius: the crossmatch matches detections, the criterion
    # compares detections of two objects, so retrieval is x + the buffer.
    assert (
        plan["radius_arcsec"] == cfg.pair_search.radius_arcsec + cfg.associate.alert_buffer_arcsec
    )
    assert plan["submit_at"] == SUBMIT_URL and "finkctl" in plan["then"]


def test_catalogue_refuses_more_rows_than_fink_accepts(cfg: PipelineConfig, tmp_path: Path) -> None:
    from lenssn.partb.fink_xmatch import MAX_CATALOGUE_ROWS, write_catalogue

    too_big = set_a(2)
    too_big = pd.concat([too_big] * 2, ignore_index=True)
    too_big["diaObjectId"] = range(len(too_big))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("lenssn.partb.fink_xmatch.MAX_CATALOGUE_ROWS", 3)
        with pytest.raises(PartBError, match="at most"):
            write_catalogue(too_big, tmp_path / "c.csv", config=cfg)
    assert MAX_CATALOGUE_ROWS == 100_000


def test_crossmatch_route_needs_a_delivery(cfg: PipelineConfig) -> None:
    with pytest.raises(PartBError, match="needs a delivery"):
        partb.get_backend("fink_xmatch").run(set_a(2), config=cfg)


def test_method_1_refuses_a_delivery_with_no_object_positions(cfg: PipelineConfig) -> None:
    """Method 1 compares object positions; a delivery of detections alone is refused."""
    with pytest.raises(PartBError, match="diaObject"):
        partb.get_backend("fink_xmatch").run(set_a(3), config=cfg, delivery=delivery(3))


def test_crossmatch_route_produces_set_b_without_contacting_fink(cfg: PipelineConfig) -> None:
    tuned = cfg.model_copy(
        update={"associate": cfg.associate.model_copy(update={"spatial_method": "alert"})}
    )
    result = partb.get_backend("fink_xmatch").run(set_a(3), config=tuned, delivery=delivery(3))
    assert list(result.setb.columns) == associate.SETB_COLUMNS
    assert result.stats["requests_to_fink"] == 0
    assert result.stats["detections_delivered"] == 6
    assert set(result.setb["diaObjectId"]) >= {1, 2, 3}


def test_reading_a_delivery_flattens_the_nested_column(cfg: PipelineConfig, tmp_path: Path) -> None:
    """A delivery is Parquet with one nested `diaSource` column."""
    from lenssn.partb.fink_xmatch import read_delivery

    nested = pd.DataFrame({"diaSource": [row for row in delivery(2).to_dict("records")]})
    nested.to_parquet(tmp_path / "part-0.parquet")
    flat = read_delivery(tmp_path)
    assert len(flat) == 4 and {"diaObjectId", "ra", "midpointMjdTai"} <= set(flat.columns)


def test_reading_an_empty_directory_says_how_to_fill_it(tmp_path: Path) -> None:
    from lenssn.partb.base import PartBUnavailableError
    from lenssn.partb.fink_xmatch import read_delivery

    with pytest.raises(PartBUnavailableError, match="finkctl transfer"):
        read_delivery(tmp_path)


def test_set_a_takes_its_position_from_its_latest_alert_like_a_companion() -> None:
    from lenssn.partb.pittgoogle import _set_a_rows

    set_a = pd.DataFrame({"diaObjectId": [1, 2], "ra": [10.0, 20.0], "dec": [1.0, 2.0]})
    own = pd.DataFrame(
        {
            "diaObjectId": [1, 1],
            "diaSourceId": [11, 12],
            "midpointMjdTai": [61380.0, 61381.0],
            "object_ra": [10.0001, 10.0002],  # the later alert's object position wins
            "object_dec": [1.0001, 1.0002],
        }
    )
    rows = _set_a_rows(set_a, own).set_index("diaObjectId")
    assert (rows.loc[1, "ra"], rows.loc[1, "dec"]) == (10.0002, 1.0002)
    assert (rows.loc[2, "ra"], rows.loc[2, "dec"]) == (20.0, 2.0)  # no alert: Set A's own
    assert rows.loc[1, "firstDiaSourceMjdTai"] == 61380.0 and rows.loc[1, "nDiaSources"] == 2


def _spread_set_a(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    return pd.DataFrame(
        {
            "diaObjectId": np.arange(1, n + 1, dtype="int64"),
            "ra": rng.uniform(0, 360, n),
            "dec": rng.uniform(-60, 0, n),
            "firstDiaSourceMjdTai": 61360.0,
            "lastDiaSourceMjdTai": 61361.0,
        }
    )


def test_a_set_a_too_long_for_one_query_is_cut_and_nothing_is_lost(cfg: PipelineConfig) -> None:
    from lenssn.partb import pittgoogle as pg

    small = _spread_set_a(2000)
    assert pg.question_parts(small, cfg)[0] is small
    large = _spread_set_a(100_000)
    for ids_only, per in ((False, pg.BYTES_PER_OBJECT), (True, pg.BYTES_PER_OBJECT_ID)):
        parts = pg.question_parts(large, cfg, ids_only=ids_only)
        assert len(parts) > 1
        assert max(map(len, parts)) - min(map(len, parts)) <= 1
        ids = pd.concat(parts)["diaObjectId"]
        assert ids.is_unique and set(ids) == set(large["diaObjectId"])
        for part in parts:
            pixels = pg.search_pixels(part, cfg).size
            assert per * len(part) + pg.BYTES_PER_PIXEL * pixels <= pg.REQUEST_BYTES_MAX


def test_set_a_is_sent_with_every_digit() -> None:
    from lenssn.partb import pittgoogle as pg

    seta = _spread_set_a(50)
    seta["diaObjectId"] += 171313000000000000
    for line, row in zip(pg._set_a_lines(seta), seta.itertuples(index=False), strict=True):
        number, *values = line.split(",")
        assert int(number) == row.diaObjectId
        assert tuple(map(float, values)) == tuple(row)[1:]


@pytest.mark.parametrize("dry", [False, True])
def test_the_answers_of_the_parts_are_joined(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch, dry: bool
) -> None:
    from lenssn import bq
    from lenssn.partb import pittgoogle as pg

    windows = {"alerts_v11_2": ("2026-11-11", "2026-12-31")}
    monkeypatch.setattr(pg, "_DISCOVERED", {("pitt-alert-broker", "lsst"): windows})
    monkeypatch.setattr(pg, "discover_table_windows", lambda config, **k: windows)
    monkeypatch.setattr(pg, "REQUEST_BYTES_MAX", 60_000)
    asked: list[list[int]] = []

    def fake(sql: str, *, params: dict, dry_run_only: bool, **kwargs: object) -> pd.DataFrame:
        assert dry_run_only is dry
        ids = [int(line.split(",")[0]) for line in params["seta"]]
        asked.append(ids)
        frame = pd.DataFrame({"seta_id": ids, "sep_arcsec": 1.0})
        return frame.iloc[:0] if dry or 7 in ids else frame

    monkeypatch.setattr(bq, "run_query", fake)
    seta = _spread_set_a(500)
    frame, stats = pg.PittGooglePartB().fetch_pairs(
        seta, config=cfg, start_mjd=None, end_mjd=61370.0, dry_run_only=dry
    )
    assert stats["parts"] == len(asked) > 1
    assert sorted(i for ids in asked for i in ids) == list(range(1, 501))
    if not dry:
        without = next(ids for ids in asked if 7 in ids)
        assert set(frame["seta_id"]) == set(range(1, 501)) - set(without)
        assert stats["rows_returned"] == len(frame)
