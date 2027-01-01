"""The pluggable companion-pool layer.

Checked here: the contract every provider satisfies, and the fall-back from
one provider to the next. All offline; Fink's answers are canned payloads in
the format of its API.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from lenssn import pools
from lenssn.config import PipelineConfig, load_config
from lenssn.pools import (
    POOL_COLUMNS,
    CutoutSet,
    PoolCapabilities,
    PoolStatus,
    PoolUnavailableError,
    PoolUnsupportedError,
)
from lenssn.pools.fink import FinkPool
from lenssn.pools.pittgoogle import PittGooglePool


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


# --------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------


class FakePool:
    """A minimal conforming provider, for testing the layer itself."""

    def __init__(
        self,
        name: str = "fake",
        *,
        available: bool = True,
        real: bool = True,
        rows: int = 3,
    ) -> None:
        self.name = name
        self.capabilities = PoolCapabilities(
            bulk_window=True, cone=True, cutouts=True, has_real_data=real
        )
        self._available = available
        self._rows = rows
        self.cone_calls: list[tuple[float, float, float]] = []

    def status(self) -> PoolStatus:
        return PoolStatus(self.name, self._available, "fake provider")

    def _frame(self) -> pd.DataFrame:
        n = self._rows
        return pd.DataFrame(
            {
                "diaObjectId": np.arange(1, n + 1, dtype="int64"),
                "ra": np.linspace(10.0, 10.001, n),
                "dec": np.linspace(-5.0, -5.001, n),
                "firstDiaSourceMjdTai": np.full(n, 60000.0),
                "lastDiaSourceMjdTai": np.full(n, 60010.0),
                "nDiaSources": np.full(n, 4, dtype="int64"),
            }
        )

    def fetch_cone(
        self, ra: float, dec: float, radius_arcsec: float, *, limit: int | None = None
    ) -> pd.DataFrame:
        self.cone_calls.append((ra, dec, radius_arcsec))
        return self._frame()

    def fetch_window(self, **_: Any) -> pd.DataFrame:
        return self._frame()

    def fetch_cutouts(self, dia_source_id: int) -> CutoutSet:
        plane = np.zeros((30, 30))
        return CutoutSet(dia_source_id, plane, plane, plane, source=self.name)


# --------------------------------------------------------------------------
# the contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["fink", "pittgoogle"])
def test_registered_providers_satisfy_the_protocol(cfg: PipelineConfig, provider: str) -> None:
    """A provider is constructed without network or credentials."""
    source = pools.get_pool(cfg, provider)
    assert isinstance(source, pools.PoolSource)
    assert source.name == provider
    for method in ("status", "fetch_cone", "fetch_window", "fetch_cutouts"):
        assert callable(getattr(source, method))


def test_unknown_provider_names_the_known_ones(cfg: PipelineConfig) -> None:
    with pytest.raises(pools.PoolError, match="unknown pool provider"):
        pools.get_pool(cfg, "definitely-not-a-broker")


def test_empty_pool_has_the_contract_columns() -> None:
    empty = pools.empty_pool()
    assert list(empty.columns) == POOL_COLUMNS
    assert empty.empty
    assert empty["diaObjectId"].dtype == "int64"


def test_normalise_accepts_a_valid_frame() -> None:
    out = pools.normalise(FakePool()._frame(), source="t")
    assert list(out.columns) == POOL_COLUMNS
    assert len(out) == 3


def test_normalise_names_the_provider_when_columns_are_missing() -> None:
    """A missing column is reported with the provider's name."""
    bad = pd.DataFrame({"diaObjectId": [1], "ra": [1.0]})
    with pytest.raises(pools.PoolError, match=r"'brokerX'.*missing"):
        pools.normalise(bad, source="brokerX")


def test_normalise_drops_rows_without_position_or_interval() -> None:
    """Rows with a NaN position or date are dropped before the pair search."""
    frame = FakePool()._frame()
    frame.loc[0, "ra"] = np.nan
    frame.loc[1, "lastDiaSourceMjdTai"] = np.nan
    assert len(pools.normalise(frame, source="t")) == 1


def test_normalise_deduplicates_object_ids() -> None:
    frame = pd.concat([FakePool()._frame(), FakePool()._frame()], ignore_index=True)
    assert len(pools.normalise(frame, source="t")) == 3


# --------------------------------------------------------------------------
# capabilities
# --------------------------------------------------------------------------


def test_capabilities_reflect_what_was_measured(cfg: PipelineConfig) -> None:
    """The declared capabilities match what each broker offers."""
    fink = pools.get_pool(cfg, "fink").capabilities
    assert fink.cone and fink.cutouts
    assert not fink.bulk_window  # cone-search API, no whole-sky window
    assert fink.has_real_data
    assert fink.max_cone_radius_arcsec == 18000.0  # Fink's limit of 5 degrees
    assert not fink.metered

    pg = pools.get_pool(cfg, "pittgoogle").capabilities
    assert pg.bulk_window and pg.cone and pg.cutouts
    assert pg.metered  # bytes scanned are billed
    # The real alerts are in pitt-alert-broker.lsst; ardent-cycling-243415 is synthetic.
    assert pg.has_real_data


def test_per_candidate_loop_is_allowed_only_when_the_call_budget_allows() -> None:
    """One cone per candidate is safe only where no hourly call limit applies."""
    lasair_like = PoolCapabilities(bulk_window=False, cone=True, max_calls_per_hour=100)
    fink_like = PoolCapabilities(bulk_window=False, cone=True, max_calls_per_hour=None)
    assert not lasair_like.safe_for_per_candidate_loop
    assert fink_like.safe_for_per_candidate_loop


# --------------------------------------------------------------------------
# fall-back between providers
# --------------------------------------------------------------------------


def test_resolve_prefers_the_configured_provider(cfg: PipelineConfig) -> None:
    source, notes = pools.resolve(cfg, probe=False)
    assert source.name == cfg.pool.provider
    assert any("selected" in n for n in notes)


def test_resolve_skips_providers_without_real_data(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider with simulated alerts only is skipped when real data is required."""
    monkeypatch.setattr(
        pools,
        "get_pool",
        lambda c, n=None, **k: FakePool(n or "x", real=(n == "fink")),
    )
    source, notes = pools.resolve(cfg, prefer="pittgoogle", require_real_data=True)
    assert source.name == "fink"
    assert any("skipped, carries no real survey data" in n for n in notes)


def test_resolve_can_allow_simulated_data_deliberately(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pools, "get_pool", lambda c, n=None, **k: FakePool(n or "x", real=False))
    source, _ = pools.resolve(cfg, prefer="pittgoogle", require_real_data=False)
    assert source.name == "pittgoogle"


def test_resolve_falls_through_to_the_next_provider(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pools,
        "get_pool",
        lambda c, n=None, **k: FakePool(n or "x", available=(n != "fink")),
    )
    source, notes = pools.resolve(cfg, prefer="fink", require_real_data=False)
    assert source.name == "pittgoogle"
    assert any("unavailable" in n for n in notes)


def test_resolve_records_every_attempt(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every provider tried is noted, since two brokers do not return identical data."""
    monkeypatch.setattr(
        pools,
        "get_pool",
        lambda c, n=None, **k: FakePool(n or "x", available=(n != "fink")),
    )
    _, notes = pools.resolve(cfg, prefer="fink", require_real_data=False)
    assert len(notes) >= 2
    assert notes[0].startswith("fink:")


def test_resolve_raises_with_the_full_trail_when_nothing_works(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pools, "get_pool", lambda c, n=None, **k: FakePool(n or "x", available=False)
    )
    with pytest.raises(PoolUnavailableError, match="no usable companion-pool provider"):
        pools.resolve(cfg, require_real_data=False)


def test_survey_never_raises(cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider that raises is reported as unavailable; the others are still listed."""

    def explode(config: Any, name: str | None = None, **kwargs: Any) -> Any:
        if name == "fink":
            raise RuntimeError("boom")
        return FakePool(name or "x")

    monkeypatch.setattr(pools, "get_pool", explode)
    statuses = pools.survey(cfg)
    assert len(statuses) == len(pools.REGISTRY)
    assert any(not s.available for s in statuses)


# --------------------------------------------------------------------------
# Fink: reshaping of its answers
# --------------------------------------------------------------------------

# An answer of /api/v1/conesearch in the ECDFS field. Fink prefixes its
# columns: r: = original Rubin fields, v: = values computed for the query.
LIVE_CONESEARCH = [
    {
        "r:diaObjectId": 313994143532581107,
        "r:ra": 53.1321088158,
        "r:dec": -28.0981317803,
        "r:midpointMjdTai": 61056.2038837765,
        "r:nDiaSources": 1,
        "v:separation_degree": 0.0026364388,
    },
    {
        "r:diaObjectId": 313994141790371893,
        "r:ra": 53.1277510643,
        "r:dec": -28.0896591249,
        "r:midpointMjdTai": 61056.1924386406,
        "r:nDiaSources": 1,
        "v:separation_degree": 0.0105294693,
    },
]


def test_fink_maps_its_namespaced_columns_to_lsst_names(cfg: PipelineConfig) -> None:
    out = FinkPool(cfg)._to_pool(LIVE_CONESEARCH)
    assert list(out.columns) == POOL_COLUMNS
    assert set(out["diaObjectId"]) == {313994143532581107, 313994141790371893}
    # Look up by id: the rows come back sorted by diaObjectId.
    by_id = out.set_index("diaObjectId")
    assert by_id.loc[313994143532581107, "ra"] == pytest.approx(53.1321088158)
    assert by_id.loc[313994141790371893, "dec"] == pytest.approx(-28.0896591249)


def test_fink_derives_the_activity_interval_from_epochs(cfg: PipelineConfig) -> None:
    """Fink's cone search does not serve first/lastDiaSourceMjdTai."""
    rows = [dict(LIVE_CONESEARCH[0]), dict(LIVE_CONESEARCH[0])]
    rows[1]["r:midpointMjdTai"] = 61080.0
    out = FinkPool(cfg)._to_pool(rows)
    assert len(out) == 1
    assert out["firstDiaSourceMjdTai"].iloc[0] == pytest.approx(61056.2038837765)
    assert out["lastDiaSourceMjdTai"].iloc[0] == pytest.approx(61080.0)


def test_fink_empty_conesearch_gives_an_empty_pool(cfg: PipelineConfig) -> None:
    assert FinkPool(cfg)._to_pool([]).empty


def test_fink_without_an_id_column_fails_loudly(cfg: PipelineConfig) -> None:
    """An answer with classifier columns only, and no object id, is an error."""
    with pytest.raises(PoolUnavailableError, match="no object-id column"):
        FinkPool(cfg)._to_pool([{"f:clf_cats_class": -1, "f:is_sso": False}])


def test_fink_refuses_whole_sky_windows(cfg: PipelineConfig) -> None:
    """A whole-sky window is refused, not emulated by a loop of cone searches."""
    with pytest.raises(PoolUnsupportedError, match="cone-search service"):
        FinkPool(cfg).fetch_window(start_mjd=60000, end_mjd=61000)


def test_fink_caches_repeated_cones(cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated cone search is answered from memory, without a second request."""
    pool = FinkPool(cfg)
    calls = {"n": 0}

    def fake_post(path: str, payload: dict[str, Any]) -> Any:
        calls["n"] += 1
        return LIVE_CONESEARCH

    monkeypatch.setattr(pool, "_post", fake_post)
    pool.fetch_cone(53.13, -28.10, 10.0)
    pool.fetch_cone(53.13, -28.10, 10.0)
    assert calls["n"] == 1


def test_fink_requests_identity_columns_explicitly(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `columns`, Fink returns classifier fields only."""
    pool = FinkPool(cfg)
    seen: dict[str, Any] = {}

    def fake_post(path: str, payload: dict[str, Any]) -> Any:
        seen.update(payload)
        return LIVE_CONESEARCH

    monkeypatch.setattr(pool, "_post", fake_post)
    pool.fetch_cone(1.0, 2.0, 10.0)
    assert "r:diaObjectId" in seen["columns"]
    assert "r:ra" in seen["columns"]


def test_fink_cutouts_shape_and_missing_planes(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing plane is None, not an image of zeros."""
    pool = FinkPool(cfg)

    seen: list[dict[str, Any]] = []

    def fake_post(path: str, payload: dict[str, Any]) -> Any:
        seen.append(payload)
        # One call brings all three planes (kind=All); here the template is absent.
        return {
            "b:cutoutScience": [[1.0, 2.0], [3.0, 4.0]],
            "b:cutoutDifference": [[1.0, 2.0], [3.0, 4.0]],
        }

    monkeypatch.setattr(pool, "_post", fake_post)
    cut = pool.fetch_cutouts(123)
    assert len(seen) == 1 and seen[0]["kind"] == "All", "one call per detection, not one per plane"
    assert cut.science.shape == (2, 2)
    assert cut.template is None
    assert cut.difference.shape == (2, 2)
    assert not cut.complete
    assert cut.source == "fink"


# --------------------------------------------------------------------------
# Fink: alert histories in batches, and rebuilding of intervals
# --------------------------------------------------------------------------


def _history_rows(object_id: int, mjds: list[float]) -> list[dict[str, Any]]:
    """Per-detection rows as /api/v1/sources returns them."""
    return [
        {
            "r:diaObjectId": object_id,
            "r:diaSourceId": object_id + i,
            "r:midpointMjdTai": mjd,
            "r:ra": 53.13,
            "r:dec": -28.10,
            "r:band": "r",
        }
        for i, mjd in enumerate(mjds)
    ]


def test_source_histories_batch_at_the_chunk_size(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long id list is sent in chunks, which keeps each request short."""
    pool = FinkPool(cfg)
    chunks: list[int] = []

    def fake_post(path: str, payload: dict[str, Any]) -> Any:
        assert path == "/api/v1/sources"
        ids = payload["diaObjectId"].split(",")
        chunks.append(len(ids))
        return [row for i in ids for row in _history_rows(int(i), [60000.0])]

    monkeypatch.setattr(pool, "_post", fake_post)
    history = pool.fetch_source_histories(list(range(1, 2678)), chunk_size=1000)

    assert chunks == [1000, 1000, 677]
    assert len(history) == 2677
    assert history["diaObjectId"].nunique() == 2677


def test_source_histories_request_the_detection_columns(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = FinkPool(cfg)
    seen: dict[str, Any] = {}
    monkeypatch.setattr(pool, "_post", lambda p, d: seen.update(d) or _history_rows(1, [60000.0]))
    pool.fetch_source_histories([1])
    for column in ("r:diaObjectId", "r:diaSourceId", "r:midpointMjdTai", "r:band"):
        assert column in seen["columns"]


def test_source_histories_on_empty_input_makes_no_call(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = FinkPool(cfg)
    monkeypatch.setattr(pool, "_post", lambda p, d: pytest.fail("should not be called"))
    assert pool.fetch_source_histories([]).empty


def test_a_failed_chunk_is_asked_again(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server fault is tried again, so no object is left without its alerts."""
    monkeypatch.setattr("lenssn.pools.fink.RETRY_BACKOFF_S", 0.0)
    pool = FinkPool(cfg)
    calls = {"n": 0}

    def flaky(path: str, payload: dict[str, Any]) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise PoolUnavailableError("chunk exploded")
        ids = payload["diaObjectId"].split(",")
        return [row for i in ids for row in _history_rows(int(i), [60000.0])]

    monkeypatch.setattr(pool, "_post", flaky)
    history = pool.fetch_source_histories([1, 2, 3, 4], chunk_size=2)
    assert calls["n"] == 3
    assert set(history["diaObjectId"]) == {1, 2, 3, 4}


@pytest.mark.parametrize("status", [502, 400])
def test_a_chunk_that_keeps_failing_is_an_error(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """A list without a chunk would look like objects without alerts."""
    monkeypatch.setattr("lenssn.pools.fink.RETRY_BACKOFF_S", 0.0)
    pool = FinkPool(cfg)

    def broken(path: str, payload: dict[str, Any]) -> Any:
        raise PoolUnavailableError(f"HTTP {status}", status=status)

    monkeypatch.setattr(pool, "_post", broken)
    with pytest.raises(PoolUnavailableError):
        pool.fetch_source_histories([1, 2, 3], chunk_size=2)


def test_the_cone_search_sends_no_date(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fink's date filter acts on the latest alert: with T2 as the upper date every
    object seen again after T2 would be lost."""
    pool = FinkPool(cfg)
    sent: list[dict[str, Any]] = []

    def post(path: str, payload: dict[str, Any]) -> list[Any]:
        sent.append(payload)
        return []

    monkeypatch.setattr(pool, "_post", post)
    pool.fetch_cones([(1, 10.0, -5.0)], 10.0, stop_mjds={1: 61000.0})
    assert len(sent) == 1
    assert not {"stopdate", "startdate"} & set(sent[0])


def test_failed_cones_are_asked_once_more_at_the_end(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lenssn.pools.base import empty_pool

    pool = FinkPool(cfg)
    asked: list[float] = []

    def cone(ra: float, dec: float, radius: float, **_: Any) -> Any:
        asked.append(ra)
        if ra == 3.0 or (ra == 2.0 and asked.count(2.0) == 1):
            raise PoolUnavailableError("HTTP 502", status=502)
        return empty_pool()

    monkeypatch.setattr(pool, "fetch_cone", cone)
    centres = [(1, 1.0, 0.0), (2, 2.0, 0.0), (3, 3.0, 0.0)]
    frames, stats = pool.fetch_cones(centres, 10.0)
    assert set(frames) == {1, 2}
    assert (stats["cones"], stats["failed"]) == (3, 1)
    assert sorted(asked) == [1.0, 2.0, 2.0, 3.0, 3.0]


def test_rebuild_intervals_recovers_the_true_activity_span(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cone search gives one epoch per object; /api/v1/sources restores the full span."""
    pool_frame = pd.DataFrame(
        {
            "diaObjectId": [10, 20],
            "ra": [53.13, 53.14],
            "dec": [-28.10, -28.11],
            "firstDiaSourceMjdTai": [61088.0, 61088.0],  # single epoch
            "lastDiaSourceMjdTai": [61088.0, 61088.0],  # single epoch
            "nDiaSources": [1, 1],
        }
    )
    source = FinkPool(cfg)
    monkeypatch.setattr(
        source,
        "_post",
        lambda p, d: (
            _history_rows(10, [61041.2, 61060.0, 61088.1]) + _history_rows(20, [61070.0, 61075.0])
        ),
    )
    out = source.rebuild_intervals(pool_frame)

    by_id = out.set_index("diaObjectId")
    assert by_id.loc[10, "firstDiaSourceMjdTai"] == pytest.approx(61041.2)
    assert by_id.loc[10, "lastDiaSourceMjdTai"] == pytest.approx(61088.1)
    assert by_id.loc[10, "nDiaSources"] == 3
    assert by_id.loc[20, "lastDiaSourceMjdTai"] - by_id.loc[20, "firstDiaSourceMjdTai"] == (
        pytest.approx(5.0)
    )


def test_rebuild_intervals_keeps_objects_with_no_history(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An object with no alert history is kept with its interval unchanged."""
    pool_frame = pd.DataFrame(
        {
            "diaObjectId": [10, 99],
            "ra": [53.13, 53.14],
            "dec": [-28.10, -28.11],
            "firstDiaSourceMjdTai": [61088.0, 61050.0],
            "lastDiaSourceMjdTai": [61088.0, 61050.0],
            "nDiaSources": [1, 1],
        }
    )
    source = FinkPool(cfg)
    monkeypatch.setattr(source, "_post", lambda p, d: _history_rows(10, [61041.2, 61088.1]))
    out = source.rebuild_intervals(pool_frame)

    assert len(out) == 2
    by_id = out.set_index("diaObjectId")
    assert by_id.loc[10, "firstDiaSourceMjdTai"] == pytest.approx(61041.2)  # corrected
    assert by_id.loc[99, "firstDiaSourceMjdTai"] == pytest.approx(61050.0)  # untouched
    assert by_id.loc[99, "nDiaSources"] == 1


def test_rebuild_intervals_survives_an_empty_history(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool_frame = pd.DataFrame(
        {
            "diaObjectId": [10],
            "ra": [53.13],
            "dec": [-28.10],
            "firstDiaSourceMjdTai": [61088.0],
            "lastDiaSourceMjdTai": [61088.0],
            "nDiaSources": [1],
        }
    )
    source = FinkPool(cfg)
    monkeypatch.setattr(source, "_post", lambda p, d: [])
    out = source.rebuild_intervals(pool_frame)
    assert len(out) == 1
    assert out["firstDiaSourceMjdTai"].iloc[0] == pytest.approx(61088.0)


def test_rebuild_intervals_on_an_empty_pool(cfg: PipelineConfig) -> None:
    assert FinkPool(cfg).rebuild_intervals(pools.empty_pool()).empty


def test_capabilities_declare_which_provider_needs_rebuilding(cfg: PipelineConfig) -> None:
    """The flag, not the provider's name, says whether intervals need rebuilding."""
    assert not pools.get_pool(cfg, "fink").capabilities.intervals_complete
    assert pools.get_pool(cfg, "pittgoogle").capabilities.intervals_complete


# --------------------------------------------------------------------------
# Pitt-Google, offline
# --------------------------------------------------------------------------


def test_pittgoogle_prefers_the_science_table(cfg: PipelineConfig) -> None:
    """The configured table is used: the real alerts are in `pitt-alert-broker`."""
    source = PittGooglePool(cfg)
    assert source.table_fqn == cfg.bigquery.science_table_fqn
    assert source.table_fqn.startswith("pitt-alert-broker."), (
        "ardent-cycling-243415 is the SYNTHETIC project; the real stream is pitt-alert-broker.lsst"
    )


def test_pittgoogle_cutouts_refuse_without_a_bucket(cfg: PipelineConfig) -> None:
    with pytest.raises(PoolUnsupportedError, match="named by schema version"):
        PittGooglePool(cfg).fetch_cutouts(123)


# --------------------------------------------------------------------------
# retrying: the broker's fault versus the broker having nothing
# --------------------------------------------------------------------------


def test_a_server_error_is_retried_and_a_missing_stamp_is_not(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 502 is transient and is retried; a 404 means Fink has no image and is not."""
    from lenssn.pools.base import PoolUnavailableError

    pool = FinkPool(cfg)
    monkeypatch.setattr("lenssn.pools.fink.time.sleep", lambda _s: None)

    calls: list[int] = []

    def flaky(path: str, payload: dict[str, Any]) -> Any:
        calls.append(1)
        if len(calls) < 3:
            raise PoolUnavailableError("Fink HTTP 502: busy", status=502)
        return {f"b:cutout{k}": [[1.0]] for k in ("Science", "Template", "Difference")}

    monkeypatch.setattr(pool, "_post", flaky)
    assert pool.fetch_cutouts(1).science is not None
    assert len(calls) == 3, "a 5xx must be retried"

    calls.clear()

    def absent(path: str, payload: dict[str, Any]) -> Any:
        calls.append(1)
        raise PoolUnavailableError("Fink HTTP 404: unknown", status=404)

    monkeypatch.setattr(pool, "_post", absent)
    with pytest.raises(PoolUnavailableError) as caught:
        pool.fetch_cutouts(2)
    assert len(calls) == 1, "a 4xx must NOT be retried"
    assert caught.value.status == 404 and not caught.value.transient


def test_retry_pauses_step_out_of_a_burst(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fink's 502s come in bursts of tens of seconds, so the pauses lengthen."""
    from lenssn.pools.base import PoolUnavailableError
    from lenssn.pools.fink import RETRY_BACKOFF_FACTOR, RETRY_BACKOFF_S

    slept: list[float] = []
    pool = FinkPool(cfg)
    monkeypatch.setattr("lenssn.pools.fink.time.sleep", slept.append)
    monkeypatch.setattr(
        pool, "_post", lambda p, q: (_ for _ in ()).throw(PoolUnavailableError("502", status=502))
    )
    with pytest.raises(PoolUnavailableError):
        pool.fetch_cutouts(3, retries=3)
    assert slept == [RETRY_BACKOFF_S, RETRY_BACKOFF_S * RETRY_BACKOFF_FACTOR]
    assert sum(slept) >= 8.0, "three attempts must span more than a few seconds"
