"""Candidate sources: Lasair REST and Kafka, and the choice between them.

A stream that retains 7 days must refuse older data rather than return an
empty table. No broker is contacted and no token is used.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from lenssn import sources
from lenssn.config import PipelineConfig, load_config
from lenssn.sources import CANDIDATE_COLUMNS, SHERLOCK_COLUMNS, SourceCapabilities
from lenssn.sources.lasair_kafka import LasairKafkaSource
from lenssn.sources.lasair_rest import LasairRestSource


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


# --------------------------------------------------------------------------
# the contract
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["lasair_rest", "lasair_kafka"])
def test_registered_sources_satisfy_the_protocol(cfg: PipelineConfig, name: str) -> None:
    source = sources.get_source(cfg, name)
    assert isinstance(source, sources.AlertSource)
    assert source.name == name


def test_unknown_source_names_the_known_ones(cfg: PipelineConfig) -> None:
    with pytest.raises(sources.SourceError, match="unknown alert source"):
        sources.get_source(cfg, "carrier-pigeon")


def test_empty_candidates_carry_both_column_groups() -> None:
    empty = sources.empty_candidates()
    for column in CANDIDATE_COLUMNS + SHERLOCK_COLUMNS:
        assert column in empty.columns


def test_normalise_fills_absent_sherlock_columns_with_na() -> None:
    """A missing Sherlock column stays missing; it is not filled with a class."""
    frame = pd.DataFrame(
        {
            "diaObjectId": [1],
            "ra": [10.0],
            "dec": [-5.0],
            "firstDiaSourceMjdTai": [60000.0],
            "lastDiaSourceMjdTai": [60010.0],
            "nDiaSources": [3],
        }
    )
    out = sources.normalise(frame, source="t")
    assert out["sherlock_classification"].isna().all()


def test_normalise_names_the_source_on_schema_drift() -> None:
    with pytest.raises(sources.SourceError, match=r"'lasair_x'.*missing"):
        sources.normalise(pd.DataFrame({"diaObjectId": [1]}), source="lasair_x")


# --------------------------------------------------------------------------
# capabilities
# --------------------------------------------------------------------------


def test_rest_reaches_history_kafka_does_not(cfg: PipelineConfig) -> None:
    rest = sources.get_source(cfg, "lasair_rest").capabilities
    kafka = sources.get_source(cfg, "lasair_kafka").capabilities

    assert rest.historical_window and not rest.live_stream
    assert kafka.live_stream and not kafka.historical_window
    assert not rest.needs_consumer_process
    assert kafka.needs_consumer_process
    # REST returns at most this many rows per call.
    assert rest.max_rows_per_query == 10000
    assert kafka.max_rows_per_query is None


def test_kafka_cannot_reach_the_current_real_data(cfg: PipelineConfig) -> None:
    """Kafka retains about 7 days; REST reaches the whole archive."""
    kafka = sources.get_source(cfg, "lasair_kafka").capabilities
    rest = sources.get_source(cfg, "lasair_rest").capabilities
    assert kafka.can_reach(3)
    assert not kafka.can_reach(50)
    assert rest.can_reach(50)
    assert rest.can_reach(3650)


def test_can_reach_boundary_is_inclusive() -> None:
    caps = SourceCapabilities(historical_window=False, live_stream=True, retention_days=7)
    assert caps.can_reach(7.0)
    assert not caps.can_reach(7.1)


# --------------------------------------------------------------------------
# resolve(): the preferred source is used only if it can reach the window
# --------------------------------------------------------------------------


def test_resolve_prefers_the_configured_source(cfg: PipelineConfig) -> None:
    source, notes = sources.resolve(cfg, probe=False)
    assert source.name == cfg.alerts.source
    assert any("selected" in n for n in notes)


def test_resolve_skips_a_source_that_cannot_reach_the_window(cfg: PipelineConfig) -> None:
    """A 7-day topic asked for 50-day-old alerts is passed over, with a note."""
    source, notes = sources.resolve(cfg, prefer="lasair_kafka", days_ago=50, probe=False)
    assert source.name == "lasair_rest"
    assert any("cannot reach" in n for n in notes)


def test_resolve_allows_kafka_for_recent_data(cfg: PipelineConfig) -> None:
    source, _ = sources.resolve(cfg, prefer="lasair_kafka", days_ago=2, probe=False)
    assert source.name == "lasair_kafka"


def test_survey_never_raises(cfg: PipelineConfig) -> None:
    statuses = sources.survey(cfg)
    assert len(statuses) == len(sources.REGISTRY)


# --------------------------------------------------------------------------
# the REST query: thresholds come from config, not from literals
# --------------------------------------------------------------------------


def test_rest_conditions_use_the_configured_thresholds(cfg: PipelineConfig) -> None:
    conditions = LasairRestSource(cfg).build_conditions()
    veto = cfg.sherlock_filter
    assert f"ABS(objects.glat) > {veto.glat_abs_min}" in conditions
    assert f"objects.nDiaSources >= {veto.n_dia_sources_min}" in conditions
    for classification in veto.exclude_classifications:
        assert f"'{classification}'" in conditions


def test_rest_conditions_keep_unclassified_objects(cfg: PipelineConfig) -> None:
    """Objects with no class are kept; NOT IN alone would drop them."""
    conditions = LasairRestSource(cfg).build_conditions()
    assert "classification IS NULL OR" in conditions


def test_rest_window_bounds_first_detection_at_both_ends(cfg: PipelineConfig) -> None:
    """The window bounds the first detection at both ends, not the last detection."""
    conditions = LasairRestSource(cfg).build_conditions(start_mjd=60000.0, end_mjd=60100.0)
    assert "firstDiaSourceMjdTai >= 60000.0" in conditions
    assert "firstDiaSourceMjdTai <= 60100.0" in conditions
    assert "lastDiaSourceMjdTai" not in conditions, "the window must not touch last detection"


def test_config_window_applies_without_being_asked(cfg: PipelineConfig) -> None:
    """The default window is ``first_detection_within_days`` back from now."""
    source = LasairRestSource(cfg)
    start, end = source.default_window_mjd(now_mjd=61000.0)
    assert end == 61000.0
    assert start == 61000.0 - cfg.sherlock_filter.first_detection_within_days


def test_rest_status_without_a_token_is_actionable(
    cfg: PipelineConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lenssn.config as config_module

    # Close both routes to a token: the environment variable and the token file.
    monkeypatch.delenv("LASAIR_TOKEN", raising=False)
    monkeypatch.setenv("LASAIR_TOKEN_FILE", str(tmp_path / "absent.txt"))
    # get_secrets() is cached; clear it so the environment set above is read.
    config_module.get_secrets.cache_clear()
    try:
        status = LasairRestSource(cfg).status()
    finally:
        config_module.get_secrets.cache_clear()
    assert not status.available
    assert "LASAIR_TOKEN" in status.detail
    # The message says that REST, unlike Kafka, needs no saved filter.
    assert "saved filter" in status.detail


def test_rest_pagination_respects_the_row_budget(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paging through one result set stops at the configured number of calls."""
    source = LasairRestSource(cfg)
    limits = cfg.lasair.api_limits
    calls: list[int] = []

    class FakeClient:
        def query(
            self, selected: str, tables: str, conditions: str, limit: int, offset: int
        ) -> list[dict[str, object]]:
            calls.append(offset)
            return [
                {
                    "diaObjectId": offset + i,
                    "ra": 10.0,
                    "decl": -5.0,
                    "firstDiaSourceMjdTai": 60000.0,
                    "lastDiaSourceMjdTai": 60010.0,
                    "nDiaSources": 3,
                }
                for i in range(limit)
            ]

    monkeypatch.setattr(source, "_lasair", lambda: FakeClient())
    frame = source.fetch_candidates()
    # The total is bounded by the number of calls, not by max_rows_per_query:
    # Lasair's offset pages past 10,000 rows.
    expected = limits.notebook_call_hard_stop * limits.max_rows_per_call
    assert len(frame) == expected
    assert len(calls) == limits.notebook_call_hard_stop
    assert calls == [i * limits.max_rows_per_call for i in range(len(calls))]
    assert source.calls_used <= limits.max_calls_per_hour


def test_rest_stops_early_on_a_short_page(
    cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = LasairRestSource(cfg)
    calls: list[int] = []

    class FakeClient:
        def query(
            self, selected: str, tables: str, conditions: str, limit: int, offset: int
        ) -> list[dict[str, object]]:
            calls.append(offset)
            return [
                {
                    "diaObjectId": 1,
                    "ra": 10.0,
                    "decl": -5.0,
                    "firstDiaSourceMjdTai": 60000.0,
                    "lastDiaSourceMjdTai": 60010.0,
                    "nDiaSources": 3,
                }
            ]

    monkeypatch.setattr(source, "_lasair", lambda: FakeClient())
    frame = source.fetch_candidates()
    assert len(calls) == 1  # short page ends pagination
    assert len(frame) == 1


def test_rest_maps_decl_to_dec(cfg: PipelineConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    source = LasairRestSource(cfg)

    class FakeClient:
        def query(
            self, selected: str, tables: str, conditions: str, limit: int, offset: int
        ) -> list[dict[str, object]]:
            return [
                {
                    "diaObjectId": 7,
                    "ra": 10.0,
                    "decl": -5.5,
                    "firstDiaSourceMjdTai": 60000.0,
                    "lastDiaSourceMjdTai": 60010.0,
                    "nDiaSources": 3,
                    "classification": "SN",
                    "separationArcsec": 1.2,
                }
            ]

    monkeypatch.setattr(source, "_lasair", lambda: FakeClient())
    frame = source.fetch_candidates()
    assert frame["dec"].iloc[0] == pytest.approx(-5.5)
    assert frame["sherlock_classification"].iloc[0] == "SN"
    assert frame["host_sep_arcsec"].iloc[0] == pytest.approx(1.2)


# --------------------------------------------------------------------------
# Kafka: refuses what it cannot serve
# --------------------------------------------------------------------------


def test_kafka_refuses_out_of_retention_requests(cfg: PipelineConfig) -> None:
    """A request older than the retention raises instead of returning nothing."""
    from astropy.time import Time

    source = LasairKafkaSource(cfg)
    old = float(Time.now().mjd) - 60.0
    with pytest.raises(sources.SourceUnsupportedError, match="retains only"):
        source.fetch_candidates(start_mjd=old)


def test_kafka_status_explains_the_saved_filter_requirement(cfg: PipelineConfig) -> None:
    status = LasairKafkaSource(cfg).status()
    if not status.available and "topic" in status.detail:
        assert "SAVED FILTER" in status.detail or "saved filter" in status.detail
