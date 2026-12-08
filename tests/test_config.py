"""Configuration validation: endpoints, search geometry, cost guard and secrets."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from lenssn.config import (
    DEFAULT_CONFIG_PATH,
    LasairConfig,
    MissingDiscoveryError,
    PipelineConfig,
    Secrets,
    load_config,
)


@pytest.fixture(scope="module")
def raw_yaml() -> dict[str, Any]:
    with DEFAULT_CONFIG_PATH.open(encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle)
    return data


@pytest.fixture
def raw(raw_yaml: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(raw_yaml)


def _build(raw: dict[str, Any]) -> PipelineConfig:
    return PipelineConfig.model_validate(raw)


# --------------------------------------------------------------------------
# the shipped config must be valid
# --------------------------------------------------------------------------


def test_shipped_config_loads() -> None:
    cfg = load_config()
    assert cfg.pair_search.radius_arcsec == 10.0
    assert cfg.pair_search.radius_arcsec_min == 0.0
    assert cfg.pair_search.time_gap_days_max == 100.0
    assert cfg.sherlock_filter.first_detection_within_days == 100


def test_paths_are_absolute_after_load() -> None:
    cfg = load_config()
    assert cfg.paths.data_root.is_absolute()
    assert cfg.bigquery.cost_guard.ledger_path.is_absolute()
    assert cfg.logging.run_log.is_absolute()


def test_spec_seeded_sherlock_values(raw: dict[str, Any]) -> None:
    """The shipped Sherlock filter values; a change here changes the selection."""
    sherlock = _build(raw).sherlock_filter
    assert sherlock.glat_abs_min == 5.0
    assert sherlock.n_dia_sources_min == 2
    assert sherlock.require_tns_null is True
    assert sherlock.exclude_classifications == ["VS", "CV", "BS", "AGN", "VARIABLE"]
    assert sherlock.host_sep_arcsec_min == 0.5
    assert sherlock.host_sep_arcsec_max == 10.0


# --------------------------------------------------------------------------
# the Lasair endpoint must be the LSST instance, not the ZTF one
# --------------------------------------------------------------------------


def _lasair(endpoint: str) -> LasairConfig:
    return LasairConfig.model_validate(
        {
            "api_endpoint": endpoint,
            "kafka": {
                "broker": "kafka.example:9092",
                "topic": None,
                "group_id": "g",
                "retention_days": 7,
                "poll_timeout_s": 10.0,
                "batch_size": 10,
            },
            "api_limits": {
                "max_calls_per_hour": 100,
                "max_rows_per_query": 10000,
                "max_rows_per_call": 1000,
                "notebook_call_hard_stop": 10,
            },
        }
    )


def test_ztf_endpoint_is_rejected() -> None:
    """The ZTF host is rejected although its name contains "lsst" (the shared domain)."""
    with pytest.raises(ValidationError, match="names the ZTF instance"):
        _lasair("https://lasair-ztf.lsst.ac.uk/api/")


def test_substring_lsst_alone_does_not_prove_the_right_instance() -> None:
    ztf_endpoint = "https://lasair-ztf.lsst.ac.uk/api/"
    assert "lsst" in ztf_endpoint.lower()  # and yet it is the wrong survey
    with pytest.raises(ValidationError):
        _lasair(ztf_endpoint)


def test_the_real_lsst_api_host_is_accepted() -> None:
    """``api.lasair.lsst.ac.uk`` is the LSST instance and must pass."""
    cfg = _lasair("https://api.lasair.lsst.ac.uk/api")
    assert cfg.api_endpoint.endswith("/api")


def test_endpoint_without_lsst_at_all_is_rejected() -> None:
    with pytest.raises(ValidationError, match="does not contain 'lsst'"):
        _lasair("https://example.org/api/")


def test_shipped_endpoint_is_the_lsst_instance() -> None:
    endpoint = load_config().lasair.api_endpoint.lower()
    assert "lsst" in endpoint
    assert "ztf" not in endpoint
    assert "api.lasair.lsst.ac.uk" in endpoint


def test_shipped_kafka_broker_is_the_lsst_one() -> None:
    """kafka.lsst.ac.uk serves ZTF despite its name; the LSST broker is pinned."""
    broker = load_config().lasair.kafka.broker
    assert broker == "lasair-lsst-kafka.lsst.ac.uk:9092"


# --------------------------------------------------------------------------
# the recency window must not be shorter than the companion time gap
# --------------------------------------------------------------------------


def test_recency_cut_shorter_than_companion_window_is_rejected(raw: dict[str, Any]) -> None:
    """A recency cut tighter than the companion window would remove companions."""
    raw["sherlock_filter"]["first_detection_within_days"] = 60
    with pytest.raises(ValidationError, match="shorter than"):
        _build(raw)


def test_recency_equal_to_companion_window_is_allowed(raw: dict[str, Any]) -> None:
    raw["sherlock_filter"]["first_detection_within_days"] = 100
    raw["pair_search"]["time_gap_days_max"] = 100.0
    assert _build(raw).sherlock_filter.first_detection_within_days == 100


# --------------------------------------------------------------------------
# HEALPix order: pixels must be larger than the search radius
# --------------------------------------------------------------------------


def test_healpix_order_19_is_rejected(raw: dict[str, Any]) -> None:
    """Order 19 pixels are ~0.4"; an 8-neighbour join no longer covers 10"."""
    raw["pair_search"]["healpix_order"] = 19
    raw["pair_search"]["healpix_nside"] = 2**19
    with pytest.raises(ValidationError, match="not comfortably larger"):
        _build(raw)


def test_healpix_nside_must_match_order(raw: dict[str, Any]) -> None:
    raw["pair_search"]["healpix_nside"] = 1024  # order 9 is nside 512
    with pytest.raises(ValidationError, match="not 2\\*\\*healpix_order"):
        _build(raw)


def test_shipped_healpix_is_order_9(raw: dict[str, Any]) -> None:
    pair = _build(raw).pair_search
    assert pair.healpix_order == 9
    assert pair.healpix_nside == 512
    assert pair.healpix_nest is True


# --------------------------------------------------------------------------
# ordering / sanity constraints
# --------------------------------------------------------------------------


def test_radius_min_must_be_below_radius(raw: dict[str, Any]) -> None:
    raw["pair_search"]["radius_arcsec_min"] = 20.0
    with pytest.raises(ValidationError, match="must be below radius_arcsec"):
        _build(raw)


def test_monthly_budget_below_single_query_cap_is_rejected(raw: dict[str, Any]) -> None:
    raw["bigquery"]["cost_guard"]["monthly_budget_gb"] = 1.0
    raw["bigquery"]["cost_guard"]["max_gb_scanned"] = 5.0
    with pytest.raises(ValidationError, match="no single query could ever run"):
        _build(raw)


def test_host_separation_window_must_be_ordered(raw: dict[str, Any]) -> None:
    raw["sherlock_filter"]["host_sep_arcsec_min"] = 20.0
    with pytest.raises(ValidationError, match="must be below"):
        _build(raw)


def test_unknown_key_is_rejected(raw: dict[str, Any]) -> None:
    """A misspelt key in the YAML is an error, not an ignored setting."""
    raw["pair_search"]["radius_arcsecs"] = 5.0  # misspelt on purpose
    with pytest.raises(ValidationError):
        _build(raw)


# --------------------------------------------------------------------------
# discovery values are absent, not guessed
# --------------------------------------------------------------------------


def test_missing_table_raises_with_instructions() -> None:
    cfg = load_config()
    if cfg.bigquery.table_fqn or cfg.bigquery.table:
        pytest.skip("schema discovery has already run")
    with pytest.raises(MissingDiscoveryError, match="discover-schema"):
        cfg.bigquery.require_table_fqn()


def test_missing_kafka_topic_raises_with_instructions() -> None:
    cfg = load_config()
    if cfg.lasair.kafka.topic:
        pytest.skip("topic discovery has already run")
    with pytest.raises(MissingDiscoveryError, match="discover-topics"):
        cfg.lasair.kafka.require_topic()


# --------------------------------------------------------------------------
# secrets never leak
# --------------------------------------------------------------------------


def test_token_is_not_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LASAIR_TOKEN", "not-a-real-token-abcdef0123456789")
    secrets = Secrets(_env_file=None)  # type: ignore[call-arg]
    assert "abcdef0123456789" not in repr(secrets)
    assert "abcdef0123456789" not in str(secrets.lasair_token)
    assert secrets.require_lasair_token() == "not-a-real-token-abcdef0123456789"


def test_missing_token_message_is_actionable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With neither the env var nor a token file, the error names both routes."""
    monkeypatch.delenv("LASAIR_TOKEN", raising=False)
    monkeypatch.setenv("LASAIR_TOKEN_FILE", str(tmp_path / "absent.txt"))
    secrets = Secrets(_env_file=None)  # type: ignore[call-arg]
    assert not secrets.has_lasair_token  # a missing file is not a token
    with pytest.raises(RuntimeError, match="No Lasair token"):
        secrets.require_lasair_token()


def test_config_dump_contains_no_secret_fields() -> None:
    """The configuration dump carries no token or credential field."""
    dumped = load_config().model_dump(mode="json")
    flat = str(dumped).lower()
    assert "token" not in flat
    assert "credential" not in flat


def test_missing_yaml_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


# --------------------------------------------------------------------------
# token file
# --------------------------------------------------------------------------

# 40 hex characters, not a real token; assembled so that secret scanners do not flag it.
FAKE_TOKEN = "0123456789abcdef" * 2 + "01234567"


def test_reads_a_bare_token_on_its_own_line(tmp_path: Path) -> None:
    from lenssn.config import read_token_file

    path = tmp_path / "t.txt"
    path.write_text(f"{FAKE_TOKEN}\n", encoding="utf-8")
    assert read_token_file(path) == FAKE_TOKEN


def test_reads_the_lasair_web_ui_profile_block(tmp_path: Path) -> None:
    """A profile block: name, username, email, 'API Token', then the token."""
    from lenssn.config import read_token_file

    path = tmp_path / "lasair_api.txt"
    path.write_text(
        f"Some Name\nsomeuser\nsomeone@example.org\n\nAPI Token\n\n{FAKE_TOKEN}\n",
        encoding="utf-8",
    )
    assert read_token_file(path) == FAKE_TOKEN


@pytest.mark.parametrize(
    "content",
    [
        f"LASAIR_TOKEN={FAKE_TOKEN}\n",
        f"token: {FAKE_TOKEN}\n",
        f'API_TOKEN = "{FAKE_TOKEN}"\n',
        f"# a comment\n\nLASAIR_TOKEN={FAKE_TOKEN}\n",
    ],
)
def test_reads_key_value_forms(tmp_path: Path, content: str) -> None:
    from lenssn.config import read_token_file

    path = tmp_path / "t.txt"
    path.write_text(content, encoding="utf-8")
    assert read_token_file(path) == FAKE_TOKEN


def test_missing_token_file_is_a_clear_error(tmp_path: Path) -> None:
    from lenssn.config import read_token_file

    with pytest.raises(RuntimeError, match="not found"):
        read_token_file(tmp_path / "absent.txt")


def test_unparseable_file_does_not_echo_its_contents(tmp_path: Path) -> None:
    """The error for an unreadable file describes it without quoting it."""
    from lenssn.config import read_token_file

    path = tmp_path / "t.txt"
    path.write_text("some secret-ish text\nand another line\n", encoding="utf-8")
    with pytest.raises(RuntimeError) as excinfo:
        read_token_file(path)
    message = str(excinfo.value)
    assert "2 non-empty line" in message
    assert "secret-ish" not in message  # contents must not leak


def test_loose_permissions_warn_but_do_not_refuse(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A token file readable by others gives a warning, not a refusal."""
    import os

    from lenssn.config import read_token_file

    path = tmp_path / "t.txt"
    path.write_text(f"{FAKE_TOKEN}\n", encoding="utf-8")
    os.chmod(path, 0o644)
    with caplog.at_level("WARNING"):
        assert read_token_file(path) == FAKE_TOKEN
    assert "0600" in caplog.text


def test_env_var_wins_over_the_token_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lenssn.config import Secrets

    path = tmp_path / "t.txt"
    path.write_text(f"{FAKE_TOKEN}\n", encoding="utf-8")
    monkeypatch.setenv("LASAIR_TOKEN", "from-the-environment")
    monkeypatch.setenv("LASAIR_TOKEN_FILE", str(path))
    secrets = Secrets()
    assert secrets.require_lasair_token() == "from-the-environment"
    assert "environment" in secrets.lasair_token_origin


def test_token_file_used_when_env_var_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lenssn.config import Secrets

    path = tmp_path / "t.txt"
    path.write_text(f"{FAKE_TOKEN}\n", encoding="utf-8")
    monkeypatch.delenv("LASAIR_TOKEN", raising=False)
    monkeypatch.setenv("LASAIR_TOKEN_FILE", str(path))
    secrets = Secrets(_env_file=None)  # type: ignore[call-arg]
    assert secrets.require_lasair_token() == FAKE_TOKEN
    assert str(path) in secrets.lasair_token_origin


def test_token_origin_is_a_path_never_a_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """lasair_token_origin names where the token came from, never the token."""
    from lenssn.config import Secrets

    path = tmp_path / "t.txt"
    path.write_text(f"{FAKE_TOKEN}\n", encoding="utf-8")
    monkeypatch.delenv("LASAIR_TOKEN", raising=False)
    monkeypatch.setenv("LASAIR_TOKEN_FILE", str(path))
    assert FAKE_TOKEN not in Secrets(_env_file=None).lasair_token_origin  # type: ignore[call-arg]


def test_has_lasair_token_does_not_read_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checking that a token is available does not read the file."""
    from lenssn.config import Secrets

    path = tmp_path / "t.txt"
    path.write_text(f"{FAKE_TOKEN}\n", encoding="utf-8")
    monkeypatch.delenv("LASAIR_TOKEN", raising=False)
    monkeypatch.setenv("LASAIR_TOKEN_FILE", str(path))
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: pytest.fail("file was read"))
    assert Secrets(_env_file=None).has_lasair_token is True  # type: ignore[call-arg]
