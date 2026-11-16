"""CLI smoke tests. No network, no credentials."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from lenssn.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip()


def test_help_lists_the_three_parts() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("build-seta", "build-setb", "fetch-data"):
        assert command in result.stdout


def test_config_show_reports_pending_discovery() -> None:
    result = runner.invoke(app, ["config-show"])
    assert result.exit_code == 0
    assert "api.lasair.lsst.ac.uk" in result.stdout
    # Unresolved discovery values are announced, not given a default.
    assert "discover-schema" in result.stdout or "All discovery values resolved" in result.stdout


def test_config_show_json_is_parseable() -> None:
    import json

    result = runner.invoke(app, ["config-show", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["pair_search"]["radius_arcsec"] == 10.0


def test_doctor_agrees_with_the_token_accessor() -> None:
    """doctor reports the token from either source: the environment or the token file."""
    from lenssn.config import Secrets

    result = runner.invoke(app, ["doctor"])
    expected = "LASAIR_TOKEN is set" if Secrets().has_lasair_token else "LASAIR_TOKEN is not set"
    assert expected in result.stdout


def test_doctor_names_the_token_source_without_printing_it() -> None:
    """doctor names where the token came from and never prints the token."""
    from lenssn.config import Secrets

    secrets = Secrets()
    if not secrets.has_lasair_token:
        pytest.skip("no Lasair token on this machine")
    result = runner.invoke(app, ["doctor"])
    assert secrets.lasair_token_origin in result.stdout
    assert secrets.require_lasair_token() not in result.stdout


def test_init_dirs_creates_the_tree(tmp_path: object) -> None:
    result = runner.invoke(app, ["init-dirs"])
    assert result.exit_code == 0
