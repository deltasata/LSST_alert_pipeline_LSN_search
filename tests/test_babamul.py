"""Babamul: position searches, alerts, stamps, and the routes built on them.

Babamul is not contacted and no real token is used.
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from lenssn import bulk, partb, pools
from lenssn.config import PipelineConfig, load_config
from lenssn.pools.babamul import BabamulAuthError, BabamulPool
from lenssn.pools.base import PoolUnavailableError

REPO = Path(__file__).resolve().parents[1]
ARCSEC = 1 / 3600


@pytest.fixture
def cfg() -> PipelineConfig:
    config = load_config()
    config.pool.babamul.min_interval_s = 0.0
    config.pool.babamul.retry_pause_s = 0.0
    return config


class Reply:
    def __init__(self, status: int, body: Any = None) -> None:
        self.status_code, self._body = status, body
        self.text = json.dumps(body)

    def json(self) -> Any:
        return self._body


def stamp(value: float) -> str:
    buffer = io.BytesIO()
    fits.HDUList(
        [
            fits.PrimaryHDU(np.full((30, 30), value, dtype="float32")),
            fits.ImageHDU(np.ones((30, 30), dtype="float32"), name="UNCERT"),
            fits.ImageHDU(np.zeros((30, 30), dtype="int32"), name="MASKPLANE"),
            fits.ImageHDU(np.ones((41, 41), dtype="float32"), name="PSFIMAGE"),
        ]
    ).writeto(buffer)
    return base64.b64encode(buffer.getvalue()).decode()


def alert(object_id: int, source_id: int, mjd: float, ra: float, dec: float) -> dict[str, Any]:
    return {
        "candid": source_id,
        "objectId": str(object_id),
        "candidate": {
            "diaObjectId": object_id,
            "diaSourceId": source_id,
            "midpointMjdTai": mjd,
            "band": "r",
            "psfFlux": 100.0,
            "psfFluxErr": 1.0,
            "apFlux": 90.0,
            "apFluxErr": 2.0,
            "scienceFlux": 500.0,
            "scienceFluxErr": 3.0,
            "snr": 50.0,
            "ra": ra,
            "dec": dec,
        },
        "properties": {"rock": False, "star": True, "hosted": False},
    }


#: Two objects 3 arcsec apart, and one far away with nothing near it.
SKY = [
    alert(100, 1000, 61340.0, 10.0, 0.0),
    alert(100, 1001, 61350.0, 10.0, 0.0),
    alert(101, 1010, 61345.0, 10.0, 3 * ARCSEC),
    alert(101, 1011, 61355.0, 10.0, 3 * ARCSEC),
    alert(200, 2000, 61340.0, 50.0, 0.0),
    alert(200, 2001, 61350.0, 50.0, 0.0),
]


def near(ra: float, dec: float, a: dict[str, Any], radius: float) -> bool:
    c = a["candidate"]
    return bool(np.hypot((c["ra"] - ra) * np.cos(np.radians(dec)), c["dec"] - dec) * 3600 <= radius)


class FakeHttp:
    """Answers position searches from ``SKY`` and stamp requests for every
    alert except ``no_stamp``. Checks that the token is sent."""

    def __init__(self, no_stamp: set[int] | None = None, script: list[Reply] | None = None) -> None:
        self.headers: dict[str, str] = {}
        self.no_stamp = no_stamp or set()
        self.script = script or []
        self.calls: list[tuple[str, int]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> Reply:
        assert kwargs["headers"]["Authorization"] == "Bearer bbml_test"
        if self.script:
            return self.script.pop(0)
        if url.endswith("/profile"):
            return Reply(200, {"data": {"username": "someone"}})
        body = kwargs["json"]
        if url.endswith("/cutouts"):
            self.calls.append(("stamps", len(body["candids"])))
            return Reply(
                200,
                {
                    "data": {
                        "cutouts": [
                            {
                                "candid": c,
                                "cutoutScience": stamp(1.0),
                                "cutoutTemplate": stamp(2.0),
                                "cutoutDifference": stamp(float(c)),
                            }
                            for c in body["candids"]
                            if c not in self.no_stamp
                        ]
                    }
                },
            )
        kind = "objects" if "/objects/" in url else "alerts"
        self.calls.append((kind, len(body["coordinates"])))
        data: dict[str, list[dict[str, Any]]] = {}
        for key, (ra, dec) in body["coordinates"].items():
            hits = [a for a in SKY if near(ra, dec, a, body["radius_arcsec"])]
            if kind == "alerts":
                data[key] = hits
            else:  # one entry per object, at the position of its first alert
                first: dict[str, dict[str, Any]] = {}
                for a in sorted(hits, key=lambda a: a["candidate"]["midpointMjdTai"]):
                    first.setdefault(a["objectId"], a)
                data[key] = [
                    {
                        "objectId": o,
                        "survey": "LSST",
                        "ra": a["candidate"]["ra"],
                        "dec": a["candidate"]["dec"],
                    }
                    for o, a in first.items()
                ] + [{"objectId": "sso123", "survey": "LSST", "ra": ra, "dec": dec}]
        return Reply(200, {"data": data})


def pool(cfg: PipelineConfig, http: FakeHttp) -> BabamulPool:
    return BabamulPool(cfg, http=http, token="bbml_test")


SET_A = pd.DataFrame(
    {
        "diaObjectId": [100, 200],
        "ra": [10.0, 50.0],
        "dec": [0.0, 0.0],
        "firstDiaSourceMjdTai": [61340.0, 61340.0],
        "lastDiaSourceMjdTai": [61350.0, 61350.0],
        "nDiaSources": [2, 2],
    }
)


def test_searches_go_many_positions_per_request_and_drop_solar_system_entries(
    cfg: PipelineConfig,
) -> None:
    cfg.pool.babamul.positions_per_request = 2
    http = FakeHttp()
    frames, stats = pool(cfg, http).fetch_cones(
        [("a", 10.0, 0.0), ("b", 50.0, 0.0), ("c", 80.0, 0.0)], 10.0
    )
    assert http.calls == [("objects", 2), ("objects", 1)]
    assert stats == {"cones": 3, "failed": 0, "requests": 2}
    assert frames["a"]["diaObjectId"].tolist() == [100, 101], "the sso entry is dropped"
    assert frames["a"]["separation_arcsec"].round(3).tolist() == [0.0, 3.0]
    assert frames["a"]["firstDiaSourceMjdTai"].isna().all(), "no dates from the object search"
    assert frames["c"].empty


@pytest.mark.parametrize("method", ["object", "alert"])
def test_part_b_through_babamul(cfg: PipelineConfig, method: str) -> None:
    cfg.associate.spatial_method = method
    result = partb.get_backend("babamul").run(SET_A, config=cfg, broker=pool(cfg, FakeHttp()))
    by_id = result.setb.set_index("diaObjectId")
    assert set(by_id.index) == {100, 101, 200}
    assert by_id.loc[101, "set_tag"] == "X" and not by_id.loc[101, "in_set_a"]
    assert by_id.loc[200, "set_tag"] == "Y"
    # The companion's dates were rebuilt from its alerts.
    assert by_id.loc[101, "firstDiaSourceMjdTai"] == 61345.0
    assert by_id.loc[101, "lastDiaSourceMjdTai"] == 61355.0
    assert len(result.pairs) == 1
    assert result.pairs["separation_arcsec"].iloc[0] == pytest.approx(3.0, abs=1e-3)


def test_alerts_are_found_by_position_and_kept_by_id(cfg: PipelineConfig) -> None:
    # Object 101 lies inside the circle searched round 100; its alerts must
    # not be credited to 100.
    frame = bulk.lightcurves_babamul(SET_A, broker=pool(cfg, FakeHttp()))
    assert frame.groupby("diaObjectId").size().to_dict() == {100: 2, 200: 2}
    assert list(frame.columns)[: len(bulk.LIGHTCURVE_COLUMNS)] == bulk.LIGHTCURVE_COLUMNS
    assert frame["babamul_star"].all()


def test_histories_by_id_need_a_known_position(cfg: PipelineConfig) -> None:
    source = pool(cfg, FakeHttp())
    with pytest.raises(PoolUnavailableError, match="needs a position"):
        source.fetch_source_histories([100])
    source.remember_positions(SET_A)
    assert len(source.fetch_source_histories([100])) == 2


def test_stamps_come_a_hundred_at_a_time_with_their_extra_layers(
    cfg: PipelineConfig, tmp_path: Path
) -> None:
    det = pd.DataFrame(
        {
            "diaObjectId": 1000,
            "diaSourceId": range(5000, 5250),
            "midpointMjdTai": 61350.0,
            "band": "r",
        }
    )
    http = FakeHttp(no_stamp={5001})
    stats = bulk.stamps_babamul(
        det, broker=pool(cfg, http), out_dir=tmp_path, max_workers=1, progress=False
    )
    assert http.calls == [("stamps", 100), ("stamps", 100), ("stamps", 50)]
    assert (stats["written"], stats["failed"]) == (249, 1)
    assert stats["failure_reasons"] == {"Babamul has no image for this alert": 1}
    with np.load(bulk.stamp_path(tmp_path, 1000, 5000)) as z:
        assert z["difference"].shape == (30, 30) and float(z["difference"][0, 0]) == 5000.0
        assert {"science_uncertainty", "science_mask", "science_psf"} <= set(z.files)
        assert str(z["source"]) == "babamul"

    again = FakeHttp()
    second = bulk.stamps_babamul(
        det, broker=pool(cfg, again), out_dir=tmp_path, max_workers=1, progress=False
    )
    assert second["skipped"] == 249 and again.calls == [("stamps", 1)], "only the missing one"


def test_an_answer_above_the_size_limit_is_asked_in_halves(cfg: PipelineConfig) -> None:
    """Babamul refuses an answer above 256 MB (HTTP 400); nothing may be lost."""

    class Small(FakeHttp):
        def request(self, method: str, url: str, **kwargs: Any) -> Reply:
            if "cone-search" in url and len(kwargs["json"]["coordinates"]) > 1:
                self.calls.append(("refused", len(kwargs["json"]["coordinates"])))
                return Reply(400, {"message": "response would exceed 256 MB"})
            return super().request(method, url, **kwargs)

    whole = bulk.lightcurves_babamul(SET_A, broker=pool(cfg, FakeHttp()))
    http = Small()
    halved = bulk.lightcurves_babamul(SET_A, broker=pool(cfg, http))
    assert ("refused", 2) in http.calls
    pd.testing.assert_frame_equal(whole, halved)


def test_other_refusals_are_not_asked_again_in_halves(cfg: PipelineConfig) -> None:
    http = FakeHttp(script=[Reply(400, {"message": "bad radius"})])
    with pytest.raises(PoolUnavailableError, match="HTTP 400"):
        bulk.lightcurves_babamul(SET_A, broker=pool(cfg, http))
    assert http.calls == []


def test_the_cause_of_a_lost_connection_is_handed_on(cfg: PipelineConfig) -> None:
    class Gone(FakeHttp):
        def request(self, method: str, url: str, **kwargs: Any) -> Reply:
            raise TimeoutError("no answer")

    cfg.pool.babamul.retries = 0
    with pytest.raises(PoolUnavailableError) as caught:
        pool(cfg, Gone())._request("GET", "/profile")
    assert isinstance(caught.value.__cause__, TimeoutError)


def test_a_refused_token_stops_everything_and_says_what_to_do(
    cfg: PipelineConfig, tmp_path: Path
) -> None:
    with pytest.raises(BabamulAuthError, match="profile"):
        pool(cfg, FakeHttp(script=[Reply(401, {})])).fetch_cones([("a", 10.0, 0.0)], 10.0)

    det = pd.DataFrame(
        {"diaObjectId": 1, "diaSourceId": range(250), "midpointMjdTai": 61350.0, "band": "r"}
    )
    http = FakeHttp(script=[Reply(401, {})])
    stats = bulk.stamps_babamul(
        det, broker=pool(cfg, http), out_dir=tmp_path, max_workers=1, progress=False
    )
    assert stats["refused"] and stats["written"] == 0 and http.calls == []


def test_a_fault_is_retried_and_a_missing_token_is_named(cfg: PipelineConfig) -> None:
    http = FakeHttp(script=[Reply(502, {}), Reply(429, {})])
    assert pool(cfg, http).status().available

    class NoToken:
        babamul_api_token = None

    import lenssn.config as config_module

    original = config_module.get_secrets
    config_module.get_secrets = lambda: NoToken()  # type: ignore[assignment]
    try:
        status = BabamulPool(cfg, http=FakeHttp()).status()
    finally:
        config_module.get_secrets = original
    assert not status.available and "BABAMUL_API_TOKEN" in status.detail


def test_babamul_is_registered_and_is_no_default(cfg: PipelineConfig) -> None:
    assert "babamul" in pools.REGISTRY and "babamul" in partb.REGISTRY
    assert "babamul" in bulk.ROUTES and "babamul" in bulk.STAMP_ROUTES
    assert cfg.partb.backend == "pittgoogle" and cfg.partc.full_route == "lasair"


@pytest.mark.parametrize("other", ["fink", "fink_xmatch", "pittgoogle", "alerce"])
def test_the_babamul_route_stands_alone(other: str) -> None:
    code = (
        "import importlib, sys; importlib.import_module('lenssn.partb.babamul'); "
        f"sys.exit(1 if 'lenssn.partb.{other}' in sys.modules else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
