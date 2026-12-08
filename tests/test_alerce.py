"""ALeRCE: the query service, the stamp service, and the routes built on them.

ALeRCE is not contacted: the HTTP session is replaced by canned answers.
"""

from __future__ import annotations

import io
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
from lenssn.pools.alerce import AlercePool, AlerceRateLimitError, separation_arcsec
from lenssn.pools.base import PoolUnavailableError

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg() -> PipelineConfig:
    config = load_config()
    settings = config.pool.alerce
    settings.min_interval_s = 0.0
    settings.rate_limit_pause_s = 0.0
    settings.retry_pause_s = 0.0
    return config


class Reply:
    def __init__(self, status: int = 200, text: str = "", content: bytes | None = None) -> None:
        self.status_code = status
        self.text = text
        self.content = content if content is not None else text.encode()


def stamp_file(value: float) -> bytes:
    buffer = io.BytesIO()
    fits.HDUList(
        [
            fits.PrimaryHDU(np.full((30, 30), value, dtype="float32")),
            fits.ImageHDU(np.ones((30, 30), dtype="float32"), name="UNCERT"),
            fits.ImageHDU(np.zeros((30, 30), dtype="int32"), name="MASKPLANE"),
            fits.ImageHDU(np.ones((41, 41), dtype="float32"), name="PSFIMAGE"),
        ]
    ).writeto(buffer)
    return buffer.getvalue()


class FakeHttp:
    """Stands in for the HTTP session. ``answer(query_text) -> Reply`` for
    queries; stamps are served for every alert except ``no_stamp``."""

    def __init__(self, answer: Any = None, no_stamp: set[int] | None = None) -> None:
        self.headers: dict[str, str] = {}
        self.answer = answer or (lambda q: Reply(text=""))
        self.no_stamp = no_stamp or set()
        self.queries: list[str] = []
        self.uploads: list[bool] = []
        self.stamp_requests: list[dict[str, str]] = []
        self.script: list[Reply] = []  # replies to hand out first, in order

    def request(self, method: str, url: str, **kwargs: Any) -> Reply:
        if self.script:
            return self.script.pop(0)
        if url.endswith("/sync"):
            self.queries.append(kwargs["data"]["QUERY"])
            self.uploads.append(kwargs.get("files") is not None)
            return self.answer(kwargs["data"]["QUERY"])
        params = kwargs["params"]
        self.stamp_requests.append(params)
        if int(params["measurement_id"]) in self.no_stamp:
            return Reply(404, "not found")
        return Reply(content=stamp_file(float(params["measurement_id"])))


def pool(cfg: PipelineConfig, http: FakeHttp) -> AlercePool:
    return AlercePool(cfg, http=http)


# ---------------------------------------------------------------------------
# the query service
# ---------------------------------------------------------------------------


def test_an_object_list_goes_up_with_the_query_and_names_come_back_ours(
    cfg: PipelineConfig,
) -> None:
    # The service answers in lower case; band numbers come from its own table.
    def answer(query: str) -> Reply:
        if "alerce_tap.band" in query:
            return Reply(text="band,band_name\n1,g\n3,i\n")
        return Reply(
            text="diaobjectid,diasourceid,midpointmjdtai,band,psfflux,psffluxerr,apflux,"
            "apfluxerr,scienceflux,sciencefluxerr,snr,ra,dec,has_stamp\n"
            "7,71,61350.5,3,100.0,1.0,90.0,2.0,500.0,3.0,50.0,10.0,-5.0,True\n"
            "7,70,61349.5,1,80.0,1.0,70.0,2.0,400.0,3.0,40.0,10.0,-5.0,False\n"
        )

    http = FakeHttp(answer)
    frame = bulk.lightcurves_alerce([7], broker=pool(cfg, http))
    assert list(frame.columns) == [*bulk.LIGHTCURVE_COLUMNS, "has_stamp"]
    assert frame["diaSourceId"].tolist() == [70, 71], "sorted by time within the object"
    assert frame["band"].tolist() == ["g", "i"]
    assert http.uploads[0] is True and "TAP_UPLOAD.ids" in http.queries[0]


def test_long_lists_are_sent_in_pieces(cfg: PipelineConfig) -> None:
    cfg.pool.alerce.upload_chunk_size = 2
    http = FakeHttp(lambda q: Reply(text="diaobjectid,diasourceid,midpointmjdtai,ra,dec\n"))
    pool(cfg, http).fetch_source_histories([1, 2, 3, 4, 5])
    assert len(http.queries) == 3


def test_too_many_requests_is_waited_out_then_reported(cfg: PipelineConfig) -> None:
    http = FakeHttp(lambda q: Reply(text="n_objects,mjd_first,mjd_last\n5,60973.1,61359.2\n"))
    http.script = [Reply(429), Reply(429)]
    status = pool(cfg, http).status()
    assert status.available and "5 LSST objects" in status.detail

    cfg.pool.alerce.rate_limit_waits = 2
    http.script = [Reply(429)] * 3
    with pytest.raises(AlerceRateLimitError) as caught:
        pool(cfg, http).run_adql("SELECT 1")
    assert caught.value.status == 429


def test_a_broker_fault_is_retried_and_a_refused_query_says_why(cfg: PipelineConfig) -> None:
    http = FakeHttp(lambda q: Reply(text="a\n1\n"))
    http.script = [Reply(502, "bad gateway")]
    assert len(pool(cfg, http).run_adql("SELECT 1")) == 1

    http.script = [Reply(400, "Could not parse your query")]
    with pytest.raises(PoolUnavailableError, match="Could not parse"):
        pool(cfg, http).run_adql("SELEC 1")


def test_an_answer_at_the_row_limit_is_not_trusted(cfg: PipelineConfig) -> None:
    cfg.pool.alerce.max_rows = 2
    http = FakeHttp(lambda q: Reply(text="a\n1\n2\n"))
    with pytest.raises(PoolUnavailableError, match="cut short"):
        pool(cfg, http).run_adql("SELECT a FROM t")


def test_requests_are_spaced_by_the_configured_pace(cfg: PipelineConfig) -> None:
    import time

    cfg.pool.alerce.min_interval_s = 0.05
    source = pool(cfg, FakeHttp(lambda q: Reply(text="a\n1\n")))
    started = time.monotonic()
    for _ in range(4):
        source.run_adql("SELECT 1")
    assert time.monotonic() - started >= 0.15
    assert source.requests_sent == 4


# ---------------------------------------------------------------------------
# position searches
# ---------------------------------------------------------------------------

CONE_HEADER = (
    "anchor,diaobjectid,meanra,meandec,dia_ra,dia_dec,firstdiasourcemjdtai,"
    "lastdiasourcemjdtai,ndiasources\n"
)


def test_searches_are_bundled_and_cut_on_rubins_position(cfg: PipelineConfig) -> None:
    cfg.pool.alerce.cones_per_query = 2
    arcsec = 1 / 3600

    def answer(query: str) -> Reply:
        rows = ""
        if "SELECT 0 AS anchor" in query:
            # itself; a companion at 5"; one whose mean position is inside the
            # widened search but whose Rubin position is at 11", to be cut
            rows += "0,100,10.0,0.0,10.0,0.0,61340.0,61350.0,5\n"
            rows += f"0,101,10.0,{5 * arcsec},10.0,{5 * arcsec},61341.0,61351.0,3\n"
            rows += f"0,102,10.0,{9.5 * arcsec},10.0,{11 * arcsec},61341.0,61351.0,2\n"
        return Reply(text=CONE_HEADER + rows)

    http = FakeHttp(answer)
    frames, stats = pool(cfg, http).fetch_cones(
        [("a", 10.0, 0.0), ("b", 20.0, 0.0), ("c", 30.0, 0.0)], 10.0, stop_mjds={"a": 61400.0}
    )
    assert len(http.queries) == 2, "three searches, two per query"
    assert http.queries[0].count("UNION ALL") == 1
    assert "CIRCLE('ICRS', 10.0000000, 0.0000000, 0.00333333)" in http.queries[0], (
        "searched at radius + buffer = 12 arcsec"
    )
    assert "o.firstmjd <= 61400.000000" in http.queries[0]
    assert stats == {"cones": 3, "failed": 0, "requests": 2}
    assert frames["a"]["diaObjectId"].tolist() == [100, 101]
    assert frames["a"]["separation_arcsec"].round(3).tolist() == [0.0, 5.0]
    assert frames["b"].empty and frames["c"].empty


def test_a_failed_bundle_is_counted_and_part_b_refuses_to_continue(cfg: PipelineConfig) -> None:
    cfg.pool.alerce.retries = 0

    def answer(query: str) -> Reply:
        if "CIRCLE" in query:
            return Reply(503, "down")
        return Reply(
            text="diaobjectid,diasourceid,midpointmjdtai,ra,dec\n100,1000,61340.0,10.0,0.0\n"
        )

    set_a = pd.DataFrame(
        {
            "diaObjectId": [100],
            "ra": [10.0],
            "dec": [0.0],
            "firstDiaSourceMjdTai": [61340.0],
            "lastDiaSourceMjdTai": [61350.0],
            "nDiaSources": [5],
        }
    )
    with pytest.raises(partb.PartBUnavailableError, match="searches failed"):
        partb.get_backend("alerce").run(set_a, config=cfg, broker=pool(cfg, FakeHttp(answer)))


def test_part_b_through_alerce_finds_the_companion_outside_set_a(cfg: PipelineConfig) -> None:
    cfg.associate.spatial_method = "object"
    arcsec = 1 / 3600

    def answer(query: str) -> Reply:
        if "CIRCLE" in query:
            return Reply(
                text=CONE_HEADER
                + "0,100,10.0,0.0,10.0,0.0,61340.0,61350.0,2\n"
                + f"0,101,10.0,{3 * arcsec},10.0,{3 * arcsec},61345.0,61355.0,2\n"
            )
        if "TAP_UPLOAD" in query:  # the alerts of whichever objects were asked for
            return Reply(
                text="diaobjectid,diasourceid,midpointmjdtai,ra,dec\n"
                "100,1000,61340.0,10.0,0.0\n100,1001,61350.0,10.0,0.0\n"
                f"101,1010,61345.0,10.0,{3 * arcsec}\n101,1011,61355.0,10.0,{3 * arcsec}\n"
            )
        return Reply(text="")

    set_a = pd.DataFrame(
        {
            "diaObjectId": [100, 200],
            "ra": [10.0, 50.0],
            "dec": [0.0, 0.0],
            "firstDiaSourceMjdTai": [61340.0, 61340.0],
            "lastDiaSourceMjdTai": [61350.0, 61350.0],
            "nDiaSources": [2, 2],
        }
    )
    result = partb.get_backend("alerce").run(set_a, config=cfg, broker=pool(cfg, FakeHttp(answer)))
    by_id = result.setb.set_index("diaObjectId")
    assert set(by_id.index) == {100, 101, 200}
    assert by_id.loc[101, "set_tag"] == "X" and not by_id.loc[101, "in_set_a"]
    assert by_id.loc[200, "set_tag"] == "Y"
    assert len(result.pairs) == 1
    assert result.pairs["separation_arcsec"].iloc[0] == pytest.approx(3.0, abs=1e-3)


def test_separation_formula() -> None:
    assert separation_arcsec(10.0, 0.0, 10.0, 1 / 3600) == pytest.approx(1.0)
    assert separation_arcsec(10.0, 60.0, 10.0 + 2 / 3600, 60.0) == pytest.approx(1.0, rel=1e-4)


# ---------------------------------------------------------------------------
# Part C
# ---------------------------------------------------------------------------


def detections(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diaObjectId": [1000] * n,
            "diaSourceId": [5000 + i for i in range(n)],
            "midpointMjdTai": [61350.0 + i for i in range(n)],
            "band": ["r"] * n,
        }
    )


def test_alerce_stamps_keep_the_extra_layers_and_name_their_source(
    cfg: PipelineConfig, tmp_path: Path
) -> None:
    http = FakeHttp(no_stamp={5001})
    stats = bulk.stamps_alerce(
        detections(), broker=pool(cfg, http), out_dir=tmp_path, progress=False
    )
    assert (stats["written"], stats["failed"]) == (2, 1)
    assert stats["failure_reasons"] == {"ALeRCE has no image for this alert": 1}
    with np.load(bulk.stamp_path(tmp_path, 1000, 5000)) as z:
        assert z["science"].shape == (30, 30) and z["science"].dtype == np.float32
        assert {"science_uncertainty", "science_mask", "science_psf"} <= set(z.files)
        assert z["difference_psf"].shape == (41, 41)
        assert str(z["source"]) == "alerce"
    assert http.stamp_requests[0]["stamp_type"] == "cutoutScience"
    assert http.stamp_requests[0]["oid"] == "1000"


def test_alerce_stamps_refuse_a_whole_set_b(cfg: PipelineConfig, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="over the 2"):
        bulk.stamps_alerce(
            detections(3),
            broker=pool(cfg, FakeHttp()),
            out_dir=tmp_path,
            max_alerts=2,
            progress=False,
        )


def test_alerce_stamps_stop_asking_once_alerce_stays_closed(
    cfg: PipelineConfig, tmp_path: Path
) -> None:
    cfg.pool.alerce.rate_limit_waits = 0
    http = FakeHttp()
    http.script = [Reply(429)]
    stats = bulk.stamps_alerce(
        detections(4), broker=pool(cfg, http), out_dir=tmp_path, progress=False
    )
    assert stats["refused"] and stats["written"] == 0 and stats["failed"] == 4
    assert http.stamp_requests == []
    assert stats["failure_reasons"]["not asked for: ALeRCE had closed"] == 3


def test_what_lasair_lacks_is_filled_from_alerce(
    cfg: PipelineConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lenssn.lasair_stamps import LasairStampError

    det = detections()
    lc = tmp_path / "lightcurves_pittgoogle.parquet"
    det.to_parquet(lc, index=False)
    monkeypatch.setattr(bulk, "download_lightcurves", lambda *a, **k: lc)

    class Lasair:
        def fetch_triplet(self, dia_source_id: int) -> dict[str, Any]:
            if dia_source_id == 5001:
                raise LasairStampError("4 bytes", status=200, missing=True)
            plane = np.zeros((30, 30), dtype="float32")
            return {"science": plane, "template": plane, "difference": plane}

    http = FakeHttp()
    stats = bulk.download_full_alerts(
        pd.DataFrame({"diaObjectId": [1000]}),
        config=cfg,
        out_dir=tmp_path,
        route="lasair",
        lightcurve_route="pittgoogle",
        stamp_client=Lasair(),
        alerce_broker=pool(cfg, http),
        progress=False,
    )
    assert stats["stamps"]["written"] == 2 and stats["stamps"]["failed"] == 1
    # 5001 is lacking; 5002 is the object's next alert. Lasair serves the wrong
    # image for the alert after a lacking one, so it is replaced as well.
    assert stats["lasair_suspect_alerts"] == 1
    assert stats["stamps_fallback_alerce"]["written"] == 2
    assert {int(p["measurement_id"]) for p in http.stamp_requests} == {5001, 5002}
    assert len(list(tmp_path.glob("stamps_lasair/*/*.npz"))) == 3, "the series is complete"
    with np.load(bulk.stamp_path(tmp_path / "stamps_lasair", 1000, 5002)) as z:
        assert str(z["source"]) == "alerce" and float(z["science"][0, 0]) == 5002.0
    with np.load(bulk.stamp_path(tmp_path / "stamps_lasair", 1000, 5000)) as z:
        assert "source" not in z.files, "an alert before the lacking one is left alone"

    cfg.partc.lasair_fallback = "none"
    again = bulk.download_full_alerts(
        pd.DataFrame({"diaObjectId": [1000]}),
        config=cfg,
        out_dir=tmp_path / "second",
        route="lasair",
        lightcurve_route="pittgoogle",
        stamp_client=Lasair(),
        alerce_broker=pool(cfg, http),
        progress=False,
    )
    assert "stamps_fallback_alerce" not in again


def test_forced_photometry_is_one_table_and_is_not_refetched(
    cfg: PipelineConfig, tmp_path: Path
) -> None:
    def answer(query: str) -> Reply:
        if "alerce_tap.band" in query:
            return Reply(text="band,band_name\n2,r\n")
        return Reply(
            text="diaobjectid,diaforcedsourceid,midpointmjdtai,band,ra,dec,visit,detector,"
            "psfflux,psffluxerr,scienceflux,sciencefluxerr\n"
            "1000,9,61343.0,2,10.0,-5.0,2026102900014,38,-28.5,3.5,49.0,3.2\n"
        )

    http = FakeHttp(answer)
    setb = pd.DataFrame({"diaObjectId": [1000, 1001]})
    path = bulk.download_forced_photometry(
        setb, config=cfg, out_dir=tmp_path, broker=pool(cfg, http)
    )
    frame = pd.read_parquet(path)
    assert list(frame.columns) == bulk.FORCED_COLUMNS and frame["band"].tolist() == ["r"]
    asked = len(http.queries)
    bulk.download_forced_photometry(setb, config=cfg, out_dir=tmp_path, broker=pool(cfg, http))
    assert len(http.queries) == asked, "a file already on disk is not fetched again"


# ---------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------


def test_alerce_is_registered_everywhere_it_is_offered(cfg: PipelineConfig) -> None:
    assert "alerce" in pools.REGISTRY and "alerce" in partb.REGISTRY
    assert "alerce" in bulk.ROUTES and "alerce" in bulk.STAMP_ROUTES
    assert "forced" in bulk.PRODUCTS
    assert isinstance(pools.get_pool(cfg, "alerce"), AlercePool)
    assert partb.get_backend("alerce").describe(cfg)["metered"] is False
    # ALeRCE is offered, not a default.
    assert cfg.partb.backend == "pittgoogle" and cfg.partc.lightcurve_route == "pittgoogle"


@pytest.mark.parametrize("other", ["fink", "fink_xmatch", "pittgoogle"])
def test_the_alerce_route_stands_alone(other: str) -> None:
    code = (
        "import importlib, sys; importlib.import_module('lenssn.partb.alerce'); "
        f"sys.exit(1 if 'lenssn.partb.{other}' in sys.modules else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    text = (REPO / "src" / "lenssn" / "partb" / "alerce.py").read_text()
    assert f"partb.{other}" not in text and f"partb import {other}" not in text


def test_only_the_alert_right_after_a_lacking_one_is_suspect() -> None:
    chosen = pd.DataFrame(
        {
            "diaObjectId": [1, 1, 1, 1, 2, 2],
            "diaSourceId": [10, 11, 12, 13, 20, 21],
            "midpointMjdTai": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0],
            "band": "r",
        }
    )
    # 11 and 12 lacking -> 13 suspect (12 follows 11 but is itself lacking);
    # 21 lacking and last of its object -> nothing follows it.
    lacking = chosen[chosen["diaSourceId"].isin([11, 12, 21])]
    assert bulk.lasair_suspects(chosen, lacking)["diaSourceId"].tolist() == [13]
    assert bulk.lasair_suspects(chosen, chosen.iloc[0:0]).empty


def test_a_refusal_by_lasair_makes_no_alert_suspect(tmp_path: Path) -> None:
    """Alerts missing because Lasair refused are not counted as lacking."""
    from lenssn.lasair_stamps import LasairRefusedError

    class Refusing:
        def fetch_triplet(self, source_id: int) -> dict[str, np.ndarray]:
            raise LasairRefusedError("too many requests", status=429)

    detections = pd.DataFrame(
        {
            "diaObjectId": [1, 1],
            "diaSourceId": [10, 11],
            "midpointMjdTai": [1.0, 2.0],
            "band": "r",
        }
    )
    stats = bulk.stamps_lasair(
        detections, client=Refusing(), out_dir=tmp_path, max_workers=1, progress=False
    )
    assert stats["refused"] and stats["failed"] == 2
    assert stats["lacking_alerts"] == []
