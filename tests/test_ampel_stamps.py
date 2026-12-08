"""The AMPEL stamp route: one request per alert, three FITS images in JSON.

AMPEL is not contacted here; the one HTTP exchange is replaced by recorded
answers.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from lenssn import bulk
from lenssn.ampel_stamps import (
    AmpelRefusedError,
    AmpelStampClient,
    AmpelStampError,
    cutout_url,
)
from lenssn.config import PipelineConfig, load_config


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


def fits_b64(value: float, size: int = 30) -> str:
    buffer = io.BytesIO()
    fits.PrimaryHDU(np.full((size, size), value, dtype="float32")).writeto(buffer)
    return base64.b64encode(buffer.getvalue()).decode()


def answer(dia_source_id: int = 1, sci: float = 1.0, tmpl: float = 2.0, diff: float = 3.0) -> bytes:
    return json.dumps(
        {
            "diaSourceId": dia_source_id,
            "cutoutScience": fits_b64(sci),
            "cutoutTemplate": fits_b64(tmpl),
            "cutoutDifference": fits_b64(diff),
        }
    ).encode()


class Recorded(AmpelStampClient):
    """Answers from a table: path fragment -> list of (status, body), used in turn."""

    def __init__(self, answers: dict[str, list[tuple[int, bytes]]] | None = None) -> None:
        super().__init__("https://ampel.example/api/v1", retries=2, retry_pause_s=0.0)
        self.answers = answers or {}
        self.asked: list[str] = []

    def _get(self, path: str) -> tuple[int, bytes]:
        self.asked.append(path)
        for fragment, queue in self.answers.items():
            if fragment in path:
                return queue.pop(0) if len(queue) > 1 else queue[0]
        return 200, answer()


def detections(n: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diaObjectId": [1000 + i // 2 for i in range(n)],
            "diaSourceId": [5000 + i for i in range(n)],
            "midpointMjdTai": [61350.0 + i for i in range(n)],
            "band": ["r"] * n,
        }
    )


def test_the_address_is_built_from_the_alert_id_alone() -> None:
    assert (
        cutout_url("https://lsst-archive.ampel.zeuthen.desy.de/api/lsst/archive/v1/", 123)
        == "https://lsst-archive.ampel.zeuthen.desy.de/api/lsst/archive/v1/alert/123/cutouts"
    )


def test_a_triplet_is_one_request_and_three_images() -> None:
    client = Recorded()
    planes = client.fetch_triplet(5000)
    assert client.asked == ["/api/v1/alert/5000/cutouts"]
    assert {k: float(v[0, 0]) for k, v in planes.items()} == {
        "science": 1.0,
        "template": 2.0,
        "difference": 3.0,
    }
    assert planes["science"].shape == (30, 30) and planes["science"].dtype == np.float32


def test_a_broker_fault_is_retried_and_then_succeeds() -> None:
    client = Recorded({"5000": [(502, b""), (200, answer(sci=7.0))]})
    assert float(client.fetch_triplet(5000)["science"][0, 0]) == 7.0
    assert len(client.asked) == 2


def test_a_fault_that_persists_is_an_error_carrying_the_status() -> None:
    client = Recorded({"5000": [(502, b"")]})
    with pytest.raises(AmpelStampError) as caught:
        client.fetch_triplet(5000)
    assert caught.value.status == 502 and not caught.value.missing
    assert len(client.asked) == 3  # one attempt + retries = 2


def test_not_found_means_no_image_and_is_not_retried() -> None:
    client = Recorded({"5000": [(404, b'{"detail":"Not Found"}')]})
    with pytest.raises(AmpelStampError) as caught:
        client.fetch_triplet(5000)
    assert caught.value.missing and caught.value.status == 404
    assert len(client.asked) == 1


@pytest.mark.parametrize("status", [401, 403, 429])
def test_a_refusal_is_its_own_error_and_is_not_retried(status: int) -> None:
    client = Recorded({"5000": [(status, b"")]})
    with pytest.raises(AmpelRefusedError):
        client.fetch_triplet(5000)
    assert len(client.asked) == 1


def test_stamps_are_written_in_the_shared_layout_and_resumed(tmp_path: Path) -> None:
    det = detections()
    first = bulk.stamps_ampel(
        det, client=Recorded(), out_dir=tmp_path, max_workers=2, progress=False
    )
    assert (first["requested"], first["written"], first["failed"]) == (4, 4, 0)
    assert not first["refused"]
    path = bulk.stamp_path(tmp_path, 1000, 5000)
    with np.load(path) as z:
        assert set(z.files) >= {"science", "template", "difference", "midpointMjdTai", "band"}
        assert int(z["diaSourceId"]) == 5000

    again = Recorded()
    second = bulk.stamps_ampel(det, client=again, out_dir=tmp_path, progress=False)
    assert second["skipped"] == 4 and again.asked == []


def test_a_missing_alert_is_counted_with_its_reason_and_the_run_goes_on(tmp_path: Path) -> None:
    client = Recorded({"5001": [(404, b"")]})
    stats = bulk.stamps_ampel(
        detections(), client=client, out_dir=tmp_path, max_workers=1, progress=False
    )
    assert stats["written"] == 3 and stats["failed"] == 1
    assert stats["failure_reasons"] == {"AMPEL has no image for this alert": 1}
    assert stats["lacking_alerts"] == [5001]
    assert not bulk.stamp_path(tmp_path, 1000, 5001).exists()


def test_a_refusal_stops_the_run_asking(tmp_path: Path) -> None:
    client = Recorded({"cutouts": [(429, b"")]})
    stats = bulk.stamps_ampel(
        detections(40), client=client, out_dir=tmp_path, max_workers=1, progress=False
    )
    assert stats["refused"] and stats["written"] == 0 and stats["failed"] == 40
    assert len(client.asked) == 1, "after the first refusal nothing more is asked for"
    assert stats["failure_reasons"]["not asked for: AMPEL had refused"] == 39


def test_the_full_product_runs_through_the_ampel_route(
    cfg: PipelineConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    det = detections()
    lc = tmp_path / "lightcurves_pittgoogle.parquet"
    det.to_parquet(lc, index=False)
    monkeypatch.setattr(bulk, "download_lightcurves", lambda *a, **k: lc)
    setb = pd.DataFrame({"diaObjectId": [1000, 1001]})

    stats: dict[str, Any] = bulk.download_full_alerts(
        setb,
        config=cfg,
        out_dir=tmp_path,
        route="ampel",
        lightcurve_route="pittgoogle",
        stamp_client=Recorded(),
        progress=False,
    )
    assert stats["stamp_route"] == "ampel" and stats["detections"] == 4
    assert stats["stamps"]["written"] == 4
    assert len(list(tmp_path.glob("stamps_ampel/*/*.npz"))) == 4


def test_ampel_is_a_stamp_route_only_and_not_the_default(cfg: PipelineConfig) -> None:
    assert "ampel" in bulk.STAMP_ROUTES and "ampel" not in bulk.ROUTES
    assert cfg.partc.full_route == "lasair"
    assert type(cfg.partc)(full_route="ampel").full_route == "ampel"
    with pytest.raises(ValueError):
        type(cfg.partc)(lightcurve_route="ampel")
