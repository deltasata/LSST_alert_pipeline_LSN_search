"""The Lasair stamp route: image links, three per alert.

Lasair is not contacted here; the one HTTP exchange is replaced by recorded
answers.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from lenssn import bulk
from lenssn.config import PipelineConfig, load_config
from lenssn.lasair_stamps import (
    LasairRefusedError,
    LasairStampClient,
    LasairStampError,
    plane_url,
)


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


def fits_bytes(value: float, size: int = 30) -> bytes:
    buffer = io.BytesIO()
    fits.PrimaryHDU(np.full((size, size), value, dtype="float32")).writeto(buffer)
    return buffer.getvalue()


class Recorded(LasairStampClient):
    """Answers from a table: path fragment -> list of (status, body), used in turn."""

    def __init__(self, answers: dict[str, list[tuple[int, bytes]]] | None = None) -> None:
        super().__init__("https://lasair.example/fits", retries=2, retry_pause_s=0.0)
        self.answers = answers or {}
        self.asked: list[str] = []

    def _get(self, path: str) -> tuple[int, bytes]:
        self.asked.append(path)
        for fragment, queue in self.answers.items():
            if fragment in path:
                return queue.pop(0) if len(queue) > 1 else queue[0]
        return 200, fits_bytes(1.0)


def detections(n: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diaObjectId": [1000 + i // 2 for i in range(n)],
            "diaSourceId": [5000 + i for i in range(n)],
            "midpointMjdTai": [61350.0 + i for i in range(n)],
            "band": ["r"] * n,
        }
    )


def test_the_link_is_built_from_the_alert_id_alone() -> None:
    assert (
        plane_url("https://lasair.lsst.ac.uk/fits/", 123, "template")
        == "https://lasair.lsst.ac.uk/fits/123_cutoutTemplate/"
    )


def test_a_triplet_is_three_downloads_and_three_images() -> None:
    client = Recorded()
    planes = client.fetch_triplet(5000)
    assert client.asked == [
        "/fits/5000_cutoutScience/",
        "/fits/5000_cutoutTemplate/",
        "/fits/5000_cutoutDifference/",
    ]
    assert set(planes) == {"science", "template", "difference"}
    assert planes["science"].shape == (30, 30) and planes["science"].dtype == np.float32


def test_a_broker_fault_is_retried_and_then_succeeds() -> None:
    client = Recorded({"Science": [(502, b""), (200, fits_bytes(2.0))]})
    assert float(client.fetch_plane(1, "science")[0, 0]) == 2.0
    assert len(client.asked) == 2


def test_a_fault_that_persists_is_an_error_carrying_the_status() -> None:
    client = Recorded({"Science": [(502, b"")]})
    with pytest.raises(LasairStampError) as caught:
        client.fetch_plane(1, "science")
    assert caught.value.status == 502 and not caught.value.missing
    assert len(client.asked) == 3  # one attempt + retries = 2


def test_the_four_byte_answer_means_no_image_and_is_not_retried() -> None:
    # Lasair answers an unknown alert id with HTTP 200 and a 4-byte body.
    client = Recorded({"Science": [(200, b"null")]})
    with pytest.raises(LasairStampError) as caught:
        client.fetch_plane(1, "science")
    assert caught.value.missing
    assert len(client.asked) == 1


@pytest.mark.parametrize("status", [401, 403, 429])
def test_a_refusal_is_its_own_error_and_is_not_retried(status: int) -> None:
    client = Recorded({"Science": [(status, b"")]})
    with pytest.raises(LasairRefusedError):
        client.fetch_plane(1, "science")
    assert len(client.asked) == 1


def test_stamps_are_written_in_the_shared_layout_and_resumed(tmp_path: Path) -> None:
    det = detections()
    first = bulk.stamps_lasair(
        det, client=Recorded(), out_dir=tmp_path, max_workers=2, progress=False
    )
    assert (first["requested"], first["written"], first["failed"]) == (4, 4, 0)
    assert not first["refused"]
    path = bulk.stamp_path(tmp_path, 1000, 5000)
    with np.load(path) as z:
        assert set(z.files) >= {"science", "template", "difference", "midpointMjdTai", "band"}
        assert int(z["diaSourceId"]) == 5000

    again = Recorded()
    second = bulk.stamps_lasair(det, client=again, out_dir=tmp_path, progress=False)
    assert second["skipped"] == 4 and again.asked == []


def test_a_missing_image_is_counted_with_its_reason_and_the_run_goes_on(tmp_path: Path) -> None:
    client = Recorded({"5001_cutoutTemplate": [(200, b"null")]})
    stats = bulk.stamps_lasair(
        detections(), client=client, out_dir=tmp_path, max_workers=1, progress=False
    )
    assert stats["written"] == 3 and stats["failed"] == 1
    assert stats["failure_reasons"] == {"Lasair has no image for this alert": 1}
    assert not bulk.stamp_path(tmp_path, 1000, 5001).exists(), "no half triplet on disk"


def test_a_refusal_stops_the_run_asking(tmp_path: Path) -> None:
    client = Recorded({"cutout": [(429, b"")]})
    stats = bulk.stamps_lasair(
        detections(40), client=client, out_dir=tmp_path, max_workers=1, progress=False
    )
    assert stats["refused"] and stats["written"] == 0 and stats["failed"] == 40
    assert len(client.asked) == 1, "after the first refusal nothing more is asked for"
    assert stats["failure_reasons"]["not asked for: Lasair had refused"] == 39


def test_no_answer_many_times_in_a_row_stops_the_run_asking(tmp_path: Path) -> None:
    """A Lasair that is down must not be waited for alert after alert."""
    client = Recorded({"_cutout": [(503, b"")]})
    stats = bulk.stamps_lasair(
        detections(20),
        client=client,
        out_dir=tmp_path,
        max_workers=1,
        give_up_after=5,
        progress=False,
    )
    assert stats["failed"] == 20 and stats["written"] == 0
    assert stats["failure_reasons"] == {
        "Lasair error, worth re-running": 5,
        "not asked for: Lasair had stopped answering": 15,
    }
    assert len(client.asked) == 5 * 3  # one image per alert, each tried three times


def test_answers_in_between_keep_the_run_going(tmp_path: Path) -> None:
    faults = {f"/{5000 + i}_": [(503, b"")] for i in range(20) if i % 4}
    stats = bulk.stamps_lasair(
        detections(20),
        client=Recorded(faults),
        out_dir=tmp_path,
        max_workers=1,
        give_up_after=5,
        progress=False,
    )
    assert stats["written"] == 5 and stats["failed"] == 15
    assert stats["failure_reasons"] == {"Lasair error, worth re-running": 15}


def test_the_full_product_runs_through_the_lasair_route(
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
        route="lasair",
        lightcurve_route="pittgoogle",
        stamp_client=Recorded(),
        progress=False,
    )
    assert stats["stamp_route"] == "lasair" and stats["detections"] == 4
    assert stats["stamps"]["written"] == 4
    assert len(list(tmp_path.glob("stamps_lasair/*/*.npz"))) == 4
    assert not (tmp_path / "records_fink.parquet").exists(), "Fink is not contacted"


def test_lasair_is_a_stamp_route_only_and_is_the_default(cfg: PipelineConfig) -> None:
    assert "lasair" in bulk.STAMP_ROUTES and "lasair" not in bulk.ROUTES
    assert cfg.partc.full_route == "lasair"
    assert type(cfg.partc)().full_route == "lasair"
    with pytest.raises(ValueError):
        type(cfg.partc)(lightcurve_route="lasair")
    assert type(cfg.partc)(full_route="lasair").full_route == "lasair"
