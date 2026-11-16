"""Part C: light curves and stamp series, with stand-in brokers.

Checked whatever the route: the columns of the light-curve table, resumable
stamp downloads, and the layout of the files on disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from lenssn import bulk
from lenssn.config import PipelineConfig, load_config
from lenssn.pools.base import CutoutSet
from lenssn.pools.pittgoogle import alert_object_name


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


def setb(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diaObjectId": np.arange(1, n + 1, dtype="int64"),
            "firstDiaSourceMjdTai": np.full(n, 61220.0),
            "lastDiaSourceMjdTai": np.full(n, 61230.0),
            "nDiaSources": np.full(n, 2, dtype="int64"),
        }
    )


class _Fink:
    """A Fink stand-in: two detections per object, stamps on demand, one failure."""

    name = "fink"

    def __init__(self, fail_source: int | None = None) -> None:
        self.calls: list[str] = []
        self.fail_source = fail_source

    def fetch_source_histories(
        self, ids: list[int], *, chunk_size: int = 1000, columns: Any = None
    ) -> pd.DataFrame:
        self.calls.append(f"sources:{columns}")
        rows = []
        for i in ids:
            for k in (0, 1):
                rows.append(
                    {
                        "diaObjectId": i,
                        "diaSourceId": i * 10 + k,
                        "midpointMjdTai": 61220.0 + 5 * k,
                        "band": "r" if k else "g",
                        "psfFlux": 100.0 + k,
                        "psfFluxErr": 1.0,
                        "apFlux": 90.0,
                        "apFluxErr": 1.0,
                        "scienceFlux": 500.0,
                        "scienceFluxErr": 2.0,
                        "snr": 50.0,
                        "ra": 10.0,
                        "dec": 0.0,
                        "extra_field": "x",
                    }
                )
        return pd.DataFrame(rows)

    def fetch_cutouts(self, dia_source_id: int) -> CutoutSet:
        self.calls.append(f"cutouts:{dia_source_id}")
        if dia_source_id == self.fail_source:
            raise RuntimeError("Fink HTTP 502")
        plane = np.full((30, 30), float(dia_source_id))
        return CutoutSet(dia_source_id, plane, plane, plane, source="fink")


def test_lightcurves_fink_have_the_shared_columns(cfg: PipelineConfig, tmp_path: Path) -> None:
    broker = _Fink()
    path = bulk.download_lightcurves(
        setb(), config=cfg, out_dir=tmp_path, route="fink", broker=broker
    )
    frame = pd.read_parquet(path)
    assert list(frame.columns) == bulk.LIGHTCURVE_COLUMNS
    assert len(frame) == 6 and set(frame["band"]) == {"g", "r"}
    assert broker.calls == [f"sources:{bulk.FINK_LIGHTCURVE_COLUMNS}"], "fluxes must be requested"
    # re-running does nothing
    again = bulk.download_lightcurves(
        setb(), config=cfg, out_dir=tmp_path, route="fink", broker=broker
    )
    assert again == path and len(broker.calls) == 1


def test_unknown_route_is_refused(cfg: PipelineConfig, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown Part C route"):
        bulk.download_lightcurves(setb(), config=cfg, out_dir=tmp_path, route="nosuchbroker")


def test_full_product_fink_writes_the_stamp_series(cfg: PipelineConfig, tmp_path: Path) -> None:
    broker = _Fink()
    stats = bulk.download_full_alerts(
        setb(),
        config=cfg,
        out_dir=tmp_path,
        route="fink",
        lightcurve_route="fink",
        broker=broker,
        progress=False,
    )
    assert stats["detections"] == 6
    assert stats["stamps"] == {**stats["stamps"], "requested": 6, "written": 6, "failed": 0}
    assert stats["stamp_route"] == "fink" and stats["lightcurve_route"] == "fink"
    files = sorted(tmp_path.glob("stamps_fink/*/*.npz"))
    assert len(files) == 6, "all epochs by default -- the series, not one stamp per object"
    with np.load(files[0]) as z:
        assert set(z.files) >= {
            "science",
            "template",
            "difference",
            "midpointMjdTai",
            "band",
            "diaSourceId",
        }
        assert z["science"].shape == (30, 30)
    assert (tmp_path / "records_fink.parquet").is_file()
    assert "extra_field" in pd.read_parquet(tmp_path / "records_fink.parquet").columns
    assert (tmp_path / "manifest.json").is_file()


def test_epochs_per_object_limits_the_series(cfg: PipelineConfig, tmp_path: Path) -> None:
    stats = bulk.download_full_alerts(
        setb(),
        config=cfg,
        out_dir=tmp_path,
        route="fink",
        lightcurve_route="fink",
        broker=_Fink(),
        epochs_per_object=1,
        progress=False,
    )
    assert stats["stamps"]["written"] == 3
    epochs = [float(np.load(f)["midpointMjdTai"]) for f in tmp_path.glob("stamps_fink/*/*.npz")]
    assert set(epochs) == {61220.0}, "the FIRST detection of each object"


def test_stamps_are_resume_safe_and_one_failure_does_not_end_the_run(
    cfg: PipelineConfig, tmp_path: Path
) -> None:
    broker = _Fink(fail_source=21)
    first = bulk.download_full_alerts(
        setb(),
        config=cfg,
        out_dir=tmp_path,
        route="fink",
        lightcurve_route="fink",
        broker=broker,
        progress=False,
    )
    assert first["stamps"]["written"] == 5 and first["stamps"]["failed"] == 1
    broker.fail_source = None
    second = bulk.download_full_alerts(
        setb(),
        config=cfg,
        out_dir=tmp_path,
        route="fink",
        lightcurve_route="fink",
        broker=broker,
        progress=False,
    )
    assert second["stamps"]["skipped"] == 5 and second["stamps"]["written"] == 1


def test_pittgoogle_alert_file_name_follows_the_documented_pattern() -> None:
    name = alert_object_name(
        schema_version="v10_0",
        publish_date="2026-02-25",
        dia_object_id=3516505565058564097,
        dia_source_id=3527242976319242284,
    )
    assert name == (
        "v10_0/kafkaPublishTimestamp=2026-02-25/diaObjectId=3516505565058564097/"
        "diaSourceId=3527242976319242284.avro"
    )


def test_pittgoogle_stamps_need_the_file_location(cfg: PipelineConfig, tmp_path: Path) -> None:
    detections = pd.DataFrame(
        {"diaObjectId": [1], "diaSourceId": [10], "midpointMjdTai": [61220.0], "band": ["g"]}
    )
    with pytest.raises(ValueError, match="publish_date"):
        bulk.stamps_pittgoogle(detections, config=cfg, out_dir=tmp_path, progress=False)


def test_lightcurve_sql_reads_named_columns_with_a_date_filter() -> None:
    sql = bulk.LIGHTCURVE_SQL
    assert "SELECT *" not in sql.upper() and "kafkaPublishTimestamp >=" in sql
    for column in bulk.LIGHTCURVE_COLUMNS + bulk.LOCATION_COLUMNS:
        assert f" AS {column}" in sql
    assert "prvDiaSources" not in sql and "prvDiaForcedSources" not in sql


def test_a_trial_uses_only_its_objects_even_with_a_full_light_curve_file_on_disk(
    cfg: PipelineConfig, tmp_path: Path
) -> None:
    """A light-curve file already on disk does not widen a run limited by max_objects."""
    broker = _Fink()
    bulk.download_lightcurves(setb(3), config=cfg, out_dir=tmp_path, route="fink", broker=broker)
    stats = bulk.download_full_alerts(
        setb(3),
        config=cfg,
        out_dir=tmp_path,
        route="fink",
        lightcurve_route="fink",
        broker=broker,
        max_objects=1,
        progress=False,
    )
    assert stats["detections"] == 2 and stats["stamps"]["requested"] == 2


def test_light_curve_window_covers_the_whole_archive_by_default(cfg: PipelineConfig) -> None:
    """Set B's recorded span is Part B's window, not the objects' whole history.

    Narrowing the query to it would truncate light curves.
    """
    windows = {
        "alerts_v10_0": ("2026-02-12", "2026-05-02"),
        "alerts_v11_2": ("2026-11-11", "2026-11-13"),
    }
    narrow = setb()  # spans 61220..61230, a fortnight
    start, end = bulk._window(narrow, windows=windows, full_history=True)
    assert start == "2026-02-12"
    assert end == "2026-11-14", "end bound is exclusive, and reaches the newest table"
    assert cfg.partc.full_history is True
    tight_start, tight_end = bulk._window(narrow, windows=windows, full_history=False)
    assert tight_start > start and tight_end < end


def test_the_detection_list_and_the_stamps_can_come_from_different_brokers(
    cfg: PipelineConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stamps from Fink with the (more complete) detection list from Pitt-Google."""
    broker = _Fink()
    rows = broker.fetch_source_histories([1, 2, 3])
    rows = pd.concat(
        [rows, rows.head(1).assign(diaSourceId=99999)], ignore_index=True
    )  # one detection only Pitt-Google has
    rows["publish_date"] = "2026-07-10"
    rows["schema_version"] = "v11_1"
    monkeypatch.setattr(
        bulk,
        "lightcurves_pittgoogle",
        lambda ids, **k: rows[bulk.LIGHTCURVE_COLUMNS + bulk.LOCATION_COLUMNS],
    )
    from lenssn.partb import pittgoogle

    monkeypatch.setattr(
        pittgoogle,
        "discover_table_windows",
        lambda config, **k: {"alerts_v11_1": ("2026-07-09", "2026-11-10")},
    )
    stats = bulk.download_full_alerts(
        setb(3),
        config=cfg,
        out_dir=tmp_path,
        route="fink",
        lightcurve_route="pittgoogle",
        broker=broker,
        progress=False,
    )
    assert stats["lightcurve_route"] == "pittgoogle" and stats["stamp_route"] == "fink"
    assert stats["detections"] == 7, "the longer Pitt-Google list is used"
    assert stats["stamps"]["requested"] == 7
    assert (tmp_path / "lightcurves_pittgoogle.parquet").is_file()


def test_no_test_here_reaches_a_real_broker(cfg: PipelineConfig, tmp_path: Path) -> None:
    """Every stand-in Fink run in this file names ``lightcurve_route``.

    The detection list defaults to Pitt-Google, so a call without it would
    issue a real BigQuery query.
    """
    source = Path(__file__).read_text()
    for block in source.split("download_full_alerts(")[1:]:
        call = block[: block.index(")")]
        if 'route="fink"' in call:
            assert 'lightcurve_route="fink"' in call or "lightcurve_route=" in call, (
                "a fake-broker run must name lightcurve_route, or it hits BigQuery"
            )


def test_a_broker_with_no_image_is_counted_not_swallowed(
    cfg: PipelineConfig, tmp_path: Path
) -> None:
    """Fink answers an unknown alert with an empty body; it is counted with a reason."""

    class Empty(_Fink):
        def fetch_cutouts(self, dia_source_id: int) -> CutoutSet:
            return CutoutSet(dia_source_id, None, None, None, source="fink")

    stats = bulk.download_full_alerts(
        setb(2),
        config=cfg,
        out_dir=tmp_path,
        route="fink",
        lightcurve_route="fink",
        broker=Empty(),
        progress=False,
    )
    assert stats["stamps"]["written"] == 0 and stats["stamps"]["failed"] == 4
    assert stats["stamps"]["failure_reasons"] == {"broker has no image for this alert": 4}
