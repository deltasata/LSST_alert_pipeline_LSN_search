"""The pair search: geometry, the time criterion, and recovery of injected synthetic pairs.

Everything runs offline. No credentials, no network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from lenssn import stage3_pairs, synthetic
from lenssn.config import PipelineConfig, load_config
from lenssn.stage3_pairs import PAIR_COLUMNS

BACKENDS = ["local", "duckdb"]


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


def pair_keys(frame: pd.DataFrame) -> set[tuple[int, int]]:
    return {
        (int(a), int(b)) for a, b in zip(frame["object_id_1"], frame["object_id_2"], strict=True)
    }


EMPTY_POOL = pd.DataFrame(
    {
        "diaObjectId": pd.Series(dtype="int64"),
        "ra": pd.Series(dtype="float64"),
        "dec": pd.Series(dtype="float64"),
        "firstDiaSourceMjdTai": pd.Series(dtype="float64"),
        "lastDiaSourceMjdTai": pd.Series(dtype="float64"),
        "nDiaSources": pd.Series(dtype="int64"),
        "healpix9": pd.Series(dtype="int64"),
    }
)


def two_objects(*, separation_arcsec: float, time_gap_days: float) -> pd.DataFrame:
    """Two objects at a given separation and interval gap."""
    frame, _ = synthetic.inject_pair(
        EMPTY_POOL,
        separation_arcsec=separation_arcsec,
        time_gap_days=time_gap_days,
        object_id=1,
    )
    return frame


# --------------------------------------------------------------------------
# HEALPix neighbour logic
# --------------------------------------------------------------------------


def test_order_9_pixels_are_much_larger_than_the_search_radius(cfg: PipelineConfig) -> None:
    """A pixel and its 8 neighbours hold every pair only if the pixel is far wider than the radius."""
    scale = stage3_pairs.pixel_scale_arcsec(cfg.pair_search.healpix_nside)
    assert scale == pytest.approx(412.3, abs=1.0)  # 6.871 arcmin
    assert scale > 20 * cfg.pair_search.radius_arcsec


def test_neighbour_set_is_the_pixel_plus_eight() -> None:
    pixels = np.array([1744516], dtype="int64")
    expanded = stage3_pairs.neighbour_pixels(pixels, nside=512)
    assert expanded.shape == (1, 9)
    assert expanded[0, 0] == 1744516  # the pixel itself
    assert len(set(expanded[0].tolist())) == 9


def test_neighbour_set_includes_self_which_is_where_most_pairs_live() -> None:
    """A companion within 10" is almost always in the same 6.9' pixel."""
    frame = two_objects(separation_arcsec=3.0, time_gap_days=0.0)
    assert frame["healpix9"].nunique() == 1


def test_empty_input_gives_empty_neighbour_set() -> None:
    assert stage3_pairs.neighbour_pixels(np.array([], dtype="int64"), nside=512).shape == (0, 9)


def test_candidate_pixel_map_is_nine_rows_per_candidate(cfg: PipelineConfig) -> None:
    field = synthetic.make_field(5, seed=1)
    mapping = stage3_pairs.candidate_pixel_map(field, cfg)
    assert len(mapping) <= 9 * len(field)
    assert set(mapping["diaObjectId"]) == set(field["diaObjectId"])
    assert (mapping["healpix9"] >= 0).all()


def test_candidate_pixel_map_on_empty_input(cfg: PipelineConfig) -> None:
    empty = synthetic.make_field(3, seed=1).iloc[:0]
    assert stage3_pairs.candidate_pixel_map(empty, cfg).empty


# --------------------------------------------------------------------------
# geometry: recovered at 3", rejected outside the configured radius
# --------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_recovers_a_pair_at_3_arcsec(cfg: PipelineConfig, backend: str) -> None:
    frame = two_objects(separation_arcsec=3.0, time_gap_days=0.0)
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert len(pairs) == 1
    assert pairs["separation_arcsec"].iloc[0] == pytest.approx(3.0, abs=0.01)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rejects_a_pair_outside_the_configured_radius(cfg: PipelineConfig, backend: str) -> None:
    """A pair 2" beyond the configured radius is rejected."""
    outside = cfg.pair_search.radius_arcsec + 2.0
    frame = two_objects(separation_arcsec=outside, time_gap_days=0.0)
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert pairs.empty


@pytest.mark.parametrize("backend", BACKENDS)
def test_eight_arcsec_is_kept_at_the_configured_ten(cfg: PipelineConfig, backend: str) -> None:
    """With the shipped 10" radius, a pair at 8" is kept."""
    frame = two_objects(separation_arcsec=8.0, time_gap_days=0.0)
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert len(pairs) == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_rejects_below_the_lower_radius_bound(cfg: PipelineConfig, backend: str) -> None:
    """A configured lower bound drops pairs closer than it."""
    floored = cfg.model_copy(deep=True)
    floored.pair_search.radius_arcsec_min = 0.5
    frame = two_objects(separation_arcsec=0.2, time_gap_days=0.0)
    pairs = stage3_pairs.find_pairs(frame, frame, config=floored, backend=backend)  # type: ignore[arg-type]
    assert pairs.empty
    kept = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert len(kept) == 1, "with the shipped bound of 0 the 0.2 arcsec pair is kept"


@pytest.mark.parametrize("backend", BACKENDS)
def test_separation_is_great_circle_not_flat_sky(cfg: PipelineConfig, backend: str) -> None:
    """At dec = 60 deg a plain difference in RA is wrong by a factor of two."""
    coord_a = SkyCoord(ra=10.0 * u.deg, dec=60.0 * u.deg)
    coord_b = coord_a.directional_offset_by(90 * u.deg, 4.0 * u.arcsec)
    frame = synthetic.add_healpix(
        pd.DataFrame(
            {
                "diaObjectId": np.array([1, 2], dtype="int64"),
                "ra": [coord_a.ra.deg, coord_b.ra.deg],
                "dec": [coord_a.dec.deg, coord_b.dec.deg],
                "firstDiaSourceMjdTai": [60000.0, 60000.0],
                "lastDiaSourceMjdTai": [60010.0, 60010.0],
                "nDiaSources": np.array([3, 3], dtype="int64"),
            }
        )
    )
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert len(pairs) == 1
    assert pairs["separation_arcsec"].iloc[0] == pytest.approx(4.0, abs=0.02)


@pytest.mark.parametrize("backend", BACKENDS)
def test_pair_straddling_the_ra_zero_meridian(cfg: PipelineConfig, backend: str) -> None:
    """A pair on either side of RA = 0 is found at its true separation."""
    coord_a = SkyCoord(ra=359.9995 * u.deg, dec=0.0 * u.deg)
    coord_b = coord_a.directional_offset_by(90 * u.deg, 3.0 * u.arcsec)
    frame = synthetic.add_healpix(
        pd.DataFrame(
            {
                "diaObjectId": np.array([1, 2], dtype="int64"),
                "ra": [coord_a.ra.deg, coord_b.ra.deg % 360.0],
                "dec": [coord_a.dec.deg, coord_b.dec.deg],
                "firstDiaSourceMjdTai": [60000.0, 60000.0],
                "lastDiaSourceMjdTai": [60010.0, 60010.0],
                "nDiaSources": np.array([3, 3], dtype="int64"),
            }
        )
    )
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert len(pairs) == 1
    assert pairs["separation_arcsec"].iloc[0] == pytest.approx(3.0, abs=0.02)


# --------------------------------------------------------------------------
# the temporal criterion
# --------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_keeps_a_pair_inside_the_time_window(cfg: PipelineConfig, backend: str) -> None:
    frame = two_objects(separation_arcsec=3.0, time_gap_days=90.0)
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert len(pairs) == 1
    assert pairs["time_gap_days"].iloc[0] == pytest.approx(90.0, abs=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rejects_a_pair_outside_the_time_window(cfg: PipelineConfig, backend: str) -> None:
    frame = two_objects(separation_arcsec=3.0, time_gap_days=150.0)
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert pairs.empty


@pytest.mark.parametrize("backend", BACKENDS)
def test_overlapping_histories_give_gap_zero_and_are_kept(
    cfg: PipelineConfig, backend: str
) -> None:
    """Overlapping ranges have gap 0, although their last epochs differ by 155 days."""
    coord_a = SkyCoord(ra=150.0 * u.deg, dec=2.0 * u.deg)
    coord_b = coord_a.directional_offset_by(45 * u.deg, 3.0 * u.arcsec)
    frame = synthetic.add_healpix(
        pd.DataFrame(
            {
                "diaObjectId": np.array([1, 2], dtype="int64"),
                "ra": [coord_a.ra.deg, coord_b.ra.deg],
                "dec": [coord_a.dec.deg, coord_b.dec.deg],
                "firstDiaSourceMjdTai": [60100.0, 60300.0],
                "lastDiaSourceMjdTai": [60465.0, 60310.0],
                "nDiaSources": np.array([40, 5], dtype="int64"),
            }
        )
    )
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert len(pairs) == 1
    assert pairs["time_gap_days"].iloc[0] == 0.0
    # A difference of last epochs would have rejected the pair.
    assert abs(60465.0 - 60310.0) > cfg.pair_search.time_gap_days_max


# --------------------------------------------------------------------------
# self-pairs and symmetry
# --------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_no_object_pairs_with_itself(cfg: PipelineConfig, backend: str) -> None:
    field = synthetic.make_field(30, seed=3)
    pairs = stage3_pairs.find_pairs(field, field, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert (pairs["object_id_1"] != pairs["object_id_2"]).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_symmetric_pairs_are_deduplicated(cfg: PipelineConfig, backend: str) -> None:
    """Both members are candidates, so the join produces (A,B) and (B,A)."""
    frame = two_objects(separation_arcsec=3.0, time_gap_days=0.0)
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert len(pairs) == 1
    assert pairs["object_id_1"].iloc[0] < pairs["object_id_2"].iloc[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_columns_are_oriented_with_the_ids(cfg: PipelineConfig, backend: str) -> None:
    """ra_1 describes object_id_1, whichever side of the join it came from."""
    frame = two_objects(separation_arcsec=3.0, time_gap_days=0.0)
    pairs = stage3_pairs.find_pairs(frame, frame, config=cfg, backend=backend)  # type: ignore[arg-type]
    row = pairs.iloc[0]
    source = frame.set_index("diaObjectId")
    assert row["ra_1"] == pytest.approx(source.loc[int(row["object_id_1"]), "ra"])
    assert row["ra_2"] == pytest.approx(source.loc[int(row["object_id_2"]), "ra"])
    assert row["first_mjd_1"] == pytest.approx(
        source.loc[int(row["object_id_1"]), "firstDiaSourceMjdTai"]
    )


# --------------------------------------------------------------------------
# candidates against the unfiltered pool
# --------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_companion_absent_from_the_candidate_set_is_still_found(
    cfg: PipelineConfig, backend: str
) -> None:
    """A companion that failed the candidate filter is found in the unfiltered pool."""
    frame = two_objects(separation_arcsec=3.0, time_gap_days=10.0)
    candidates = frame.iloc[[0]]  # only image A passed the filter
    pool = frame  # the pool still contains image B

    pairs = stage3_pairs.find_pairs(candidates, pool, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert len(pairs) == 1

    both_filtered = stage3_pairs.find_pairs(candidates, candidates, config=cfg, backend=backend)  # type: ignore[arg-type]
    assert both_filtered.empty


# --------------------------------------------------------------------------
# backend agreement
# --------------------------------------------------------------------------


def test_local_and_duckdb_agree_on_a_realistic_field(cfg: PipelineConfig) -> None:
    """The in-memory search and the SQL search return the same pairs."""
    pool, _ = synthetic.make_dataset(n_field=300, seed=11)
    local = stage3_pairs.find_pairs(pool, pool, config=cfg, backend="local")
    duck = stage3_pairs.find_pairs(pool, pool, config=cfg, backend="duckdb")

    assert pair_keys(local) == pair_keys(duck)
    pd.testing.assert_frame_equal(
        local[PAIR_COLUMNS].reset_index(drop=True),
        duck[PAIR_COLUMNS].reset_index(drop=True),
        check_dtype=False,
        atol=1e-6,
    )


# --------------------------------------------------------------------------
# end-to-end recovery
# --------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_recovers_exactly_the_injected_pairs_that_should_survive(
    cfg: PipelineConfig, backend: str
) -> None:
    """Six pairs injected on either side of the thresholds; exactly those inside return."""
    pool, truth = synthetic.make_dataset(n_field=400, seed=7)
    floored = cfg.model_copy(deep=True)
    floored.pair_search.radius_arcsec_min = 0.5
    for config, n_expected in ((floored, 3), (cfg, 4)):
        expected = synthetic.expected_recoveries(
            truth,
            radius_arcsec_min=config.pair_search.radius_arcsec_min,
            radius_arcsec=config.pair_search.radius_arcsec,
            time_gap_days_max=config.pair_search.time_gap_days_max,
        )
        assert len(expected) == n_expected  # checks the synthetic data itself

        pairs = stage3_pairs.find_pairs(pool, pool, config=config, backend=backend)  # type: ignore[arg-type]
        assert pair_keys(pairs) == expected


def test_recovery_reports_the_injected_separations_accurately(cfg: PipelineConfig) -> None:
    pool, truth = synthetic.make_dataset(n_field=200, seed=5)
    pairs = stage3_pairs.find_pairs(pool, pool, config=cfg, backend="local")
    by_key = {
        (int(a), int(b)): (s, g)
        for a, b, s, g in zip(
            pairs["object_id_1"],
            pairs["object_id_2"],
            pairs["separation_arcsec"],
            pairs["time_gap_days"],
            strict=True,
        )
    }
    for injected in truth:
        if injected.key in by_key:
            separation, gap = by_key[injected.key]
            assert separation == pytest.approx(injected.separation_arcsec, abs=0.02)
            assert gap == pytest.approx(injected.time_gap_days, abs=1e-6)


def test_the_synthetic_field_contains_no_accidental_pairs(cfg: PipelineConfig) -> None:
    """The synthetic field has no chance pairs, so the recovery test counts only injections."""
    field = synthetic.make_field(400, seed=7)
    assert stage3_pairs.find_pairs(field, field, config=cfg, backend="local").empty


# --------------------------------------------------------------------------
# edges and ergonomics
# --------------------------------------------------------------------------


def test_empty_candidates_give_empty_pairs(cfg: PipelineConfig) -> None:
    field = synthetic.make_field(10, seed=2)
    pairs = stage3_pairs.find_pairs(field.iloc[:0], field, config=cfg, backend="local")
    assert pairs.empty
    assert list(pairs.columns) == PAIR_COLUMNS


def test_unknown_backend_is_rejected(cfg: PipelineConfig) -> None:
    field = synthetic.make_field(5, seed=2)
    with pytest.raises(ValueError, match="unknown backend"):
        stage3_pairs.find_pairs(field, field, config=cfg, backend="postgres")  # type: ignore[arg-type]


def test_bigquery_backend_says_which_step_it_belongs_to(cfg: PipelineConfig) -> None:
    field = synthetic.make_field(5, seed=2)
    with pytest.raises(NotImplementedError, match="not implemented"):
        stage3_pairs.find_pairs(field, field, config=cfg, backend="bigquery")


def test_omitting_the_pool_warns(cfg: PipelineConfig, caplog: pytest.LogCaptureFixture) -> None:
    """Without a pool the candidates are compared with themselves, and a warning says so."""
    field = synthetic.make_field(5, seed=2)
    with caplog.at_level("WARNING"):
        stage3_pairs.find_pairs(field, config=cfg, backend="local")
    assert "unfiltered pool" in caplog.text


def test_multiplicity_counts_companions(cfg: PipelineConfig) -> None:
    pool, _ = synthetic.make_dataset(n_field=200, seed=7)
    pairs = stage3_pairs.find_pairs(pool, pool, config=cfg, backend="local")
    counts = stage3_pairs.multiplicity(pairs)
    assert counts.sum() == 2 * len(pairs)


def test_sql_file_has_no_select_star() -> None:
    assert "select *" not in stage3_pairs.load_sql().lower()


# --------------------------------------------------------------------------
# find_pairs_via_pool rebuilds intervals
# --------------------------------------------------------------------------


class _ConePool:
    """A cone-only provider that returns one epoch per object, as Fink's cone search does."""

    name = "cone-only"

    def __init__(self, frame: pd.DataFrame, *, complete: bool, histories: dict | None = None):
        from lenssn.pools import PoolCapabilities

        self.capabilities = PoolCapabilities(
            bulk_window=False, cone=True, intervals_complete=complete
        )
        self._frame = frame
        self._histories = histories or {}
        self.rebuilt = False

    def fetch_cone(
        self, ra: float, dec: float, radius_arcsec: float, *, limit: int | None = None
    ) -> pd.DataFrame:
        return self._frame

    def rebuild_intervals(self, pool: pd.DataFrame) -> pd.DataFrame:
        self.rebuilt = True
        out = pool.copy()
        for oid, (first, last, n) in self._histories.items():
            mask = out["diaObjectId"] == oid
            out.loc[mask, "firstDiaSourceMjdTai"] = first
            out.loc[mask, "lastDiaSourceMjdTai"] = last
            out.loc[mask, "nDiaSources"] = n
        return out


def _collapsed_pair(cfg: PipelineConfig) -> pd.DataFrame:
    """Two nearby objects, each reduced to a single epoch."""
    frame = two_objects(separation_arcsec=3.0, time_gap_days=0.0)
    frame = frame.copy()
    frame["firstDiaSourceMjdTai"] = [60000.0, 60300.0]
    frame["lastDiaSourceMjdTai"] = [60000.0, 60300.0]
    frame["nDiaSources"] = [1, 1]
    return frame


def test_via_pool_rebuilds_intervals_when_declared_incomplete(cfg: PipelineConfig) -> None:
    """Single epochs 300 d apart are rejected; the rebuilt ranges overlap and the pair is kept."""
    frame = _collapsed_pair(cfg)
    ids = frame["diaObjectId"].tolist()
    histories = {ids[0]: (60000.0, 60400.0, 12), ids[1]: (60300.0, 60310.0, 5)}

    without = stage3_pairs.find_pairs_via_pool(frame, _ConePool(frame, complete=True), config=cfg)
    assert without.empty  # 300 d apparent gap exceeds the 100 d window

    source = _ConePool(frame, complete=False, histories=histories)
    with_rebuild = stage3_pairs.find_pairs_via_pool(frame, source, config=cfg)
    assert source.rebuilt
    assert len(with_rebuild) == 1
    assert with_rebuild["time_gap_days"].iloc[0] == 0.0


def test_via_pool_does_not_rebuild_when_intervals_are_complete(cfg: PipelineConfig) -> None:
    frame = two_objects(separation_arcsec=3.0, time_gap_days=0.0)
    source = _ConePool(frame, complete=True)
    stage3_pairs.find_pairs_via_pool(frame, source, config=cfg)
    assert not source.rebuilt


def test_via_pool_candidates_adopt_the_corrected_intervals(cfg: PipelineConfig) -> None:
    """The candidates use the rebuilt intervals too, not only the pool."""
    frame = _collapsed_pair(cfg)
    ids = frame["diaObjectId"].tolist()
    histories = {ids[0]: (60000.0, 60400.0, 12), ids[1]: (60300.0, 60310.0, 5)}
    source = _ConePool(frame, complete=False, histories=histories)
    pairs = stage3_pairs.find_pairs_via_pool(frame.iloc[[0]], source, config=cfg)
    assert len(pairs) == 1
    assert pairs["time_gap_days"].iloc[0] == 0.0


def test_via_pool_warns_when_rebuild_is_promised_but_absent(
    cfg: PipelineConfig, caplog: pytest.LogCaptureFixture
) -> None:
    """A provider with incomplete intervals and no way to rebuild them gets a warning."""

    class _NoRebuild(_ConePool):
        rebuild_intervals = None  # type: ignore[assignment]

    frame = two_objects(separation_arcsec=3.0, time_gap_days=0.0)
    with caplog.at_level("WARNING"):
        stage3_pairs.find_pairs_via_pool(frame, _NoRebuild(frame, complete=False), config=cfg)
    assert "no rebuild_intervals" in caplog.text
