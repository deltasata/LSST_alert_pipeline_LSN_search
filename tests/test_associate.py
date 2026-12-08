"""Space-time association: two spatial methods, one temporal rule, grouping.

The spatial test works on object positions (``object``) or on any pair of
alerts (``alert``); the temporal test compares observing ranges; links are
grouped transitively.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from lenssn import associate
from lenssn.associate import GROUP_COLUMNS
from lenssn.config import PipelineConfig, load_config


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


def offset(ra: float, dec: float, arcsec: float, pa: float = 90.0) -> tuple[float, float]:
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).directional_offset_by(
        pa * u.deg, arcsec * u.arcsec
    )
    return float(c.ra.deg), float(c.dec.deg)


def objects(spec: dict[int, tuple[float, float, float, float]]) -> pd.DataFrame:
    """{id: (ra, dec, first_mjd, last_mjd)} -> object table."""
    return pd.DataFrame(
        [
            {
                "diaObjectId": oid,
                "ra": ra,
                "dec": dec,
                "firstDiaSourceMjdTai": first,
                "lastDiaSourceMjdTai": last,
            }
            for oid, (ra, dec, first, last) in spec.items()
        ]
    )


def alerts(spec: dict[int, list[tuple[float, float, float]]]) -> pd.DataFrame:
    """{id: [(ra, dec, mjd), ...]} -> alert table."""
    return pd.DataFrame(
        [
            {"diaObjectId": oid, "ra": ra, "dec": dec, "midpointMjdTai": mjd}
            for oid, points in spec.items()
            for ra, dec, mjd in points
        ]
    )


# --------------------------------------------------------------------------
# temporal: the companion's last alert against the Set A object's first
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first_x", "last_y", "expected"),
    [
        (100.0, 40.0, 60.0),  # companion last seen 60 d before X's first alert
        (100.0, 100.0, 0.0),  # on the same day
        (100.0, 300.0, 0.0),  # companion still seen after X's first alert
    ],
)
def test_companion_gap_is_first_of_x_minus_last_of_y(
    first_x: float, last_y: float, expected: float
) -> None:
    assert associate.companion_gap_days(first_x, last_y) == pytest.approx(expected)


def test_companion_seen_within_the_lookback_associates(cfg: PipelineConfig) -> None:
    """Companion last seen 70 d before the Set A object's first alert: kept."""
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects({1: (ra, dec, 60100.0, 60150.0), 2: (p2[0], p2[1], 60000.0, 60030.0)})
    setb, links = associate.associate(table, config=cfg, method="object", anchors={1})
    assert len(links) == 1
    assert links["time_gap_days"].iloc[0] == pytest.approx(70.0)
    assert len(setb) == 1 and setb.iloc[0]["n_objects"] == 2


def test_companion_seen_only_before_the_lookback_does_not_associate(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects({1: (ra, dec, 60400.0, 60450.0), 2: (p2[0], p2[1], 60000.0, 60050.0)})
    setb, links = associate.associate(table, config=cfg, method="object", anchors={1})
    assert links.empty
    assert len(setb) == 1 and not setb["is_matched"].any()


def test_companion_seen_long_after_the_set_a_object_associates(cfg: PipelineConfig) -> None:
    """No limit after X's first alert other than T2: 950 d later is kept."""
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects({1: (ra, dec, 60000.0, 60050.0), 2: (p2[0], p2[1], 61000.0, 61010.0)})
    _, links = associate.associate(table, config=cfg, method="object", anchors={1})
    assert len(links) == 1 and links["time_gap_days"].iloc[0] == 0.0


def test_two_set_a_objects_pass_if_either_way_round_passes(cfg: PipelineConfig) -> None:
    """Both in Set A: object 2 has an alert after object 1's first one, so kept."""
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects({1: (ra, dec, 60000.0, 60010.0), 2: (p2[0], p2[1], 61000.0, 61010.0)})
    _, links = associate.associate(table, config=cfg, method="object", anchors={1, 2})
    assert len(links) == 1 and links["time_gap_days"].iloc[0] == 0.0


def test_sparse_epochs_inside_overlapping_ranges_still_associate(cfg: PipelineConfig) -> None:
    """Overlapping ranges have gap 0, however far apart the nearest alerts are.

    A is active over days 0-100 with alerts only at the ends; B has one alert
    at day 50.
    """
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects({1: (ra, dec, 60000.0, 60100.0), 2: (p2[0], p2[1], 60050.0, 60050.0)})
    setb, links = associate.associate(table, config=cfg, method="object")
    assert len(links) == 1
    assert links["time_gap_days"].iloc[0] == 0.0
    assert setb.iloc[0]["n_objects"] == 2


def test_spatially_close_but_temporally_far_is_rejected(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 1.0)
    table = objects({1: (ra, dec, 61000.0, 61010.0), 2: (p2[0], p2[1], 60000.0, 60010.0)})
    _, links = associate.associate(table, config=cfg, method="object", anchors={1})
    assert links.empty


# --------------------------------------------------------------------------
# spatial method 1: object position
# --------------------------------------------------------------------------


def test_object_method_links_close_positions(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects({1: (ra, dec, 60000.0, 60010.0), 2: (p2[0], p2[1], 60005.0, 60015.0)})
    links = associate.spatial_links(table, method="object", radius_arcsec=10.0)
    assert len(links) == 1
    assert links["separation_arcsec"].iloc[0] == pytest.approx(3.0, abs=0.01)


def test_object_method_rejects_beyond_radius(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 25.0)
    table = objects({1: (ra, dec, 60000.0, 60010.0), 2: (p2[0], p2[1], 60005.0, 60015.0)})
    assert associate.spatial_links(table, method="object", radius_arcsec=10.0).empty


def test_object_method_respects_the_lower_bound(cfg: PipelineConfig) -> None:
    """Below 0.5" two objects are one source split by the association."""
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 0.2)
    table = objects({1: (ra, dec, 60000.0, 60010.0), 2: (p2[0], p2[1], 60005.0, 60015.0)})
    assert associate.spatial_links(
        table, method="object", radius_arcsec=10.0, radius_arcsec_min=0.5
    ).empty


def test_object_method_needs_no_photometry(cfg: PipelineConfig) -> None:
    """Method 1 needs object positions only, no alert table."""
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects({1: (ra, dec, 60000.0, 60010.0), 2: (p2[0], p2[1], 60005.0, 60015.0)})
    setb, _ = associate.associate(table, photometry=None, config=cfg, method="object")
    assert setb.iloc[0]["n_objects"] == 2


# --------------------------------------------------------------------------
# spatial method 2: any alert against any alert
# --------------------------------------------------------------------------


def test_alert_method_links_via_a_single_close_alert_pair(cfg: PipelineConfig) -> None:
    """The object positions are far apart; one pair of alerts is close."""
    ra, dec = 150.0, 2.0
    far = offset(ra, dec, 40.0)
    near = offset(ra, dec, 2.0)

    table = objects({1: (ra, dec, 60000.0, 60010.0), 2: (far[0], far[1], 60005.0, 60015.0)})
    photometry = alerts(
        {
            1: [(ra, dec, 60000.0)],
            2: [(far[0], far[1], 60005.0), (near[0], near[1], 60006.0)],
        }
    )

    by_object = associate.spatial_links(table, photometry, method="object", radius_arcsec=10.0)
    by_alert = associate.spatial_links(table, photometry, method="alert", radius_arcsec=10.0)
    assert by_object.empty, "series positions are 40 arcsec apart"
    assert len(by_alert) == 1, "but one alert pair is 2 arcsec apart"


def test_alert_method_is_never_stricter_than_object_method(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects({1: (ra, dec, 60000.0, 60010.0), 2: (p2[0], p2[1], 60005.0, 60015.0)})
    photometry = alerts({1: [(ra, dec, 60000.0)], 2: [(p2[0], p2[1], 60005.0)]})

    by_object = associate.spatial_links(table, photometry, method="object", radius_arcsec=10.0)
    by_alert = associate.spatial_links(table, photometry, method="alert", radius_arcsec=10.0)
    object_pairs = set(zip(by_object.object_id_1, by_object.object_id_2, strict=True))
    alert_pairs = set(zip(by_alert.object_id_1, by_alert.object_id_2, strict=True))
    assert object_pairs <= alert_pairs


def test_alert_method_keeps_the_tightest_separation(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    close = offset(ra, dec, 2.0)
    loose = offset(ra, dec, 8.0)
    table = objects({1: (ra, dec, 60000.0, 60010.0), 2: (loose[0], loose[1], 60005.0, 60015.0)})
    photometry = alerts(
        {1: [(ra, dec, 60000.0)], 2: [(loose[0], loose[1], 60005.0), (close[0], close[1], 60006.0)]}
    )
    links = associate.spatial_links(table, photometry, method="alert", radius_arcsec=10.0)
    assert links["separation_arcsec"].iloc[0] == pytest.approx(2.0, abs=0.02)


def test_alerts_of_one_object_never_link_it_to_itself(cfg: PipelineConfig) -> None:
    photometry = alerts({1: [(150.0, 2.0, 60000.0), (150.0, 2.0, 60001.0)]})
    table = objects({1: (150.0, 2.0, 60000.0, 60001.0)})
    assert associate.spatial_links(table, photometry, method="alert", radius_arcsec=10.0).empty


def test_alert_method_still_applies_the_temporal_rule(cfg: PipelineConfig) -> None:
    """A pair close in position under Method 2 is still rejected on time."""
    ra, dec = 150.0, 2.0
    near = offset(ra, dec, 2.0)
    table = objects({1: (ra, dec, 61000.0, 61010.0), 2: (near[0], near[1], 60000.0, 60010.0)})
    photometry = alerts({1: [(ra, dec, 61000.0)], 2: [(near[0], near[1], 60000.0)]})
    _, links = associate.associate(table, photometry, config=cfg, method="alert", anchors={1})
    assert links.empty, "companion last seen ~990 d before the Set A object's first alert"


def test_alert_method_requires_photometry(cfg: PipelineConfig) -> None:
    table = objects({1: (150.0, 2.0, 60000.0, 60010.0)})
    with pytest.raises(ValueError, match="needs a photometry table"):
        associate.spatial_links(table, None, method="alert", radius_arcsec=10.0)


def test_unknown_method_is_rejected(cfg: PipelineConfig) -> None:
    table = objects({1: (150.0, 2.0, 60000.0, 60010.0)})
    with pytest.raises(ValueError, match="method must be one of"):
        associate.spatial_links(table, method="telepathy", radius_arcsec=10.0)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# grouping
# --------------------------------------------------------------------------


def test_a_links_b_links_c_is_one_group_of_three(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 4.0, pa=0.0)
    p3 = offset(ra, dec, 4.0, pa=180.0)
    table = objects(
        {
            1: (ra, dec, 60000.0, 60010.0),
            2: (p2[0], p2[1], 60005.0, 60015.0),
            3: (p3[0], p3[1], 60008.0, 60018.0),
        }
    )
    setb, _ = associate.associate(table, config=cfg, method="object")
    assert len(setb) == 1
    assert setb.iloc[0]["n_objects"] == 3
    assert setb.iloc[0]["dia_object_ids"] == "1,2,3"


def test_unmatched_objects_are_singleton_rows(cfg: PipelineConfig) -> None:
    table = objects({7: (150.0, 2.0, 60000.0, 60010.0), 8: (10.0, -30.0, 60000.0, 60010.0)})
    setb, _ = associate.associate(table, config=cfg, method="object")
    assert len(setb) == 2
    assert not setb["is_matched"].any()
    assert set(setb["dia_object_ids"]) == {"7", "8"}


def test_every_object_appears_exactly_once(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects(
        {
            1: (ra, dec, 60000.0, 60010.0),
            2: (p2[0], p2[1], 60005.0, 60015.0),
            9: (10.0, -30.0, 60000.0, 60010.0),
        }
    )
    setb, _ = associate.associate(table, config=cfg, method="object")
    members = associate.member_objects(setb)
    assert len(members) == 3
    assert members["diaObjectId"].nunique() == 3
    assert int(setb["n_objects"].sum()) == 3


def test_group_carries_time_delay_and_separation(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 5.0)
    table = objects({1: (ra, dec, 60150.0, 60200.0), 2: (p2[0], p2[1], 60080.0, 60120.0)})
    setb, _ = associate.associate(table, config=cfg, method="object", anchors={1})
    row = setb.iloc[0]
    assert row["min_separation_arcsec"] == pytest.approx(5.0, abs=0.02)
    assert row["max_time_gap_days"] == pytest.approx(30.0)
    assert row["spatial_method"] == "object"


def test_schema_and_empty_input(cfg: PipelineConfig) -> None:
    empty = pd.DataFrame({c: pd.Series(dtype="float64") for c in associate.OBJECT_COLUMNS})
    setb, _ = associate.associate(empty, config=cfg, method="object")
    assert setb.empty
    assert list(setb.columns) == GROUP_COLUMNS


def test_summary_counts_groups(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    table = objects(
        {
            1: (ra, dec, 60000.0, 60010.0),
            2: (p2[0], p2[1], 60005.0, 60015.0),
            9: (10.0, -30.0, 60000.0, 60010.0),
        }
    )
    setb, _ = associate.associate(table, config=cfg, method="object")
    stats = associate.summary(setb)
    assert stats["n_associations"] == 2
    assert stats["n_matched"] == 1
    assert stats["n_singletons"] == 1
    assert stats["n_objects"] == 3
    assert stats["spatial_method"] == "object"


# --------------------------------------------------------------------------
# scope: the search reaches the broker's archive, including earlier epochs
# --------------------------------------------------------------------------


def with_method(cfg: PipelineConfig, method: str) -> PipelineConfig:
    """A copy of the config with the given spatial method."""
    return cfg.model_copy(
        update={"associate": cfg.associate.model_copy(update={"spatial_method": method})}
    )


class _FakePool:
    """A broker holding objects the candidate set does not know about."""

    name = "fake"

    def __init__(self, database: pd.DataFrame, photometry: pd.DataFrame | None = None) -> None:
        from lenssn.pools.base import PoolCapabilities

        self.capabilities = PoolCapabilities(bulk_window=False, cone=True)
        self._db = database
        if photometry is None:
            # One alert at each end of every object's span, at its position.
            photometry = alerts(
                {
                    int(r.diaObjectId): [
                        (r.ra, r.dec, r.firstDiaSourceMjdTai),
                        (r.ra, r.dec, r.lastDiaSourceMjdTai),
                    ]
                    for r in database.itertuples(index=False)
                }
            )
        self._phot = photometry
        self.cone_calls: list[tuple[float, float, float]] = []
        self.history_calls: list[list[int]] = []

    def fetch_cone(
        self,
        ra: float,
        dec: float,
        radius_arcsec: float,
        *,
        limit: int | None = None,
        with_separation: bool = False,
        stop_mjd: float | None = None,
    ) -> pd.DataFrame:
        self.cone_calls.append((ra, dec, radius_arcsec))
        centre = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
        others = SkyCoord(ra=self._db.ra.to_numpy() * u.deg, dec=self._db.dec.to_numpy() * u.deg)
        separation = centre.separation(others).arcsec
        out = self._db[separation <= radius_arcsec].copy()
        if with_separation:
            out["separation_arcsec"] = separation[separation <= radius_arcsec]
        return out

    def fetch_cones(
        self,
        centres: Sequence[tuple[int, float, float]],
        radius_arcsec: float,
        *,
        with_separation: bool = True,
        stop_mjds: dict[int, float] | None = None,
        max_workers: int = 8,
        progress: bool = False,
    ) -> tuple[dict[int, pd.DataFrame], dict[str, int]]:
        results: dict[int, pd.DataFrame] = {}
        stats = {"cones": 0, "failed": 0}
        for key, ra, dec in centres:
            stats["cones"] += 1
            try:
                results[key] = self.fetch_cone(
                    ra, dec, radius_arcsec, with_separation=with_separation
                )
            except Exception:
                stats["failed"] += 1
        return results, stats

    def fetch_source_histories(self, ids: list[int], *, chunk_size: int = 1000) -> pd.DataFrame:
        self.history_calls.append([int(i) for i in ids])
        if self._phot is None:
            return pd.DataFrame(columns=associate.ALERT_COLUMNS)
        return self._phot[self._phot.diaObjectId.isin([int(i) for i in ids])].copy()


def test_search_finds_objects_outside_the_candidate_set(cfg: PipelineConfig) -> None:
    """Candidate 1 is the only input; object 2 is in the database, not the input."""
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    database = objects({1: (ra, dec, 60000.0, 60010.0), 2: (p2[0], p2[1], 60005.0, 60015.0)})
    pool = _FakePool(database)

    setb, stats = associate.associate_via_pool(
        database[database.diaObjectId == 1], pool, config=with_method(cfg, "object")
    )
    assert stats["companions_beyond_set_a"] == 1
    assert len(setb) == 1 and setb.iloc[0]["dia_object_ids"] == "1,2"
    # One member is from Set A, one from the pool only.
    assert setb.iloc[0]["n_from_set_a"] == 1
    assert setb.iloc[0]["n_pool_only"] == 1


def test_search_finds_a_companion_from_the_past_season(cfg: PipelineConfig) -> None:
    """A companion active 60 d before the candidate is inside the 100 d window and is linked."""
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    database = objects({1: (ra, dec, 60200.0, 60210.0), 2: (p2[0], p2[1], 60100.0, 60140.0)})
    pool = _FakePool(database)
    setb, _ = associate.associate_via_pool(
        database[database.diaObjectId == 1], pool, config=with_method(cfg, "object")
    )
    assert len(setb) == 1
    assert setb.iloc[0]["n_objects"] == 2
    assert setb.iloc[0]["max_time_gap_days"] == pytest.approx(60.0)


def test_method1_cones_at_exactly_the_radius(cfg: PipelineConfig) -> None:
    """Method 1 searches at exactly the radius: the search circle is the criterion."""
    database = objects({1: (150.0, 2.0, 60000.0, 60010.0), 2: (151.0, 2.0, 60000.0, 60010.0)})
    pool = _FakePool(database)
    associate.associate_via_pool(database, pool, config=with_method(cfg, "object"))
    assert len(pool.cone_calls) == 2
    assert pool.cone_calls[0][2] == pytest.approx(cfg.pair_search.radius_arcsec)


def test_method2_cones_at_radius_plus_buffer(cfg: PipelineConfig) -> None:
    """Method 2 searches at the radius plus the buffer, so that no alert pair is missed."""
    database = objects({1: (150.0, 2.0, 60000.0, 60010.0)})
    photometry = alerts({1: [(150.0, 2.0, 60000.0)]})
    pool = _FakePool(database, photometry)
    associate.associate_via_pool(database, pool, config=with_method(cfg, "alert"))
    assert pool.cone_calls[0][2] == pytest.approx(
        cfg.pair_search.radius_arcsec + cfg.associate.alert_buffer_arcsec
    )


def test_buffer_widens_retrieval_not_the_cut(cfg: PipelineConfig) -> None:
    """An object retrieved inside the buffer but beyond the radius is not linked."""
    ra, dec = 150.0, 2.0
    far = offset(ra, dec, cfg.pair_search.radius_arcsec + 1.0)  # inside the 2" buffer
    database = objects({1: (ra, dec, 60000.0, 60010.0), 2: (far[0], far[1], 60005.0, 60015.0)})
    photometry = alerts({1: [(ra, dec, 60000.0)], 2: [(far[0], far[1], 60005.0)]})
    pool = _FakePool(database, photometry)
    setb, stats = associate.associate_via_pool(
        database[database.diaObjectId == 1], pool, config=with_method(cfg, "alert")
    )
    assert stats["companions_beyond_set_a"] == 1  # retrieved
    assert not setb["is_matched"].any()  # but not linked


def test_links_between_two_pool_objects_are_not_recorded(cfg: PipelineConfig) -> None:
    """Only associations with a Set A object are kept.

    Objects 2 and 3 are close to each other, but neither is in Set A nor
    within the radius of candidate 1, so they form no group.
    """
    ra, dec = 150.0, 2.0
    b = offset(ra, dec, 60.0)  # far from the candidate
    c = offset(b[0], b[1], 3.0)  # but close to each other
    database = objects(
        {
            1: (ra, dec, 60000.0, 60010.0),
            2: (b[0], b[1], 60000.0, 60010.0),
            3: (c[0], c[1], 60000.0, 60010.0),
        }
    )
    # The pool holds 2 and 3, so only the Set A rule prevents a 2-3 link.
    pool = _FakePool(database)
    setb, _ = associate.associate_via_pool(
        database[database.diaObjectId == 1], pool, config=with_method(cfg, "object")
    )
    assert not setb["is_matched"].any()


def test_a_failed_cone_does_not_lose_the_run(cfg: PipelineConfig) -> None:
    database = objects({1: (150.0, 2.0, 60000.0, 60010.0), 2: (151.0, 2.0, 60000.0, 60010.0)})

    class _Flaky(_FakePool):
        def fetch_cone(self, ra, dec, radius_arcsec, **kwargs):  # type: ignore[no-untyped-def]
            if ra > 150.5:
                raise RuntimeError("boom")
            return super().fetch_cone(ra, dec, radius_arcsec, **kwargs)

    setb, stats = associate.associate_via_pool(database, _Flaky(database), config=cfg)
    assert stats["failed"] == 1
    assert len(setb) == 2


def test_alert_method_via_pool_fetches_histories(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    database = objects({1: (ra, dec, 60000.0, 60010.0), 2: (p2[0], p2[1], 60005.0, 60015.0)})
    photometry = alerts({1: [(ra, dec, 60000.0)], 2: [(p2[0], p2[1], 60005.0)]})
    pool = _FakePool(database, photometry)
    setb, stats = associate.associate_via_pool(
        database[database.diaObjectId == 1], pool, config=with_method(cfg, "alert")
    )
    assert stats["alerts"] == 2
    assert setb.iloc[0]["spatial_method"] == "alert"


def test_histories_are_fetched_once_per_object(cfg: PipelineConfig) -> None:
    """One fetch of an object's alerts supplies both their positions and its interval."""
    ra, dec = 150.0, 2.0
    p2 = offset(ra, dec, 3.0)
    database = objects({1: (ra, dec, 60000.0, 60010.0), 2: (p2[0], p2[1], 60005.0, 60015.0)})
    photometry = alerts({1: [(ra, dec, 60000.0)], 2: [(p2[0], p2[1], 60005.0)]})
    pool = _FakePool(database, photometry)
    associate.associate_via_pool(
        database[database.diaObjectId == 1], pool, config=with_method(cfg, "alert")
    )
    requested = [i for call in pool.history_calls for i in call]
    assert sorted(requested) == [1, 2], f"each object fetched once; got {pool.history_calls}"


def test_refuses_a_provider_without_histories(cfg: PipelineConfig) -> None:
    """Without per-detection epochs the temporal test compares points, not ranges."""
    database = objects({1: (150.0, 2.0, 60000.0, 60010.0)})

    class _NoHistories(_FakePool):
        fetch_source_histories = None  # type: ignore[assignment]

    with pytest.raises(NotImplementedError, match="fetch_source_histories"):
        associate.associate_via_pool(database, _NoHistories(database), config=cfg)


def test_both_methods_agree_on_a_simple_field(cfg: PipelineConfig) -> None:
    """Where object positions equal alert positions, the two methods agree."""
    rng = np.random.default_rng(3)
    spec_objects, spec_alerts = {}, {}
    for i in range(1, 25):
        ra = 150.0 + rng.uniform(-0.02, 0.02)
        dec = 2.0 + rng.uniform(-0.02, 0.02)
        first = 60000.0 + rng.uniform(0, 40)
        spec_objects[i] = (ra, dec, first, first + 5.0)
        spec_alerts[i] = [(ra, dec, first)]
    table, photometry = objects(spec_objects), alerts(spec_alerts)

    by_object, _ = associate.associate(table, photometry, config=cfg, method="object")
    by_alert, _ = associate.associate(table, photometry, config=cfg, method="alert")
    assert set(by_object["dia_object_ids"]) == set(by_alert["dia_object_ids"])


# ---------------------------------------------------------------------------
# Set B = X union Y, one row per object
# ---------------------------------------------------------------------------


def test_assemble_setb_every_set_a_object_once_companions_once(cfg: PipelineConfig) -> None:
    set_a = pd.DataFrame(
        {
            "diaObjectId": [1, 2, 3],
            "ra": [10.0, 10.001, 20.0],
            "dec": [0.0, 0.0, 0.0],
            "firstDiaSourceMjdTai": [61200.0] * 3,
            "lastDiaSourceMjdTai": [61210.0] * 3,
            "nDiaSources": [3, 3, 3],
            "sherlock_classification": ["SN", "ORPHAN", "SN"],
        }
    )
    objects = pd.concat(
        [
            set_a[[*associate.OBJECT_COLUMNS, "nDiaSources"]],
            pd.DataFrame(
                {
                    "diaObjectId": [50],
                    "ra": [10.0005],
                    "dec": [0.0],
                    "firstDiaSourceMjdTai": [61205.0],
                    "lastDiaSourceMjdTai": [61215.0],
                    "nDiaSources": [2],
                }
            ),
        ],
        ignore_index=True,
    )
    # companion 50 is tied to both Set A objects 1 and 2; object 3 matches nothing
    links = pd.DataFrame(
        {
            "object_id_1": [1, 2],
            "object_id_2": [50, 50],
            "separation_arcsec": [1.8, 1.8],
            "time_gap_days": [0.0, 0.0],
        }
    )
    setb = associate.assemble_setb(set_a, objects, links, method="object")
    assert list(setb.columns) == associate.SETB_COLUMNS
    assert sorted(setb["diaObjectId"]) == [1, 2, 3, 50]  # each exactly once
    by_id = setb.set_index("diaObjectId")
    assert by_id.loc[50, "n_companions"] == 2 and by_id.loc[50, "companion_ids"] == "1,2"
    assert by_id.loc[50, "set_tag"] == "X" and not by_id.loc[50, "in_set_a"]
    assert by_id.loc[3, "set_tag"] == "Y" and by_id.loc[3, "n_companions"] == 0
    assert by_id.loc[1, "assoc_id"] == by_id.loc[2, "assoc_id"] == by_id.loc[50, "assoc_id"]
    assert by_id.loc[1, "n_in_group"] == 3 and by_id.loc[3, "n_in_group"] == 1
    assert by_id.loc[1, "sherlock_classification"] == "SN"
    stats = associate.setb_summary(setb)
    assert stats["n_set_b"] == 4 and stats["n_X"] == 3 and stats["n_Y"] == 1
    assert stats["n_X_from_set_a"] == 2 and stats["n_X_companions"] == 1


def test_assemble_setb_never_loses_a_set_a_object(cfg: PipelineConfig) -> None:
    """A Set A object absent from the retrieved objects is still in Set B, as Y."""
    set_a = pd.DataFrame(
        {
            "diaObjectId": [7],
            "ra": [1.0],
            "dec": [1.0],
            "firstDiaSourceMjdTai": [61200.0],
            "lastDiaSourceMjdTai": [61201.0],
        }
    )
    setb = associate.assemble_setb(set_a, set_a.iloc[:0], associate._empty_links(), method="alert")
    assert len(setb) == 1 and setb.iloc[0]["set_tag"] == "Y" and setb.iloc[0]["in_set_a"]


# --------------------------------------------------------------------------
# which alerts every route uses: all alerts up to T2
# --------------------------------------------------------------------------


def test_spans_come_from_the_alerts_not_from_the_object_record() -> None:
    table = objects({1: (150.0, 2.0, 61344.0, 61356.0), 2: (150.0, 2.0, 61000.0, 61001.0)})
    out = associate.spans_from_alerts(table, alerts({1: [(150.0, 2.0, 61350.0)]}))
    row1, row2 = out.iloc[0], out.iloc[1]
    assert row1["firstDiaSourceMjdTai"] == row1["lastDiaSourceMjdTai"] == 61350.0
    assert row1["nDiaSources"] == 1
    assert np.isnan(row2["firstDiaSourceMjdTai"]) and row2["nDiaSources"] == 0


def test_set_a_span_starts_at_its_earliest_alert_even_before_t1(cfg: PipelineConfig) -> None:
    """X's earliest alert counts even if older than T1; alerts after T2 do not."""
    ra, dec = 150.0, 2.0
    database = objects({1: (ra, dec, 61344.0, 61356.0)})
    database = database.assign(window_start_mjd=61340.0, window_end_mjd=61360.0)
    photometry = alerts({1: [(ra, dec, 61300.0), (ra, dec, 61344.0), (ra, dec, 61400.0)]})
    objs, _, _, stats = associate.search_around_candidates(
        database, _FakePool(database, photometry), config=with_method(cfg, "object")
    )
    row = objs.set_index("diaObjectId").loc[1]
    assert row["firstDiaSourceMjdTai"] == 61300.0
    assert row["lastDiaSourceMjdTai"] == 61344.0 and row["nDiaSources"] == 2
    assert stats["window_t2_mjd"] == 61360.0


def test_an_old_close_alert_pair_links_if_the_companion_is_seen_later(
    cfg: PipelineConfig,
) -> None:
    """Method 2: the close alert pair may be old, if the companion has an alert
    between X's first alert - 100 d and T2."""
    ra, dec = 150.0, 2.0
    near, far = offset(ra, dec, 1.0), offset(ra, dec, 20.0)
    database = objects({1: (ra, dec, 61344.0, 61356.0), 2: (near[0], near[1], 61000.0, 61350.0)})
    database = database.assign(window_start_mjd=61340.0, window_end_mjd=61360.0)
    photometry = alerts(
        {
            1: [(ra, dec, 61344.0), (ra, dec, 61356.0)],
            # close, but observed 344 d before X's first alert; the later alert is 20" away
            2: [(near[0], near[1], 61000.0), (far[0], far[1], 61350.0)],
        }
    )
    setb, _ = associate.associate_via_pool(
        database[database.diaObjectId == 1],
        _FakePool(database, photometry),
        config=with_method(cfg, "alert"),
    )
    assert setb["is_matched"].any()


def test_a_companion_seen_only_after_t2_is_not_a_companion(cfg: PipelineConfig) -> None:
    ra, dec = 150.0, 2.0
    near = offset(ra, dec, 3.0)
    database = objects({1: (ra, dec, 61344.0, 61356.0), 2: (near[0], near[1], 61400.0, 61410.0)})
    database = database.assign(window_start_mjd=61340.0, window_end_mjd=61360.0)
    setb, stats = associate.associate_via_pool(
        database[database.diaObjectId == 1], _FakePool(database), config=with_method(cfg, "object")
    )
    assert stats["companions_after_t2_only"] == 1
    assert not setb["is_matched"].any()
