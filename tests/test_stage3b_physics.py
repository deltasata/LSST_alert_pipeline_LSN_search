"""Pair-level physics scores, tested on synthetic light curves.

The pairs have a known injected delay and magnification ratio; the controls
are a chromatic flux ratio and two unrelated transients.
"""

from __future__ import annotations

import pandas as pd
import pytest

from lenssn import stage3b_physics as physics
from lenssn import synthetic
from lenssn.config import PipelineConfig, load_config


@pytest.fixture(scope="module")
def cfg() -> PipelineConfig:
    return load_config()


def split(frame: pd.DataFrame, id_a: int, id_b: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return frame[frame["diaObjectId"] == id_a], frame[frame["diaObjectId"] == id_b]


# --------------------------------------------------------------------------
# time delay recovery
# --------------------------------------------------------------------------


@pytest.mark.parametrize("injected_delay", [0.0, 15.0, 30.0, -20.0, 60.0])
def test_recovers_the_injected_time_delay(cfg: PipelineConfig, injected_delay: float) -> None:
    """The fitted delay matches the injected time shift."""
    curves = synthetic.make_pair_lightcurves(
        1, 2, delay_days=injected_delay, magnification_ratio=2.0, seed=3
    )
    lc_a, lc_b = split(curves, 1, 2)
    fit = physics.fit_delay(lc_a, lc_b, config=cfg)
    assert fit.delay_days == pytest.approx(injected_delay, abs=2.0)
    assert fit.correlation > 0.95


def test_delay_fit_reports_a_sharp_peak_for_a_true_pair(cfg: PipelineConfig) -> None:
    curves = synthetic.make_pair_lightcurves(1, 2, delay_days=25.0, seed=4)
    lc_a, lc_b = split(curves, 1, 2)
    fit = physics.fit_delay(lc_a, lc_b, config=cfg)
    assert fit.prominence > 0.3  # stands well clear of the off-peak level
    assert fit.score > 0.8


def test_delay_is_insensitive_to_magnification(cfg: PipelineConfig) -> None:
    """The delay fit compares shapes, so a large flux ratio does not change it."""
    faint = synthetic.make_pair_lightcurves(1, 2, delay_days=20.0, magnification_ratio=10.0, seed=5)
    lc_a, lc_b = split(faint, 1, 2)
    fit = physics.fit_delay(lc_a, lc_b, config=cfg)
    assert fit.delay_days == pytest.approx(20.0, abs=2.0)


def test_unrelated_transients_score_far_lower(cfg: PipelineConfig) -> None:
    """Two different transients score lower than a time-shifted pair."""
    lensed = synthetic.make_pair_lightcurves(1, 2, delay_days=20.0, seed=6)
    lc_a, lc_b = split(lensed, 1, 2)
    true_fit = physics.fit_delay(lc_a, lc_b, config=cfg)

    # A different shape and a different peak time.
    other = synthetic.make_lightcurve(3, t0=60050.0, seed=9)
    other = other.assign(flux=other["flux"] ** 0.5)
    false_fit = physics.fit_delay(lc_a, other, config=cfg)

    assert true_fit.score > false_fit.score


def test_no_shared_bands_gives_an_empty_fit(cfg: PipelineConfig) -> None:
    lc_a = synthetic.make_lightcurve(1, bands=("g",), seed=1)
    lc_b = synthetic.make_lightcurve(2, bands=("i",), seed=2)
    fit = physics.fit_delay(lc_a, lc_b, config=cfg)
    assert fit.n_overlap == 0
    assert fit.score == 0.0


def test_delay_search_respects_the_configured_grid(cfg: PipelineConfig) -> None:
    fit = physics.fit_delay(
        *split(synthetic.make_pair_lightcurves(1, 2, delay_days=30.0, seed=7), 1, 2),
        config=cfg,
    )
    assert cfg.physics.shape_similarity.delay_grid_min_days <= fit.delay_days
    assert fit.delay_days <= cfg.physics.shape_similarity.delay_grid_max_days


# --------------------------------------------------------------------------
# achromaticity
# --------------------------------------------------------------------------


def test_recovers_the_injected_magnification_ratio(cfg: PipelineConfig) -> None:
    curves = synthetic.make_pair_lightcurves(1, 2, delay_days=20.0, magnification_ratio=3.0, seed=8)
    lc_a, lc_b = split(curves, 1, 2)
    fit = physics.fit_flux_ratio(lc_a, lc_b, delay_days=20.0)
    assert fit.ratio == pytest.approx(3.0, rel=0.15)
    assert fit.n_bands == 3


def test_true_lensing_is_achromatic(cfg: PipelineConfig) -> None:
    """With no chromatic offset the flux ratio is the same in every band."""
    curves = synthetic.make_pair_lightcurves(
        1, 2, delay_days=20.0, magnification_ratio=2.5, chromatic_offset=0.0, seed=10
    )
    fit = physics.fit_flux_ratio(*split(curves, 1, 2), delay_days=20.0)
    assert fit.scatter_dex < 0.02
    assert fit.colour_score > 0.85


def test_a_chromatic_ratio_is_penalised(cfg: PipelineConfig) -> None:
    """A flux ratio that differs between bands lowers the colour score."""
    curves = synthetic.make_pair_lightcurves(
        1, 2, delay_days=20.0, magnification_ratio=2.5, chromatic_offset=0.5, seed=11
    )
    fit = physics.fit_flux_ratio(*split(curves, 1, 2), delay_days=20.0)
    assert fit.scatter_dex > 0.05
    assert fit.colour_score < 0.6


def test_single_band_cannot_test_achromaticity(cfg: PipelineConfig) -> None:
    """One band gives no colour information; the colour score is 0."""
    lc_a = synthetic.make_lightcurve(1, bands=("r",), seed=1)
    lc_b = synthetic.make_lightcurve(2, bands=("r",), delay_days=10.0, seed=2)
    fit = physics.fit_flux_ratio(lc_a, lc_b, delay_days=10.0)
    assert fit.n_bands == 1
    assert fit.colour_score == 0.0


def test_ratio_is_symmetric_under_swapping_the_images(cfg: PipelineConfig) -> None:
    curves = synthetic.make_pair_lightcurves(1, 2, delay_days=0.0, magnification_ratio=4.0, seed=12)
    lc_a, lc_b = split(curves, 1, 2)
    forward = physics.fit_flux_ratio(lc_a, lc_b, delay_days=0.0)
    backward = physics.fit_flux_ratio(lc_b, lc_a, delay_days=0.0)
    assert forward.ratio == pytest.approx(1.0 / backward.ratio, rel=0.05)


# --------------------------------------------------------------------------
# flux ratio plausibility and implied lens mass
# --------------------------------------------------------------------------


@pytest.mark.parametrize("ratio", [1.0, 2.0, 10.0, 0.5, 0.1])
def test_plausible_ratios_score_full_marks(cfg: PipelineConfig, ratio: float) -> None:
    assert physics.flux_ratio_score(ratio, cfg) == 1.0


@pytest.mark.parametrize("ratio", [500.0, 0.002])
def test_implausible_ratios_are_penalised(cfg: PipelineConfig, ratio: float) -> None:
    assert physics.flux_ratio_score(ratio, cfg) < 0.5


def test_flux_ratio_score_is_symmetric(cfg: PipelineConfig) -> None:
    """r and 1/r score the same: only the labelling of the images differs."""
    assert physics.flux_ratio_score(30.0, cfg) == pytest.approx(
        physics.flux_ratio_score(1 / 30.0, cfg)
    )


def test_invalid_ratio_scores_zero(cfg: PipelineConfig) -> None:
    assert physics.flux_ratio_score(float("nan"), cfg) == 0.0
    assert physics.flux_ratio_score(-1.0, cfg) == 0.0


def test_implied_lens_mass_is_galaxy_scale_for_arcsecond_separations() -> None:
    """A 2" separation at the default redshifts implies a galaxy-scale mass."""
    mass = physics.implied_lens_mass_msun(2.0)
    assert 1e11 < mass < 1e13


def test_implied_mass_scales_as_separation_squared() -> None:
    """Doubling the separation quadruples the implied mass."""
    assert physics.implied_lens_mass_msun(4.0) == pytest.approx(
        4 * physics.implied_lens_mass_msun(2.0), rel=1e-6
    )


def test_wide_separations_imply_implausibly_large_masses() -> None:
    """A 60" separation implies a mass above that of a single galaxy."""
    assert physics.implied_lens_mass_msun(60.0) > 1e14


# --------------------------------------------------------------------------
# scoring a whole table
# --------------------------------------------------------------------------


def test_score_pairs_ranks_a_real_pair_above_a_chance_alignment(cfg: PipelineConfig) -> None:
    """A time-shifted pair ranks above two unrelated transients."""
    lensed = synthetic.make_pair_lightcurves(
        10, 11, delay_days=25.0, magnification_ratio=2.0, seed=21
    )
    # A chance alignment: different peak time, different shape, chromatic.
    chance = pd.concat(
        [
            synthetic.make_lightcurve(20, t0=60010.0, seed=22),
            synthetic.make_lightcurve(
                21, t0=60080.0, band_amplitudes={"g": 0.2, "r": 1.0, "i": 2.0}, seed=23
            ),
        ],
        ignore_index=True,
    )
    lightcurves = pd.concat([lensed, chance], ignore_index=True)

    pairs = pd.DataFrame(
        {
            "object_id_1": [10, 20],
            "object_id_2": [11, 21],
            "separation_arcsec": [2.0, 2.0],
            "time_gap_days": [0.0, 0.0],
        }
    )
    scored = physics.score_pairs(pairs, lightcurves, config=cfg)

    assert list(scored["object_id_1"]) == [10, 20]  # sorted by physics_score
    assert scored.iloc[0]["physics_score"] > scored.iloc[1]["physics_score"]
    assert scored.iloc[0]["delay_days"] == pytest.approx(25.0, abs=2.0)


def test_score_pairs_adds_every_score_column(cfg: PipelineConfig) -> None:
    curves = synthetic.make_pair_lightcurves(1, 2, delay_days=10.0, seed=24)
    pairs = pd.DataFrame({"object_id_1": [1], "object_id_2": [2], "separation_arcsec": [3.0]})
    scored = physics.score_pairs(pairs, curves, config=cfg)
    for column in physics.SCORE_COLUMNS:
        assert column in scored.columns


def test_missing_photometry_scores_zero_but_is_not_dropped(cfg: PipelineConfig) -> None:
    """A pair without photometry scores 0 and stays in the table."""
    curves = synthetic.make_pair_lightcurves(1, 2, delay_days=10.0, seed=25)
    pairs = pd.DataFrame(
        {
            "object_id_1": [1, 77],
            "object_id_2": [2, 88],
            "separation_arcsec": [3.0, 4.0],
        }
    )
    scored = physics.score_pairs(pairs, curves, config=cfg)
    assert len(scored) == 2  # nothing dropped
    assert scored.iloc[-1]["physics_score"] == 0.0


def test_nothing_is_filtered_out(cfg: PipelineConfig) -> None:
    """Scoring ranks pairs; it never removes one."""
    curves = synthetic.make_pair_lightcurves(1, 2, delay_days=10.0, seed=26)
    pairs = pd.DataFrame({"object_id_1": [1], "object_id_2": [2], "separation_arcsec": [500.0]})
    scored = physics.score_pairs(pairs, curves, config=cfg)
    assert len(scored) == 1


def test_empty_pairs_table_is_handled(cfg: PipelineConfig) -> None:
    empty = pd.DataFrame({"object_id_1": [], "object_id_2": [], "separation_arcsec": []})
    scored = physics.score_pairs(
        empty, pd.DataFrame(columns=synthetic.LIGHTCURVE_COLUMNS), config=cfg
    )
    assert scored.empty


def test_physics_score_is_bounded(cfg: PipelineConfig) -> None:
    curves = synthetic.make_pair_lightcurves(1, 2, delay_days=15.0, seed=27)
    result = physics.score_pair(*split(curves, 1, 2), config=cfg, separation_arcsec=2.0)
    assert 0.0 <= result["physics_score"] <= 1.0
