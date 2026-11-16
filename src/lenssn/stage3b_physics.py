"""Optional pair-level physics scores for associated objects.

Three independent tests, each giving a score between 0 and 1; none removes a pair.

1. Shape: cross-correlation of the two light curves over a grid of time delays.
2. Colour: scatter across bands of the flux ratio at matched phase (lensing is
   achromatic, so the ratio is the same in every band).
3. Flux ratio: whether the ratio lies in a plausible range; the lens mass
   implied by the separation is reported alongside.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from lenssn.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("stage3b")

SCORE_COLUMNS = [
    "delay_days",
    "shape_correlation",
    "shape_score",
    "n_overlap",
    "flux_ratio",
    "ratio_scatter_dex",
    "colour_score",
    "flux_ratio_score",
    "implied_lens_mass_msun",
    "physics_score",
]


@dataclass
class DelayFit:
    """Best-fit time delay from the cross-correlation."""

    delay_days: float = float("nan")
    correlation: float = float("nan")
    n_overlap: int = 0
    #: Peak correlation minus the median off-peak correlation.
    prominence: float = float("nan")

    @property
    def score(self) -> float:
        """0-1. Combines how well the curves match with how sharp the peak is."""
        if not np.isfinite(self.correlation) or self.n_overlap < 3:
            return 0.0
        peak = max(0.0, self.correlation)
        sharpness = 0.0 if not np.isfinite(self.prominence) else max(0.0, self.prominence)
        return float(peak * (0.5 + 0.5 * min(1.0, sharpness / 0.3)))


@dataclass
class RatioFit:
    """Per-band flux ratio between the two images at matched phase."""

    ratio: float = float("nan")
    #: Scatter of log10(ratio) across bands. Achromatic lensing implies ~0.
    scatter_dex: float = float("nan")
    n_bands: int = 0
    per_band: dict[str, float] = field(default_factory=dict)

    @property
    def colour_score(self) -> float:
        """0-1, falling off as the band-to-band ratio scatter grows (scale 0.05 dex)."""
        if self.n_bands < 2 or not np.isfinite(self.scatter_dex):
            return 0.0
        return float(np.exp(-((self.scatter_dex / 0.05) ** 2)))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _series(lightcurve: pd.DataFrame, band: str) -> tuple[np.ndarray, np.ndarray]:
    subset = lightcurve[lightcurve["band"] == band].sort_values("mjd")
    return subset["mjd"].to_numpy(dtype=float), subset["flux"].to_numpy(dtype=float)


def _interpolate(
    times: np.ndarray, flux: np.ndarray, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate onto ``grid`` inside the sampled range only; no extrapolation."""
    if times.size < 2:
        return np.array([]), np.array([])
    inside = (grid >= times.min()) & (grid <= times.max())
    return grid[inside], np.interp(grid[inside], times, flux)


# ---------------------------------------------------------------------------
# 1. shape similarity under a time shift
# ---------------------------------------------------------------------------


def fit_delay(
    lc_a: pd.DataFrame,
    lc_b: pd.DataFrame,
    *,
    config: PipelineConfig,
    bands: list[str] | None = None,
    grid_step_days: float = 1.0,
) -> DelayFit:
    """Cross-correlate two light curves over trial delays.

    The flux of each band is normalised first, so the correlation compares
    shape and is insensitive to a magnification difference.
    """
    shape = config.physics.shape_similarity
    delays = np.arange(
        shape.delay_grid_min_days,
        shape.delay_grid_max_days + shape.delay_grid_step_days,
        shape.delay_grid_step_days,
    )
    if bands is None:
        bands = sorted(set(lc_a["band"]) & set(lc_b["band"]))
    if not bands:
        return DelayFit()

    correlations = np.full(delays.size, np.nan)
    overlaps = np.zeros(delays.size, dtype=int)

    for index, delay in enumerate(delays):
        stacked_a: list[np.ndarray] = []
        stacked_b: list[np.ndarray] = []
        for band in bands:
            time_a, flux_a = _series(lc_a, band)
            time_b, flux_b = _series(lc_b, band)
            if time_a.size < 2 or time_b.size < 2:
                continue
            # Shift B back by the trial delay, then compare on a common grid.
            time_b_shifted = time_b - delay
            low = max(time_a.min(), time_b_shifted.min())
            high = min(time_a.max(), time_b_shifted.max())
            if high - low < 3 * grid_step_days:
                continue
            grid = np.arange(low, high + grid_step_days, grid_step_days)
            _, values_a = _interpolate(time_a, flux_a, grid)
            _, values_b = _interpolate(time_b_shifted, flux_b, grid)
            size = min(values_a.size, values_b.size)
            if size < 3:
                continue
            stacked_a.append(_normalise(values_a[:size]))
            stacked_b.append(_normalise(values_b[:size]))

        if not stacked_a:
            continue
        joined_a = np.concatenate(stacked_a)
        joined_b = np.concatenate(stacked_b)
        overlaps[index] = joined_a.size
        if joined_a.size >= 3 and joined_a.std() > 0 and joined_b.std() > 0:
            correlations[index] = float(np.corrcoef(joined_a, joined_b)[0, 1])

    if not np.any(np.isfinite(correlations)):
        return DelayFit()

    best = int(np.nanargmax(correlations))
    peak = float(correlations[best])
    # Prominence: height of the peak above the typical off-peak level. A broad
    # plateau leaves the delay unconstrained even at high correlation.
    off_peak = np.delete(correlations, best)
    baseline = float(np.nanmedian(off_peak)) if np.any(np.isfinite(off_peak)) else 0.0
    return DelayFit(
        delay_days=float(delays[best]),
        correlation=peak,
        n_overlap=int(overlaps[best]),
        prominence=peak - baseline,
    )


def _normalise(values: np.ndarray) -> np.ndarray:
    """Zero mean, unit scale."""
    spread = values.std()
    if spread == 0:
        return values - values.mean()
    return (values - values.mean()) / spread


# ---------------------------------------------------------------------------
# 2. achromaticity / colour consistency
# ---------------------------------------------------------------------------


def fit_flux_ratio(
    lc_a: pd.DataFrame,
    lc_b: pd.DataFrame,
    *,
    delay_days: float,
    grid_step_days: float = 1.0,
) -> RatioFit:
    """Per-band flux ratio at matched phase, and its scatter across bands.

    Lensing is achromatic, so the ratio between two images is the same in every
    band; scatter across bands points to unrelated objects, microlensing or
    differential dust.
    """
    bands = sorted(set(lc_a["band"]) & set(lc_b["band"]))
    per_band: dict[str, float] = {}

    for band in bands:
        time_a, flux_a = _series(lc_a, band)
        time_b, flux_b = _series(lc_b, band)
        if time_a.size < 2 or time_b.size < 2:
            continue
        time_b_shifted = time_b - delay_days
        low = max(time_a.min(), time_b_shifted.min())
        high = min(time_a.max(), time_b_shifted.max())
        if high <= low:
            continue
        grid = np.arange(low, high + grid_step_days, grid_step_days)
        _, values_a = _interpolate(time_a, flux_a, grid)
        _, values_b = _interpolate(time_b_shifted, flux_b, grid)
        size = min(values_a.size, values_b.size)
        if size < 2:
            continue
        # Ratio of integrated flux over the overlap: a point-by-point ratio
        # diverges where the fainter image approaches zero.
        total_a = float(np.trapezoid(values_a[:size], grid[:size]))
        total_b = float(np.trapezoid(values_b[:size], grid[:size]))
        if total_b <= 0 or total_a <= 0:
            continue
        per_band[band] = total_a / total_b

    if not per_band:
        return RatioFit()

    ratios = np.array(list(per_band.values()))
    logs = np.log10(ratios)
    return RatioFit(
        ratio=float(np.exp(np.mean(np.log(ratios)))),  # geometric mean
        scatter_dex=float(np.std(logs)) if logs.size > 1 else 0.0,
        n_bands=len(per_band),
        per_band=per_band,
    )


# ---------------------------------------------------------------------------
# 3. flux ratio plausibility and the implied lens mass
# ---------------------------------------------------------------------------


def implied_lens_mass_msun(
    separation_arcsec: float,
    *,
    z_lens: float = 0.5,
    z_source: float = 1.0,
) -> float:
    """Point-mass lens mass implied by treating separation/2 as the Einstein radius.

    For a two-image system the images straddle the Einstein ring, so
    theta_E ~ separation / 2. Then

        M = theta_E^2 * c^2 / (4G) * D_l * D_s / D_ls

    An order-of-magnitude check, not a lens model. A galaxy-scale lens gives
    about 1e11-1e13 Msun.
    """
    from astropy import constants as const
    from astropy import units as u
    from astropy.cosmology import Planck18

    theta_e = (separation_arcsec / 2.0) * u.arcsec.to(u.rad) * u.rad
    d_l = Planck18.angular_diameter_distance(z_lens)
    d_s = Planck18.angular_diameter_distance(z_source)
    # Lens-source angular diameter distance; not d_s - d_l, since angular
    # diameter distances do not add.
    d_ls = Planck18.angular_diameter_distance(z_lens, z_source)
    if d_ls.value <= 0:
        return float("nan")
    mass = (theta_e.value**2) * const.c**2 / (4 * const.G) * (d_l * d_s / d_ls)
    return float(mass.to(u.Msun).value)


def flux_ratio_score(ratio: float, config: PipelineConfig) -> float:
    """0-1. Full marks inside the configured plausible range, decaying outside.

    Scored in log space and symmetric: a ratio of 5 and a ratio of 1/5 score
    the same.
    """
    limits = config.physics.flux_ratio
    if not np.isfinite(ratio) or ratio <= 0:
        return 0.0
    folded = max(ratio, 1.0 / ratio)
    ceiling = max(limits.max, 1.0 / limits.min)
    if folded <= ceiling:
        return 1.0
    # Half a decade beyond the limit costs about half the score.
    return float(np.exp(-((np.log10(folded / ceiling) / 0.5) ** 2)))


# ---------------------------------------------------------------------------
# scoring a whole candidate table
# ---------------------------------------------------------------------------


def score_pair(
    lc_a: pd.DataFrame,
    lc_b: pd.DataFrame,
    *,
    config: PipelineConfig,
    separation_arcsec: float = float("nan"),
) -> dict[str, float]:
    """All three scores for one pair."""
    delay = fit_delay(lc_a, lc_b, config=config)
    ratio = fit_flux_ratio(
        lc_a, lc_b, delay_days=0.0 if not np.isfinite(delay.delay_days) else delay.delay_days
    )
    ratio_score = flux_ratio_score(ratio.ratio, config)
    mass = (
        implied_lens_mass_msun(separation_arcsec)
        if np.isfinite(separation_arcsec)
        else float("nan")
    )

    # Equal weights: there is no training set to fit them on.
    components = [delay.score, ratio.colour_score, ratio_score]
    return {
        "delay_days": delay.delay_days,
        "shape_correlation": delay.correlation,
        "shape_score": delay.score,
        "n_overlap": float(delay.n_overlap),
        "flux_ratio": ratio.ratio,
        "ratio_scatter_dex": ratio.scatter_dex,
        "colour_score": ratio.colour_score,
        "flux_ratio_score": ratio_score,
        "implied_lens_mass_msun": mass,
        "physics_score": float(np.mean(components)),
    }


def score_pairs(
    pairs: pd.DataFrame,
    lightcurves: pd.DataFrame,
    *,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Append physics scores to a pairs table and rank by ``physics_score``.

    No pair is dropped; a pair with no usable photometry scores 0.
    """
    if pairs.empty:
        return pairs.assign(**{name: pd.Series(dtype="float64") for name in SCORE_COLUMNS})

    grouped = {int(key): frame for key, frame in lightcurves.groupby("diaObjectId")}
    rows: list[dict[str, float]] = []
    for _, pair in pairs.iterrows():
        lc_a = grouped.get(int(pair["object_id_1"]))
        lc_b = grouped.get(int(pair["object_id_2"]))
        if lc_a is None or lc_b is None:
            logger.warning(
                "no photometry for pair %s/%s; scoring 0 rather than dropping it",
                pair["object_id_1"],
                pair["object_id_2"],
            )
            rows.append(dict.fromkeys(SCORE_COLUMNS, 0.0))
            continue
        rows.append(
            score_pair(
                lc_a,
                lc_b,
                config=config,
                separation_arcsec=float(pair.get("separation_arcsec", float("nan"))),
            )
        )

    scored = pd.concat([pairs.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return scored.sort_values("physics_score", ascending=False).reset_index(drop=True)
