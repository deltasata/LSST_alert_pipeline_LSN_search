"""Synthetic object pools with injected pairs, for recovery tests.

Field objects are thinned so that no two lie within an exclusion radius of each
other; every pair a search reports is then an injected one.
"""

from __future__ import annotations

from dataclasses import dataclass

import hpgeom
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

# Column names follow the LSST alert schema.
COLUMNS = [
    "diaObjectId",
    "ra",
    "dec",
    "firstDiaSourceMjdTai",
    "lastDiaSourceMjdTai",
    "nDiaSources",
    "healpix9",
]


@dataclass(frozen=True)
class InjectedPair:
    """Ground truth for one injected pair."""

    object_id_1: int
    object_id_2: int
    separation_arcsec: float
    time_gap_days: float

    @property
    def key(self) -> tuple[int, int]:
        return (min(self.object_id_1, self.object_id_2), max(self.object_id_1, self.object_id_2))


def add_healpix(frame: pd.DataFrame, *, nside: int = 512) -> pd.DataFrame:
    """Attach the ``healpix9`` column, computed with hpgeom (nested ordering).

    hpgeom gives the pixel convention of Pitt-Google's BigQuery columns.
    Raises ``ValueError`` on non-finite coordinates.
    """
    out = frame.copy()
    if len(out):
        bad = ~(
            np.isfinite(out["ra"].to_numpy(dtype=float))
            & np.isfinite(out["dec"].to_numpy(dtype=float))
        )
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} row(s) have non-finite ra/dec and cannot be "
                f"assigned a HEALPix pixel; first offending index "
                f"{out.index[bad][0]}"
            )
    out["healpix9"] = hpgeom.angle_to_pixel(
        nside,
        out["ra"].to_numpy(dtype=float),
        out["dec"].to_numpy(dtype=float),
        nest=True,
        lonlat=True,
        degrees=True,
    ).astype("int64")
    return out


def _thin(
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    exclusion_arcsec: float,
) -> np.ndarray:
    """Indices of points with no other point within ``exclusion_arcsec``."""
    coords = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    idx_a, idx_b, _, _ = coords.search_around_sky(coords, exclusion_arcsec * u.arcsec)
    crowded = {int(a) for a, b in zip(idx_a, idx_b, strict=True) if a != b}
    return np.array([i for i in range(len(ra)) if i not in crowded], dtype=int)


def make_field(
    n_objects: int,
    *,
    seed: int = 0,
    ra_centre: float = 150.0,
    dec_centre: float = 2.0,
    field_deg: float = 4.0,
    mjd_start: float = 60000.0,
    mjd_span: float = 400.0,
    exclusion_arcsec: float = 60.0,
    first_object_id: int = 1_000_000,
) -> pd.DataFrame:
    """A field of isolated objects, each more than ``exclusion_arcsec`` from the rest."""
    rng = np.random.default_rng(seed)
    # Oversample: thinning removes some.
    draw = int(n_objects * 1.4) + 32
    half = field_deg / 2.0
    ra = ra_centre + rng.uniform(-half, half, draw) / np.cos(np.radians(dec_centre))
    dec = dec_centre + rng.uniform(-half, half, draw)

    keep = _thin(ra, dec, exclusion_arcsec=exclusion_arcsec)[:n_objects]
    if len(keep) < n_objects:
        raise ValueError(
            f"could only place {len(keep)} of {n_objects} isolated objects in "
            f"{field_deg}x{field_deg} deg; widen field_deg or lower n_objects"
        )
    ra, dec = ra[keep], dec[keep]

    first = mjd_start + rng.uniform(0.0, mjd_span, len(ra))
    duration = rng.uniform(1.0, 40.0, len(ra))
    frame = pd.DataFrame(
        {
            "diaObjectId": np.arange(first_object_id, first_object_id + len(ra), dtype="int64"),
            "ra": ra,
            "dec": dec,
            "firstDiaSourceMjdTai": first,
            "lastDiaSourceMjdTai": first + duration,
            "nDiaSources": rng.integers(2, 20, len(ra)).astype("int64"),
        }
    )
    return add_healpix(frame)


def inject_pair(
    frame: pd.DataFrame,
    *,
    separation_arcsec: float,
    time_gap_days: float,
    position_angle_deg: float = 37.0,
    seed: int = 0,
    object_id: int | None = None,
    ra_centre: float | None = None,
    dec_centre: float | None = None,
    mjd_start: float | None = None,
) -> tuple[pd.DataFrame, InjectedPair]:
    """Add a pair of objects at a given separation and time gap.

    ``time_gap_days`` is the interval gap: the time between the end of one
    object's detections and the start of the other's; 0 means they overlap.
    On an empty frame the position and start time fall back to fixed defaults.
    """
    rng = np.random.default_rng(seed)
    existing_max = int(frame["diaObjectId"].max()) if len(frame) else 0
    base_id = object_id if object_id is not None else existing_max + 1

    # Place image A somewhere in the field's footprint, away from its edge.
    centre_ra = (
        ra_centre if ra_centre is not None else (float(frame["ra"].mean()) if len(frame) else 150.0)
    )
    centre_dec = (
        dec_centre
        if dec_centre is not None
        else (float(frame["dec"].mean()) if len(frame) else 2.0)
    )
    ra_a = float(centre_ra + rng.uniform(-0.4, 0.4))
    dec_a = float(centre_dec + rng.uniform(-0.4, 0.4))

    # Exact offset on the sphere, not the flat-sky approximation.
    coord_a = SkyCoord(ra=ra_a * u.deg, dec=dec_a * u.deg)
    coord_b = coord_a.directional_offset_by(
        position_angle_deg * u.deg, separation_arcsec * u.arcsec
    )

    if mjd_start is not None:
        first_a = float(mjd_start)
    elif len(frame):
        first_a = float(frame["firstDiaSourceMjdTai"].mean())
    else:
        first_a = 60000.0
    last_a = first_a + 20.0
    # B starts `time_gap_days` after A stops.
    first_b = last_a + time_gap_days
    last_b = first_b + 20.0

    addition = pd.DataFrame(
        {
            "diaObjectId": np.array([base_id, base_id + 1], dtype="int64"),
            "ra": [ra_a, float(coord_b.ra.deg)],
            "dec": [dec_a, float(coord_b.dec.deg)],
            "firstDiaSourceMjdTai": [first_a, first_b],
            "lastDiaSourceMjdTai": [last_a, last_b],
            "nDiaSources": np.array([6, 5], dtype="int64"),
        }
    )
    combined = pd.concat([frame, add_healpix(addition)], ignore_index=True)
    return combined, InjectedPair(
        object_id_1=base_id,
        object_id_2=base_id + 1,
        separation_arcsec=separation_arcsec,
        time_gap_days=time_gap_days,
    )


def make_dataset(
    *,
    n_field: int = 400,
    pairs: list[tuple[float, float]] | None = None,
    seed: int = 0,
    **field_kwargs: object,
) -> tuple[pd.DataFrame, list[InjectedPair]]:
    """A field plus a list of ``(separation_arcsec, time_gap_days)`` injections.

    Returns the pool and the ground truth. The default pairs lie on both sides
    of the default separation limits (0.5-10 arcsec) and time gap (100 days).
    """
    if pairs is None:
        pairs = [
            (3.0, 0.0),  # recovered: close, overlapping in time
            (3.0, 50.0),  # recovered: close, well inside the window
            (8.0, 90.0),  # recovered: still inside 10" and 100 d
            (0.2, 0.0),  # rejected: below the 0.5" floor (a re-association)
            (12.0, 0.0),  # rejected: outside the 10" radius
            (3.0, 150.0),  # rejected: outside the 100-day window
        ]
    frame = make_field(n_field, seed=seed, **field_kwargs)  # type: ignore[arg-type]
    truth: list[InjectedPair] = []
    for index, (separation, gap) in enumerate(pairs):
        frame, injected = inject_pair(
            frame,
            separation_arcsec=separation,
            time_gap_days=gap,
            seed=seed + index + 1,
            position_angle_deg=(37.0 * (index + 1)) % 360.0,
        )
        truth.append(injected)
    return frame, truth


LIGHTCURVE_COLUMNS = ["diaObjectId", "mjd", "band", "flux", "flux_err"]


def bazin(
    t: np.ndarray,
    *,
    amplitude: float,
    t0: float,
    tau_rise: float,
    tau_fall: float,
    baseline: float = 0.0,
) -> np.ndarray:
    """The Bazin et al. (2009) supernova light-curve shape: fast rise, exponential decay."""
    dt = t - t0
    return baseline + amplitude * np.exp(-dt / tau_fall) / (1.0 + np.exp(-dt / tau_rise))


def make_lightcurve(
    object_id: int,
    *,
    t0: float = 60010.0,
    amplitude: float = 1000.0,
    magnification: float = 1.0,
    delay_days: float = 0.0,
    bands: tuple[str, ...] = ("g", "r", "i"),
    band_amplitudes: dict[str, float] | None = None,
    cadence_days: float = 3.0,
    span_days: float = 90.0,
    noise_frac: float = 0.02,
    seed: int = 0,
) -> pd.DataFrame:
    """A multi-band SN light curve, optionally magnified and time-shifted.

    ``magnification`` scales every band identically (lensing is achromatic).
    """
    rng = np.random.default_rng(seed)
    scale = band_amplitudes or {"g": 1.0, "r": 0.85, "i": 0.6}
    rows = []
    for band in bands:
        times = np.arange(t0 - 15.0, t0 - 15.0 + span_days, cadence_days) + delay_days
        # Jitter the epochs so that the cadence is not uniform.
        times = times + rng.uniform(-0.4, 0.4, times.size)
        flux = magnification * bazin(
            times,
            amplitude=amplitude * scale.get(band, 1.0),
            t0=t0 + delay_days,
            tau_rise=5.0,
            tau_fall=25.0,
        )
        err = np.maximum(noise_frac * np.abs(flux), 1.0)
        flux = flux + rng.normal(0.0, err)
        rows.append(
            pd.DataFrame(
                {
                    "diaObjectId": np.full(times.size, object_id, dtype="int64"),
                    "mjd": times,
                    "band": band,
                    "flux": flux,
                    "flux_err": err,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def make_pair_lightcurves(
    object_id_1: int,
    object_id_2: int,
    *,
    delay_days: float = 30.0,
    magnification_ratio: float = 2.0,
    chromatic_offset: float = 0.0,
    seed: int = 0,
    **kwargs: object,
) -> pd.DataFrame:
    """Two images of one SN: same shape, shifted in time, scaled in flux.

    A nonzero ``chromatic_offset`` tilts the second image's band ratios, which
    lensing cannot do; it is used to test the colour score.
    """
    base = {"g": 1.0, "r": 0.85, "i": 0.6}
    tilted = {b: v * (1.0 + chromatic_offset * i) for i, (b, v) in enumerate(base.items())}
    first = make_lightcurve(object_id_1, band_amplitudes=base, seed=seed, **kwargs)  # type: ignore[arg-type]
    second = make_lightcurve(
        object_id_2,
        magnification=1.0 / magnification_ratio,
        delay_days=delay_days,
        band_amplitudes=tilted,
        seed=seed + 1,
        **kwargs,  # type: ignore[arg-type]
    )
    return pd.concat([first, second], ignore_index=True)


def expected_recoveries(
    truth: list[InjectedPair],
    *,
    radius_arcsec_min: float,
    radius_arcsec: float,
    time_gap_days_max: float,
) -> set[tuple[int, int]]:
    """Keys of the injected pairs that pass the given separation and time-gap limits."""
    return {
        pair.key
        for pair in truth
        if radius_arcsec_min <= pair.separation_arcsec <= radius_arcsec
        and pair.time_gap_days < time_gap_days_max
    }
