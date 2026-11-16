"""Pair search: companions of each candidate within a radius and a time gap.

Candidates are joined against the full, unfiltered pool of objects, because a
companion may fail the candidate filters. The join uses ``healpix9`` pixels
(nside 512, ~6.9 arcmin): a candidate's pixel plus its 8 neighbours contains
every companion within the search radius. Pixels are computed with ``hpgeom``,
the convention of Pitt-Google's ``healpix9`` column.

Backends: ``local`` (pixel binning and astropy ``search_around_sky``) and
``duckdb`` (runs ``sql/pair_search.sql``); both return the same table.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import hpgeom
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

from lenssn.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("stage3")

Backend = Literal["duckdb", "bigquery", "local"]

#: Output schema, identical across backends.
PAIR_COLUMNS = [
    "object_id_1",
    "object_id_2",
    "ra_1",
    "dec_1",
    "ra_2",
    "dec_2",
    "first_mjd_1",
    "last_mjd_1",
    "first_mjd_2",
    "last_mjd_2",
    "separation_arcsec",
    "time_gap_days",
]

SQL_PATH = Path(__file__).resolve().parents[2] / "sql" / "pair_search.sql"


def interval_gap_days(first_a: float, last_a: float, first_b: float, last_b: float) -> float:
    """Days between two observing intervals; 0 if they overlap.

    ``MAX(0, MAX(first_A, first_B) - MIN(last_A, last_B))``.
    """
    return max(0.0, max(first_a, first_b) - min(last_a, last_b))


# ---------------------------------------------------------------------------
# HEALPix
# ---------------------------------------------------------------------------


def neighbour_pixels(pixels: np.ndarray, *, nside: int) -> np.ndarray:
    """Each pixel plus its 8 HEALPix neighbours: shape ``(n, 9)``.

    ``hpgeom.neighbors`` returns only the 8 surrounding pixels, so the pixel
    itself is prepended.
    """
    pixels = np.asarray(pixels, dtype="int64").reshape(-1)
    if pixels.size == 0:
        return np.empty((0, 9), dtype="int64")
    neighbours = np.asarray(hpgeom.neighbors(nside, pixels, nest=True), dtype="int64")
    neighbours = neighbours.reshape(pixels.size, -1)
    return np.column_stack([pixels, neighbours])


def candidate_pixel_map(candidates: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    """Long-form ``(diaObjectId, healpix9)``: 9 rows per candidate, deduplicated.

    Some HEALPix pixels have only 7 neighbours; hpgeom marks the missing one
    with -1, and those are dropped.
    """
    nside = config.pair_search.healpix_nside
    if candidates.empty:
        return pd.DataFrame({"diaObjectId": [], "healpix9": []}).astype("int64")

    pixels = _healpix_of(candidates, nside=nside)
    expanded = neighbour_pixels(pixels, nside=nside)
    ids = np.repeat(candidates["diaObjectId"].to_numpy(dtype="int64"), expanded.shape[1])
    frame = pd.DataFrame({"diaObjectId": ids, "healpix9": expanded.reshape(-1)})
    frame = frame[frame["healpix9"] >= 0]
    return frame.drop_duplicates(ignore_index=True)


def _healpix_of(frame: pd.DataFrame, *, nside: int) -> np.ndarray:
    """Use the existing ``healpix9`` column if present, else compute it."""
    if "healpix9" in frame.columns:
        return frame["healpix9"].to_numpy(dtype="int64")
    return hpgeom.angle_to_pixel(
        nside,
        frame["ra"].to_numpy(dtype=float),
        frame["dec"].to_numpy(dtype=float),
        nest=True,
        lonlat=True,
        degrees=True,
    ).astype("int64")


def pixel_scale_arcsec(nside: int) -> float:
    """Approximate pixel side length in arcsec."""
    return float(np.sqrt(hpgeom.nside_to_pixel_area(nside, degrees=True)) * 3600.0)


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


def load_sql() -> str:
    return SQL_PATH.read_text(encoding="utf-8")


def render_sql(
    config: PipelineConfig,
    *,
    candidates: str,
    pool: str,
    candidate_pixels: str,
) -> str:
    """Substitute table names and thresholds into ``sql/pair_search.sql``."""
    pair = config.pair_search
    return (
        load_sql()
        .replace("{candidates}", candidates)
        .replace("{pool}", pool)
        .replace("{candidate_pixels}", candidate_pixels)
        .replace("{radius_arcsec_min}", repr(float(pair.radius_arcsec_min)))
        .replace("{radius_arcsec}", repr(float(pair.radius_arcsec)))
        .replace("{time_gap_days_max}", repr(float(pair.time_gap_days_max)))
    )


def _empty_pairs() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="float64") for name in PAIR_COLUMNS}).astype(
        {"object_id_1": "int64", "object_id_2": "int64"}
    )


def _find_pairs_local(
    candidates: pd.DataFrame, pool: pd.DataFrame, *, config: PipelineConfig
) -> pd.DataFrame:
    """Restrict the pool to the candidates' pixels, then ``search_around_sky``."""
    pair = config.pair_search
    if candidates.empty or pool.empty:
        return _empty_pairs()

    pixel_map = candidate_pixel_map(candidates, config)
    wanted = set(pixel_map["healpix9"].tolist())
    pool_pixels = _healpix_of(pool, nside=pair.healpix_nside)
    nearby = pool.loc[np.isin(pool_pixels, list(wanted))].reset_index(drop=True)
    logger.info(
        "pixel binning: %d pool rows -> %d in the candidates' %d pixels",
        len(pool),
        len(nearby),
        len(wanted),
    )
    if nearby.empty:
        return _empty_pairs()

    cand_coords = SkyCoord(
        ra=candidates["ra"].to_numpy() * u.deg, dec=candidates["dec"].to_numpy() * u.deg
    )
    pool_coords = SkyCoord(ra=nearby["ra"].to_numpy() * u.deg, dec=nearby["dec"].to_numpy() * u.deg)

    # `a.search_around_sky(b, r)` returns indices into `b` first, then into `a`.
    idx_pool, idx_cand, sep2d, _ = cand_coords.search_around_sky(
        pool_coords, pair.radius_arcsec * u.arcsec
    )
    if len(idx_cand) == 0:
        return _empty_pairs()

    left = candidates.iloc[idx_cand].reset_index(drop=True)
    right = nearby.iloc[idx_pool].reset_index(drop=True)
    separation = sep2d.arcsec

    gap = np.maximum(
        0.0,
        np.maximum(
            left["firstDiaSourceMjdTai"].to_numpy(), right["firstDiaSourceMjdTai"].to_numpy()
        )
        - np.minimum(
            left["lastDiaSourceMjdTai"].to_numpy(), right["lastDiaSourceMjdTai"].to_numpy()
        ),
    )

    id_a = left["diaObjectId"].to_numpy(dtype="int64")
    id_b = right["diaObjectId"].to_numpy(dtype="int64")

    keep = (
        (id_a != id_b)
        & (separation >= pair.radius_arcsec_min)
        & (separation <= pair.radius_arcsec)
        & (gap < pair.time_gap_days_max)
    )
    if not keep.any():
        return _empty_pairs()

    left, right = left[keep].reset_index(drop=True), right[keep].reset_index(drop=True)
    id_a, id_b = id_a[keep], id_b[keep]
    separation, gap = separation[keep], gap[keep]

    # Orient every column consistently with object_id_1/object_id_2.
    first_is_a = id_a < id_b
    frame = pd.DataFrame(
        {
            "object_id_1": np.where(first_is_a, id_a, id_b).astype("int64"),
            "object_id_2": np.where(first_is_a, id_b, id_a).astype("int64"),
            "ra_1": np.where(first_is_a, left["ra"], right["ra"]),
            "dec_1": np.where(first_is_a, left["dec"], right["dec"]),
            "ra_2": np.where(first_is_a, right["ra"], left["ra"]),
            "dec_2": np.where(first_is_a, right["dec"], left["dec"]),
            "first_mjd_1": np.where(
                first_is_a, left["firstDiaSourceMjdTai"], right["firstDiaSourceMjdTai"]
            ),
            "last_mjd_1": np.where(
                first_is_a, left["lastDiaSourceMjdTai"], right["lastDiaSourceMjdTai"]
            ),
            "first_mjd_2": np.where(
                first_is_a, right["firstDiaSourceMjdTai"], left["firstDiaSourceMjdTai"]
            ),
            "last_mjd_2": np.where(
                first_is_a, right["lastDiaSourceMjdTai"], left["lastDiaSourceMjdTai"]
            ),
            "separation_arcsec": separation,
            "time_gap_days": gap,
        }
    )
    return _dedupe(frame)


def _dedupe(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop the mirrored (B,A) row that appears when both members are candidates."""
    return (
        frame.sort_values(["object_id_1", "object_id_2"])
        .drop_duplicates(subset=["object_id_1", "object_id_2"], ignore_index=True)
        .reset_index(drop=True)
    )


def _find_pairs_duckdb(
    candidates: pd.DataFrame, pool: pd.DataFrame, *, config: PipelineConfig
) -> pd.DataFrame:
    """Run ``sql/pair_search.sql`` against in-memory frames."""
    import duckdb

    if candidates.empty or pool.empty:
        return _empty_pairs()

    pixel_map = candidate_pixel_map(candidates, config)
    pool_with_pixels = pool.copy()
    if "healpix9" not in pool_with_pixels.columns:
        pool_with_pixels["healpix9"] = _healpix_of(pool, nside=config.pair_search.healpix_nside)

    connection = duckdb.connect()
    try:
        connection.register("candidates", candidates)
        connection.register("pool", pool_with_pixels)
        connection.register("candidate_pixels", pixel_map)
        sql = render_sql(
            config, candidates="candidates", pool="pool", candidate_pixels="candidate_pixels"
        )
        result = connection.execute(sql).fetch_df()
    finally:
        connection.close()

    if result.empty:
        return _empty_pairs()
    return _dedupe(result[PAIR_COLUMNS])


def find_pairs(
    candidates: pd.DataFrame,
    pool: pd.DataFrame | None = None,
    *,
    config: PipelineConfig,
    backend: Backend = "local",
) -> pd.DataFrame:
    """Find companions for every candidate.

    Args:
        candidates: the candidate objects.
        pool: the unfiltered companion pool. Defaults to ``candidates``, with a
            warning: companions that fail the candidate filters are then missed.
    """
    if pool is None:
        logger.warning(
            "find_pairs called without a pool; falling back to candidates-vs-candidates. "
            "A companion may have failed the candidate filters, so this will miss "
            "real systems. Pass the unfiltered pool."
        )
        pool = candidates

    if backend == "local":
        return _find_pairs_local(candidates, pool, config=config)
    if backend == "duckdb":
        return _find_pairs_duckdb(candidates, pool, config=config)
    if backend == "bigquery":
        raise NotImplementedError(
            "the BigQuery backend is not implemented here; use lenssn.partb.pittgoogle"
        )
    raise ValueError(f"unknown backend {backend!r}")


def find_pairs_via_pool(
    candidates: pd.DataFrame,
    pool_source: Any,
    *,
    config: PipelineConfig,
    start_mjd: float | None = None,
    end_mjd: float | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Run the pair search against a pool provider, by what it declares it can do.

    * ``bulk_window``: fetch every object in the window once, then join locally.
    * ``cone`` only: one cone of exactly ``radius_arcsec`` around each candidate,
      which contains every companion. Refused for a provider whose hourly call
      limit cannot cover one request per candidate.
    """
    from lenssn.pools import PoolUnsupportedError, empty_pool

    if candidates.empty:
        return _empty_pairs()

    caps = pool_source.capabilities
    radius = config.pair_search.radius_arcsec

    if caps.bulk_window:
        try:
            pool = pool_source.fetch_window(start_mjd=start_mjd, end_mjd=end_mjd)
            logger.info("pool: %d objects from %s (bulk window)", len(pool), pool_source.name)
            return find_pairs(candidates, pool, config=config, backend="local")
        except PoolUnsupportedError:
            logger.info("%s declined a bulk window; falling back to cones", pool_source.name)

    if not caps.cone:
        raise PoolUnsupportedError(
            f"provider {pool_source.name!r} supports neither bulk windows nor cone "
            f"searches; it cannot supply a companion pool"
        )
    if not caps.safe_for_per_candidate_loop:
        raise PoolUnsupportedError(
            f"provider {pool_source.name!r} allows only "
            f"{caps.max_calls_per_hour} calls/hour, so one cone per candidate is "
            f"not viable ({len(candidates)} candidates needed)."
        )

    frames: list[pd.DataFrame] = []
    rows = candidates.itertuples(index=False)
    if progress:
        from tqdm import tqdm

        rows = tqdm(rows, total=len(candidates), desc=f"cones via {pool_source.name}")

    for row in rows:
        try:
            frames.append(pool_source.fetch_cone(float(row.ra), float(row.dec), radius))
        except Exception as exc:  # a failed cone is logged and skipped
            logger.warning("cone failed at (%.5f, %.5f): %s", row.ra, row.dec, exc)

    pool = (
        pd.concat(frames, ignore_index=True).drop_duplicates(subset="diaObjectId")
        if frames
        else empty_pool()
    )
    logger.info(
        "pool: %d unique objects from %d cones via %s",
        len(pool),
        len(frames),
        pool_source.name,
    )
    if pool.empty:
        return _empty_pairs()

    pool = _ensure_intervals(pool, pool_source)
    # The candidates are a subset of the pool; give them its rebuilt intervals
    # so that both sides of a pair carry full intervals.
    candidates = _adopt_intervals(candidates, pool)
    return find_pairs(candidates, pool, config=config, backend="local")


def _ensure_intervals(pool: pd.DataFrame, pool_source: Any) -> pd.DataFrame:
    """Rebuild activity intervals when the provider says they are incomplete.

    A cone-search provider returns one row per object, with first and last
    detection collapsed to one epoch; the time-gap test needs full intervals.
    """
    caps = getattr(pool_source, "capabilities", None)
    if caps is None or caps.intervals_complete:
        return pool
    rebuild = getattr(pool_source, "rebuild_intervals", None)
    if rebuild is None:
        logger.warning(
            "%s reports intervals_complete=False but offers no rebuild_intervals; "
            "the temporal criterion will compare single epochs, not intervals",
            pool_source.name,
        )
        return pool
    logger.info("rebuilding activity intervals via %s", pool_source.name)
    return rebuild(pool)


def _adopt_intervals(candidates: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """Copy the pool's corrected intervals onto the candidate rows."""
    if candidates.empty or pool.empty:
        return candidates
    corrected = pool.set_index("diaObjectId")
    out = candidates.copy()
    for column in ("firstDiaSourceMjdTai", "lastDiaSourceMjdTai", "nDiaSources"):
        if column in corrected.columns:
            mapped = out["diaObjectId"].map(corrected[column])
            out[column] = mapped.fillna(out[column])
    out["nDiaSources"] = out["nDiaSources"].astype("int64")
    return out


def multiplicity(pairs: pd.DataFrame) -> pd.Series:
    """Number of companions of each object."""
    if pairs.empty:
        return pd.Series(dtype="int64")
    stacked = pd.concat([pairs["object_id_1"], pairs["object_id_2"]], ignore_index=True)
    return stacked.value_counts()
