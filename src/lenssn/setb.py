"""Set B assembly from a candidate table and a pair table.

.. code-block:: text

    Set A   Sherlock-filtered objects from Lasair
    Pool    unfiltered objects near A, from a second broker
    Set X   every object in a space-time match, both members
    Set Y   objects in A with no match
    Set B   = X union Y

Set A is matched against the unfiltered pool and both members of a match are
kept, so X includes companions that are not in A and B is larger than A.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from lenssn.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("setb")

#: Values of the ``set_tag`` column.
TAG_MATCHED = "X"
TAG_STANDALONE = "Y"

SETB_COLUMNS = [
    "diaObjectId",
    "ra",
    "dec",
    "firstDiaSourceMjdTai",
    "lastDiaSourceMjdTai",
    "nDiaSources",
    # Provenance and membership.
    "set_tag",  # "X" (in a match) or "Y" (standalone)
    "in_set_a",  # True if Sherlock-selected; False = pool-only companion
    "n_companions",  # 0 for Y
    "companion_ids",  # comma-separated, empty for Y
    "min_separation_arcsec",  # NaN for Y
    "min_time_gap_days",  # NaN for Y
    "sherlock_classification",  # only meaningful when in_set_a
]


def assemble(
    candidates: pd.DataFrame,
    pairs: pd.DataFrame,
    pool: pd.DataFrame | None = None,
    *,
    config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Build Set B from the candidate set and the pair table.

    Args:
        candidates: Set A -- Sherlock-filtered objects.
        pairs: one row per matched pair.
        pool: the unfiltered pool the pairs came from. Supplies coordinates
            and intervals for companions that are not in A; without it those
            companions are listed with NaN geometry.

    Returns:
        One row per unique object, tagged X or Y.
    """
    if candidates.empty:
        logger.warning("empty candidate set; Set B is empty")
        return _empty()

    # The pool, when given, is a superset of the candidates.
    known = pool if pool is not None and not pool.empty else candidates
    known = known.drop_duplicates(subset="diaObjectId").set_index("diaObjectId")

    matched_ids: set[int] = set()
    companions: dict[int, list[int]] = {}
    separations: dict[int, list[float]] = {}
    gaps: dict[int, list[float]] = {}

    if not pairs.empty:
        for row in pairs.itertuples(index=False):
            a, b = int(row.object_id_1), int(row.object_id_2)
            matched_ids.update((a, b))
            # Symmetric: each member records the other as a companion.
            for this, other in ((a, b), (b, a)):
                companions.setdefault(this, []).append(other)
                separations.setdefault(this, []).append(float(row.separation_arcsec))
                gaps.setdefault(this, []).append(float(row.time_gap_days))

    candidate_ids = set(candidates["diaObjectId"].astype("int64"))
    # X = every object in a match, pool-only companions included.
    # Y = candidates that matched nothing.
    all_ids = sorted(candidate_ids | matched_ids)

    sherlock = (
        candidates.drop_duplicates(subset="diaObjectId")
        .set_index("diaObjectId")
        .get("sherlock_classification")
        if "sherlock_classification" in candidates.columns
        else None
    )

    rows: list[dict[str, object]] = []
    for object_id in all_ids:
        is_matched = object_id in matched_ids
        info = known.loc[object_id] if object_id in known.index else None
        comps = companions.get(object_id, [])
        rows.append(
            {
                "diaObjectId": object_id,
                "ra": float(info["ra"]) if info is not None else np.nan,
                "dec": float(info["dec"]) if info is not None else np.nan,
                "firstDiaSourceMjdTai": (
                    float(info["firstDiaSourceMjdTai"]) if info is not None else np.nan
                ),
                "lastDiaSourceMjdTai": (
                    float(info["lastDiaSourceMjdTai"]) if info is not None else np.nan
                ),
                "nDiaSources": int(info["nDiaSources"]) if info is not None else 0,
                "set_tag": TAG_MATCHED if is_matched else TAG_STANDALONE,
                "in_set_a": object_id in candidate_ids,
                "n_companions": len(comps),
                "companion_ids": ",".join(str(c) for c in sorted(set(comps))),
                "min_separation_arcsec": (
                    min(separations[object_id]) if object_id in separations else np.nan
                ),
                "min_time_gap_days": (min(gaps[object_id]) if object_id in gaps else np.nan),
                "sherlock_classification": (
                    sherlock.get(object_id) if sherlock is not None else None
                ),
            }
        )

    frame = pd.DataFrame(rows, columns=SETB_COLUMNS)
    frame["diaObjectId"] = frame["diaObjectId"].astype("int64")
    frame["nDiaSources"] = frame["nDiaSources"].astype("int64")

    n_x = int((frame["set_tag"] == TAG_MATCHED).sum())
    n_pool_only = int((~frame["in_set_a"]).sum())
    logger.info(
        "Set B: %d objects (X=%d, Y=%d); %d are pool-only companions never in Set A",
        len(frame),
        n_x,
        len(frame) - n_x,
        n_pool_only,
    )
    if len(frame) < len(candidates):
        # Cannot happen by construction; checked because it would mean lost objects.
        logger.error(
            "Set B (%d) is SMALLER than Set A (%d) -- objects were lost",
            len(frame),
            len(candidates),
        )
    return frame


def _empty() -> pd.DataFrame:
    frame = pd.DataFrame({name: pd.Series(dtype="object") for name in SETB_COLUMNS})
    return frame.astype({"diaObjectId": "int64", "nDiaSources": "int64", "n_companions": "int64"})


def summary(setb: pd.DataFrame) -> dict[str, object]:
    """Summary counts of a Set B table."""
    if setb.empty:
        return {"n_total": 0, "n_matched_X": 0, "n_standalone_Y": 0}
    matched = setb["set_tag"] == TAG_MATCHED
    return {
        "n_total": len(setb),
        "n_matched_X": int(matched.sum()),
        "n_standalone_Y": int((~matched).sum()),
        "n_from_set_a": int(setb["in_set_a"].sum()),
        "n_pool_only_companions": int((~setb["in_set_a"]).sum()),
        "max_companions": int(setb["n_companions"].max()),
        "median_separation_arcsec": float(setb.loc[matched, "min_separation_arcsec"].median())
        if matched.any()
        else None,
        "median_time_gap_days": float(setb.loc[matched, "min_time_gap_days"].median())
        if matched.any()
        else None,
        "n_missing_geometry": int(setb["ra"].isna().sum()),
    }
