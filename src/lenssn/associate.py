"""Space-time association of diaObjects, and the assembly of Set B.

Two objects are associated when they pass a spatial and a temporal test.

Spatial, by ``method``:

``object``
    The two objects' representative positions lie within the radius.
``alert``
    Any detection of one lies within the radius of any detection of the other.

Temporal: only alerts observed up to T2, the end of Set A's window, are
used. With X a Set A object and Y the other object of the pair::

    gap = MAX(0, first_X - last_Y)
    associated if gap <= time_window_days

i.e. Y has an alert between X's earliest alert minus ``time_window_days``
and T2. When both are Set A objects, either may play X.

Associations are grouped transitively: A-B and B-C form one group {A, B, C}.

Set B has one row per object, tagged X (in a match; companions outside Set A
included) or Y (a Set A object that matched nothing). A retrieved pool object
that matched nothing is in neither.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

from lenssn.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("associate")

SpatialMethod = Literal["object", "alert"]
SPATIAL_METHODS: tuple[str, ...] = ("object", "alert")

#: Columns an object table must carry: a position and an observing span.
OBJECT_COLUMNS = ["diaObjectId", "ra", "dec", "firstDiaSourceMjdTai", "lastDiaSourceMjdTai"]

#: Columns an alert table must carry, for ``method="alert"``.
ALERT_COLUMNS = ["diaObjectId", "ra", "dec", "midpointMjdTai"]

#: The group view of Set B: one row per association group.
GROUP_COLUMNS = [
    "assoc_id",
    "n_objects",  # 1 = singleton, >1 = matched
    "dia_object_ids",  # comma-separated diaObjectIds
    "is_matched",
    "ra",  # mean position of the members
    "dec",
    "first_mjd",  # earliest detection across the group
    "last_mjd",  # latest detection across the group
    "min_separation_arcsec",  # tightest link, NaN if singleton
    "min_time_gap_days",  # smallest range gap among the links
    "max_time_gap_days",  # largest range gap
    "spatial_method",
    "n_from_set_a",  # members in Set A (-1 = not tracked)
    "n_pool_only",  # members found only in the pool (-1 = not tracked)
]

#: Set B: one row per object, each object exactly once. X = every object in a
#: match, Y = Set A objects that matched nothing. A companion tied to several
#: Set A objects is one row, with all its ties in ``companion_ids``.
SETB_COLUMNS = [
    "diaObjectId",
    "set_tag",  # "X" (in a match) or "Y" (Set A object with no match)
    "in_set_a",  # False = companion found only in the pool
    "ra",
    "dec",
    "firstDiaSourceMjdTai",
    "lastDiaSourceMjdTai",
    "nDiaSources",
    "n_companions",  # 0 for Y
    "companion_ids",  # comma-separated diaObjectIds tied to this object; empty for Y
    "min_separation_arcsec",  # tightest tie, NaN for Y
    "min_time_gap_days",  # smallest range gap among the ties, NaN for Y
    "assoc_id",  # transitive group id (A-B and B-C share one)
    "n_in_group",  # size of that group; 1 for Y
    "spatial_method",
    "sherlock_classification",  # only meaningful when in_set_a
]


# Temporal test


def companion_gap_days(first_x: Any, last_y: Any) -> Any:
    """``MAX(0, first_x - last_y)``: how long before Set A object X's earliest
    alert the other object Y was last seen. Accepts arrays."""
    return np.maximum(0.0, np.asarray(first_x, dtype=float) - np.asarray(last_y, dtype=float))


# Which alerts are used: those observed up to T2, the same in every route

#: Columns of a Set A table holding Part A's window ``[T1, T2]`` in MJD.
WINDOW_START, WINDOW_END = "window_start_mjd", "window_end_mjd"

#: Upper bound passed where "no upper bound" is meant (MJD 1e6 is year ~4600).
OPEN_END_MJD = 1.0e6


def set_a_window(set_a: pd.DataFrame) -> tuple[float, float]:
    """Part A's window ``[T1, T2]`` as recorded in Set A.

    A Set A file written before the window was recorded has no such columns;
    T1 is then taken as its earliest first detection, which lies inside the
    window by construction, and T2 is left open.
    """
    if WINDOW_START in set_a.columns and set_a[WINDOW_START].notna().any():
        t1 = float(set_a[WINDOW_START].min())
        t2 = (
            float(set_a[WINDOW_END].max())
            if WINDOW_END in set_a.columns and set_a[WINDOW_END].notna().any()
            else OPEN_END_MJD
        )
        return t1, t2
    if "firstDiaSourceMjdTai" in set_a.columns and set_a["firstDiaSourceMjdTai"].notna().any():
        t1 = float(set_a["firstDiaSourceMjdTai"].min())
        logger.warning(
            "Set A records no window; T1 is taken as its earliest first detection "
            "(MJD %.4f), T2 is left open",
            t1,
        )
        return t1, OPEN_END_MJD
    raise ValueError(
        f"Set A records no window ({WINDOW_START}, {WINDOW_END}) and no first "
        "detection, so the upper time limit cannot be set"
    )


def window_stats(set_a: pd.DataFrame) -> dict[str, Any]:
    """Set A's window, for a run's statistics."""
    t1, t2 = set_a_window(set_a)
    return {"window_t1_mjd": t1, "window_t2_mjd": None if t2 >= OPEN_END_MJD else t2}


def alerts_up_to(alerts: pd.DataFrame, t2: float) -> pd.DataFrame:
    """The alerts observed at or before ``t2``."""
    if alerts.empty or "midpointMjdTai" not in alerts.columns:
        return alerts
    times = pd.to_numeric(alerts["midpointMjdTai"], errors="coerce")
    return alerts[(times <= t2).to_numpy()].reset_index(drop=True)


def spans_from_alerts(objects: pd.DataFrame, alerts: pd.DataFrame) -> pd.DataFrame:
    """Set each object's first and last detection and count from ``alerts``.

    An object with no alert gets no span (NaN) and a count of 0; no span is
    taken from anywhere else.
    """
    intervals = _intervals_from_history(alerts)
    out = objects.copy()
    ids = out["diaObjectId"].astype("int64")
    if not intervals.empty:
        intervals.index = intervals.index.astype("int64")
    for column in ("firstDiaSourceMjdTai", "lastDiaSourceMjdTai"):
        out[column] = ids.map(intervals[column]).astype(float) if not intervals.empty else np.nan
    out["nDiaSources"] = (
        ids.map(intervals["nDiaSources"]).fillna(0).astype("int64") if not intervals.empty else 0
    )
    return out


# Spatial test: both methods use one cross-match


def _empty_links() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "object_id_1": pd.Series(dtype="int64"),
            "object_id_2": pd.Series(dtype="int64"),
            "separation_arcsec": pd.Series(dtype="float64"),
        }
    )


def _cross_match(
    ra: np.ndarray,
    dec: np.ndarray,
    owner: np.ndarray,
    *,
    radius_arcsec: float,
    radius_arcsec_min: float,
) -> pd.DataFrame:
    """Cross-match points; return pairs of owners with their smallest separation.

    ``owner`` gives the diaObject each point belongs to: one point per object
    for ``method="object"``, one per alert for ``method="alert"``.
    """
    if len(ra) < 2:
        return _empty_links()

    coords = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    idx_a, idx_b, sep, _ = coords.search_around_sky(coords, radius_arcsec * u.arcsec)

    owner_a, owner_b = owner[idx_a], owner[idx_b]
    separation = sep.arcsec
    keep = (
        # search_around_sky returns both (i,j) and (j,i); keep each once.
        (idx_a < idx_b)
        & (owner_a != owner_b)  # points of one object never link it to itself
        & (separation >= radius_arcsec_min)
        & (separation <= radius_arcsec)
    )
    if not keep.any():
        return _empty_links()

    pairs = pd.DataFrame(
        {
            "object_id_1": np.minimum(owner_a[keep], owner_b[keep]),
            "object_id_2": np.maximum(owner_a[keep], owner_b[keep]),
            "separation_arcsec": separation[keep],
        }
    )
    # Several point-pairs can link the same two objects; keep the tightest.
    return (
        pairs.groupby(["object_id_1", "object_id_2"], as_index=False)
        .agg(separation_arcsec=("separation_arcsec", "min"))
        .sort_values(["object_id_1", "object_id_2"], ignore_index=True)
    )


def _restrict_to_anchors(links: pd.DataFrame, anchors: set[int] | None) -> pd.DataFrame:
    """Keep only links that touch an anchor (Set A) object; ``None`` keeps all."""
    if anchors is None or links.empty:
        return links
    keep = links["object_id_1"].isin(anchors) | links["object_id_2"].isin(anchors)
    return links[keep].reset_index(drop=True)


def spatial_links(
    objects: pd.DataFrame,
    photometry: pd.DataFrame | None = None,
    *,
    method: SpatialMethod = "object",
    radius_arcsec: float,
    radius_arcsec_min: float = 0.0,
    anchors: set[int] | None = None,
) -> pd.DataFrame:
    """Object pairs that are spatially close, by the chosen method."""
    if method not in SPATIAL_METHODS:
        raise ValueError(f"method must be one of {SPATIAL_METHODS}, not {method!r}")

    if method == "object":
        missing = [c for c in ("diaObjectId", "ra", "dec") if c not in objects.columns]
        if missing:
            raise ValueError(f"objects is missing {missing}")
        frame = objects.dropna(subset=["ra", "dec"]).drop_duplicates(subset="diaObjectId")
        return _restrict_to_anchors(
            _cross_match(
                frame["ra"].to_numpy(dtype=float),
                frame["dec"].to_numpy(dtype=float),
                frame["diaObjectId"].to_numpy(),
                radius_arcsec=radius_arcsec,
                radius_arcsec_min=radius_arcsec_min,
            ),
            anchors,
        )

    if photometry is None:
        raise ValueError("method='alert' needs a photometry table (one row per alert)")
    missing = [c for c in ("diaObjectId", "ra", "dec") if c not in photometry.columns]
    if missing:
        raise ValueError(f"photometry is missing {missing}")
    frame = photometry.dropna(subset=["ra", "dec"])
    return _restrict_to_anchors(
        _cross_match(
            frame["ra"].to_numpy(dtype=float),
            frame["dec"].to_numpy(dtype=float),
            frame["diaObjectId"].to_numpy(),
            radius_arcsec=radius_arcsec,
            radius_arcsec_min=radius_arcsec_min,
        ),
        anchors,
    )


# Spatial and temporal tests combined


def apply_temporal(
    pairs: pd.DataFrame,
    objects: pd.DataFrame,
    *,
    time_window_days: float,
    anchors: set[int] | None = None,
) -> pd.DataFrame:
    """Keep the pairs whose companion was seen at most ``time_window_days``
    before the Set A object's earliest alert, or later.

    ``time_gap_days = MAX(0, first_X - last_Y)`` with X the Set A object;
    when both are in ``anchors`` (or ``anchors`` is None) the smaller of the
    two ways round is used.
    """
    if pairs.empty:
        return pairs.assign(time_gap_days=pd.Series(dtype="float64"))

    ranges = objects.drop_duplicates(subset="diaObjectId").set_index("diaObjectId")
    first, last = ranges["firstDiaSourceMjdTai"], ranges["lastDiaSourceMjdTai"]

    out = pairs.copy()
    id_1, id_2 = out["object_id_1"], out["object_id_2"]
    one_is_x = id_1.isin(anchors).to_numpy() if anchors is not None else np.ones(len(out), bool)
    two_is_x = id_2.isin(anchors).to_numpy() if anchors is not None else np.ones(len(out), bool)
    gap_1 = companion_gap_days(id_1.map(first).to_numpy(dtype=float), id_2.map(last))
    gap_2 = companion_gap_days(id_2.map(first).to_numpy(dtype=float), id_1.map(last))
    gap_1 = np.where(one_is_x, gap_1, np.inf)
    gap_2 = np.where(two_is_x, gap_2, np.inf)
    # An unknown span (NaN) one way round is ignored if the other way is known.
    gap = np.fmin(gap_1, gap_2)
    out["time_gap_days"] = np.where(np.isinf(gap), np.nan, gap)
    # A pair with an unknown span cannot be tested and is dropped.
    before = len(out)
    out = out[out["time_gap_days"].notna()]
    if len(out) < before:
        logger.warning("%d pair(s) dropped: missing activity range", before - len(out))
    return out[out["time_gap_days"] <= time_window_days].reset_index(drop=True)


def group_objects(object_ids: list[int], links: pd.DataFrame) -> dict[int, int]:
    """Transitive grouping: ``diaObjectId -> assoc_id`` (union-find)."""
    parent: dict[int, int] = {int(o): int(o) for o in object_ids}

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]  # path halving
            node = parent[node]
        return node

    for row in links.itertuples(index=False):
        a, b = int(row.object_id_1), int(row.object_id_2)
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    roots = sorted({find(o) for o in parent})
    assoc_of_root = {root: index for index, root in enumerate(roots)}
    return {obj: assoc_of_root[find(obj)] for obj in parent}


def _empty_groups() -> pd.DataFrame:
    frame = pd.DataFrame({name: pd.Series(dtype="float64") for name in GROUP_COLUMNS})
    return frame.astype({"assoc_id": "int64", "n_objects": "int64", "is_matched": "bool"})


def associate(
    objects: pd.DataFrame,
    photometry: pd.DataFrame | None = None,
    *,
    config: PipelineConfig,
    method: SpatialMethod = "object",
    anchors: set[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Associate objects in space and time and group them transitively.

    Returns ``(groups, links)``: the group table and the pairs that passed
    both tests. ``anchors`` restricts links to those touching a Set A object;
    ``None`` compares all objects with all.
    """
    pair = config.pair_search
    close = spatial_links(
        objects,
        photometry,
        method=method,
        radius_arcsec=pair.radius_arcsec,
        radius_arcsec_min=pair.radius_arcsec_min,
        anchors=anchors,
    )
    links = apply_temporal(close, objects, time_window_days=pair.time_gap_days_max, anchors=anchors)
    logger.info(
        "method=%s: %d spatially close pairs -> %d also within %.0f d",
        method,
        len(close),
        len(links),
        pair.time_gap_days_max,
    )

    return _build_groups(objects, links, method=method, anchors=anchors), links


def _mean_ra(ra: pd.Series) -> float:
    """Mean right ascension in degrees, also for members on both sides of 0."""
    first = float(ra.iloc[0])
    return float((first + ((ra - first + 180.0) % 360.0 - 180.0).mean()) % 360.0)


def _build_groups(
    objects: pd.DataFrame,
    links: pd.DataFrame,
    *,
    method: str,
    anchors: set[int] | None = None,
) -> pd.DataFrame:
    """Group the links transitively into the group table.

    With ``anchors`` given, a group is kept only if it contains a Set A
    member, so a retrieved pool object that matched nothing is left out and
    the result does not depend on how many objects a route retrieves.
    ``anchors=None`` keeps every object.
    """
    ids = sorted(set(objects["diaObjectId"].astype("int64")))
    if not ids:
        return _empty_groups()
    assoc = group_objects(ids, links)

    if anchors is not None:
        keep_groups = {assoc[o] for o in ids if o in anchors}
        dropped = {o for o, a in assoc.items() if a not in keep_groups}
        if dropped:
            logger.info(
                "dropped %d retrieved object(s) that matched nothing and were not in Set A "
                "(retrieval scaffolding, not Set B members)",
                len(dropped),
            )
            assoc = {o: a for o, a in assoc.items() if a in keep_groups}
            ids = [o for o in ids if o in assoc]
            objects = objects[objects["diaObjectId"].astype("int64").isin(assoc)]
            links = links[links["object_id_1"].isin(assoc) & links["object_id_2"].isin(assoc)]
            # Numbered among the groups kept, as in the per-object Set B.
            rank = {a: k for k, a in enumerate(sorted(keep_groups))}
            assoc = {o: rank[a] for o, a in assoc.items()}

    frame = objects.drop_duplicates(subset="diaObjectId").copy()
    frame["assoc_id"] = frame["diaObjectId"].map(assoc)
    stats = frame.groupby("assoc_id").agg(
        ra=("ra", _mean_ra),
        dec=("dec", "mean"),
        first_mjd=("firstDiaSourceMjdTai", "min"),
        last_mjd=("lastDiaSourceMjdTai", "max"),
    )

    members: dict[int, list[int]] = {}
    for object_id, assoc_id in assoc.items():
        members.setdefault(assoc_id, []).append(int(object_id))

    link_stats: dict[int, dict[str, float]] = {}
    for row in links.itertuples(index=False):
        assoc_id = assoc[int(row.object_id_1)]
        entry = link_stats.setdefault(assoc_id, {"sep": np.inf, "tmin": np.inf, "tmax": -np.inf})
        entry["sep"] = min(entry["sep"], float(row.separation_arcsec))
        entry["tmin"] = min(entry["tmin"], float(row.time_gap_days))
        entry["tmax"] = max(entry["tmax"], float(row.time_gap_days))

    rows = []
    for assoc_id in sorted(members):
        member_ids = sorted(members[assoc_id])
        info = stats.loc[assoc_id] if assoc_id in stats.index else None
        link = link_stats.get(assoc_id)
        rows.append(
            {
                "assoc_id": assoc_id,
                "n_objects": len(member_ids),
                "dia_object_ids": ",".join(str(m) for m in member_ids),
                "is_matched": len(member_ids) > 1,
                "ra": float(info["ra"]) if info is not None else np.nan,
                "dec": float(info["dec"]) if info is not None else np.nan,
                "first_mjd": float(info["first_mjd"]) if info is not None else np.nan,
                "last_mjd": float(info["last_mjd"]) if info is not None else np.nan,
                "min_separation_arcsec": link["sep"] if link else np.nan,
                "min_time_gap_days": link["tmin"] if link else np.nan,
                "max_time_gap_days": link["tmax"] if link else np.nan,
                "spatial_method": method,
                "n_from_set_a": (
                    sum(1 for m in member_ids if m in anchors) if anchors is not None else -1
                ),
                "n_pool_only": (
                    sum(1 for m in member_ids if m not in anchors) if anchors is not None else -1
                ),
            }
        )

    setb = pd.DataFrame(rows, columns=GROUP_COLUMNS)
    matched = int(setb["is_matched"].sum())
    logger.info(
        "Set B: %d associations (%d matched, %d singletons) covering %d objects",
        len(setb),
        matched,
        len(setb) - matched,
        int(setb["n_objects"].sum()),
    )
    return setb


# Part B over a cone broker: retrieval around Set A, then association


def _intervals_from_history(history: pd.DataFrame) -> pd.DataFrame:
    """``diaObjectId -> (first, last, n)`` from one row per detection."""
    if history.empty or "midpointMjdTai" not in history.columns:
        return pd.DataFrame(columns=["firstDiaSourceMjdTai", "lastDiaSourceMjdTai", "nDiaSources"])
    epochs = history.dropna(subset=["midpointMjdTai"])
    if "diaSourceId" in epochs.columns:  # an archive can hold the same alert twice
        epochs = epochs.drop_duplicates(["diaObjectId", "diaSourceId"])
    if epochs.empty:
        return pd.DataFrame(columns=["firstDiaSourceMjdTai", "lastDiaSourceMjdTai", "nDiaSources"])
    out = epochs.groupby("diaObjectId")["midpointMjdTai"].agg(["min", "max", "count"])
    out.columns = ["firstDiaSourceMjdTai", "lastDiaSourceMjdTai", "nDiaSources"]
    return out


def _apply_intervals(objects: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    """Overwrite the observing spans of objects that have a history; keep the rest."""
    if intervals.empty:
        return objects
    out = objects.copy()
    for column in ("firstDiaSourceMjdTai", "lastDiaSourceMjdTai", "nDiaSources"):
        mapped = out["diaObjectId"].map(intervals[column])
        # nDiaSources may be absent from the object table; it is then created.
        out[column] = mapped.fillna(out[column]) if column in out.columns else mapped
    if "nDiaSources" in out.columns:
        out["nDiaSources"] = out["nDiaSources"].fillna(0).astype("int64")
    return out


def _fetch_histories(pool_source: Any, ids: list[int], *, config: PipelineConfig) -> pd.DataFrame:
    fetch = getattr(pool_source, "fetch_source_histories", None)
    if fetch is None:
        raise NotImplementedError(
            f"provider {pool_source.name!r} has no fetch_source_histories; "
            f"the activity interval cannot be reconstructed, so the temporal "
            f"criterion would be computed between two points instead of two ranges"
        )
    if not ids:
        return pd.DataFrame(columns=["diaObjectId", "diaSourceId", "midpointMjdTai", "ra", "dec"])
    return fetch(ids, chunk_size=config.associate.history_chunk_size)


def _cone_centres(candidates: pd.DataFrame) -> list[tuple[int, float, float]]:
    return [
        (int(row.diaObjectId), float(row.ra), float(row.dec))
        for row in candidates.itertuples(index=False)
    ]


def _stop_mjds(candidates: pd.DataFrame, *, t2: float) -> dict[int, float] | None:
    """Per candidate, the latest first detection a companion may have: T2.

    A companion needs an alert at or before T2. This is the only part of the
    time test a position search can apply, and only where the broker's date
    condition acts on an object's first detection. ``None`` when T2 is open.
    """
    if t2 >= OPEN_END_MJD:
        return None
    return {int(i): float(t2) for i in candidates["diaObjectId"]}


def at_positions_of(set_a: pd.DataFrame, objects: pd.DataFrame) -> pd.DataFrame:
    """Set A at the positions the object table gives its members."""
    at = objects.drop_duplicates("diaObjectId")
    at = at.set_index(at["diaObjectId"].astype("int64"))
    ids = set_a["diaObjectId"].astype("int64")
    return set_a.assign(
        ra=ids.map(at["ra"]).astype(float).fillna(set_a["ra"]),
        dec=ids.map(at["dec"]).astype(float).fillna(set_a["dec"]),
    )


def _at_mean_positions(objects: pd.DataFrame, histories: list[pd.DataFrame]) -> pd.DataFrame:
    """Each object at the mean position of its alerts, where it has any."""
    held = [h for h in histories if not h.empty]
    if not held:
        return objects
    alerts = pd.concat(held, ignore_index=True).dropna(subset=["ra", "dec"])
    alerts = alerts.drop_duplicates(["diaObjectId", "diaSourceId"])
    means = alerts.groupby(alerts["diaObjectId"].astype("int64")).agg(
        ra=("ra", _mean_ra), dec=("dec", "mean")
    )
    return at_positions_of(objects, means.rename_axis("diaObjectId").reset_index())


def search_around_candidates(
    candidates: pd.DataFrame,
    pool_source: Any,
    *,
    config: PipelineConfig,
    progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict[str, Any]]:
    """Retrieve companions around each Set A object and link them spatially.

    One cone search per Set A object. Only alerts observed up to T2, the end
    of Set A's window, are used, for Set A and companions alike, and every
    observing span is computed from them.

    ``object`` (Method 1)
        Cone of exactly ``radius_arcsec``; the separation returned by the
        broker is used as it is. For a provider with ``mean_positions`` the
        cone is widened by ``alert_buffer_arcsec`` and the test is made on the
        mean positions of the objects' alerts up to T2, so that the pairs do
        not depend on where Set A's positions came from.

    ``alert`` (Method 2)
        Cone of ``radius_arcsec + alert_buffer_arcsec``, then the radius test
        on the individual alert positions. The buffer allows for the scatter
        of alert positions about the indexed position at both ends of a pair.

    Returns ``(objects, links, photometry_or_None, stats)``.
    """
    method = config.associate.spatial_method
    pair = config.pair_search
    stats: dict[str, Any] = {"method": method, "candidates": len(candidates)}

    # 1. Set A's own alerts up to T2: they set Set A's spans.
    candidate_ids = [int(i) for i in candidates["diaObjectId"]]
    _, t2 = set_a_window(candidates)
    stats.update(window_stats(candidates))
    history_a = alerts_up_to(_fetch_histories(pool_source, candidate_ids, config=config), t2)
    candidates = spans_from_alerts(candidates, history_a)
    stats["candidate_detections"] = len(history_a)
    stats["set_a_without_alerts"] = int(candidates["firstDiaSourceMjdTai"].isna().sum())

    # 2. One cone per candidate.
    can = getattr(pool_source, "capabilities", None)
    from_means = method == "object" and bool(getattr(can, "mean_positions", False))
    radius = pair.radius_arcsec
    if method == "alert" or from_means:
        radius += config.associate.alert_buffer_arcsec
    stats["cone_radius_arcsec"] = radius

    frames, cone_stats = pool_source.fetch_cones(
        _cone_centres(candidates),
        radius,
        with_separation=(method == "object" and not from_means),
        stop_mjds=_stop_mjds(candidates, t2=t2),
        max_workers=config.associate.max_workers,
        progress=progress,
    )
    stats.update(cone_stats)
    # Each search is centred on a Set A object, which it should return itself.
    # Far fewer than that: the broker does not hold this field or night.
    stats["set_a_found_by_search"] = sum(
        1 for anchor, f in frames.items() if len(f) and int(anchor) in set(f["diaObjectId"])
    )

    # 3. The object table: Set A plus everything the cones returned.
    anchor_ids = set(candidate_ids)
    retrieved = [f.drop(columns=["separation_arcsec"], errors="ignore") for f in frames.values()]
    objects = (
        pd.concat([candidates, *retrieved], ignore_index=True).drop_duplicates(subset="diaObjectId")
        if retrieved
        else candidates.copy()
    )
    companion_ids = [int(i) for i in objects["diaObjectId"] if int(i) not in anchor_ids]
    stats["objects_retrieved"] = len(objects)
    stats["companions_beyond_set_a"] = len(companion_ids)

    # 4. Detections of the companions up to T2: their observing spans and, for
    #    Method 2, the alert positions. An object with no alert up to T2 is
    #    not a companion.
    history_b = alerts_up_to(_fetch_histories(pool_source, companion_ids, config=config), t2)
    in_window = set(anchor_ids)
    if not history_b.empty:
        in_window |= {int(i) for i in history_b["diaObjectId"]}
    stats["companions_after_t2_only"] = sum(1 for i in companion_ids if i not in in_window)
    objects = objects[objects["diaObjectId"].astype("int64").isin(in_window)]
    objects = spans_from_alerts(
        objects,
        pd.concat([h for h in (history_a, history_b) if not h.empty], ignore_index=True)
        if not (history_a.empty and history_b.empty)
        else history_a,
    )
    stats["companion_detections"] = len(history_b)
    if from_means:
        objects = _at_mean_positions(objects, [history_a, history_b])

    photometry: pd.DataFrame | None = None
    if method == "alert":
        photometry = pd.concat([history_a, history_b], ignore_index=True)
        # Deduplicate on whichever identifying columns the provider returns.
        key = [
            c for c in ("diaObjectId", "diaSourceId", "midpointMjdTai") if c in photometry.columns
        ]
        photometry = photometry.drop_duplicates(subset=key or None)
        stats["alerts"] = len(photometry)

    # 5. Spatial links, each touching a Set A object.
    if from_means:
        links = spatial_links(
            objects,
            method="object",
            radius_arcsec=pair.radius_arcsec,
            radius_arcsec_min=pair.radius_arcsec_min,
            anchors=anchor_ids,
        )
    elif method == "object":
        # Each cone's rows are that candidate's companions, with the
        # separation the broker computed.
        rows = []
        for anchor, frame in frames.items():
            if frame.empty or "separation_arcsec" not in frame.columns:
                continue
            for object_id, separation in zip(
                frame["diaObjectId"], frame["separation_arcsec"], strict=False
            ):
                if int(object_id) == int(anchor) or pd.isna(separation):
                    continue
                if int(object_id) not in in_window:
                    continue
                if not (pair.radius_arcsec_min <= float(separation) <= pair.radius_arcsec):
                    continue
                a, b = sorted((int(anchor), int(object_id)))
                rows.append((a, b, float(separation)))
        links = (
            pd.DataFrame(rows, columns=["object_id_1", "object_id_2", "separation_arcsec"])
            .groupby(["object_id_1", "object_id_2"], as_index=False)
            .agg(separation_arcsec=("separation_arcsec", "min"))
            if rows
            else _empty_links()
        )
    else:
        links = spatial_links(
            objects,
            photometry,
            method="alert",
            radius_arcsec=pair.radius_arcsec,
            radius_arcsec_min=pair.radius_arcsec_min,
            anchors=anchor_ids,
        )
    stats["spatial_links"] = len(links)
    return objects, links, photometry, stats


def associate_via_pool_full(
    candidates: pd.DataFrame,
    pool_source: Any,
    *,
    config: PipelineConfig,
    progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Part B over a cone broker: ``(objects, links, groups, stats)``.

    ``links`` are the pairs that pass both tests, ``groups`` the group view.
    The per-object Set B is built from these by :func:`assemble_setb`.
    """
    objects, links, _, stats = search_around_candidates(
        candidates, pool_source, config=config, progress=progress
    )

    links = apply_temporal(
        links,
        objects,
        time_window_days=config.pair_search.time_gap_days_max,
        anchors={int(i) for i in candidates["diaObjectId"]},
    )
    stats["temporal_links"] = len(links)
    logger.info(
        "method=%s: %d spatial links -> %d also within %.0f d",
        config.associate.spatial_method,
        stats["spatial_links"],
        len(links),
        config.pair_search.time_gap_days_max,
    )

    groups = _build_groups(
        objects,
        links,
        method=config.associate.spatial_method,
        anchors={int(i) for i in candidates["diaObjectId"]},
    )
    stats["associations"] = len(groups)
    stats["matched"] = int(groups["is_matched"].sum()) if not groups.empty else 0
    return objects, links, groups, stats


def associate_via_pool(
    candidates: pd.DataFrame,
    pool_source: Any,
    *,
    config: PipelineConfig,
    progress: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Part B over a cone broker, returning only the group view and the stats."""
    _, _, groups, stats = associate_via_pool_full(
        candidates, pool_source, config=config, progress=progress
    )
    return groups, stats


# Views and summaries


def member_objects(setb: pd.DataFrame) -> pd.DataFrame:
    """One row per ``diaObjectId`` with its ``assoc_id``, from either view of Set B."""
    if "set_tag" in setb.columns:
        out = setb[["diaObjectId", "assoc_id", "n_in_group"]].copy()
        out = out.rename(columns={"n_in_group": "n_objects"})
        out["is_matched"] = (setb["set_tag"] == "X").to_numpy()
        return out.reset_index(drop=True)
    if setb.empty:
        return pd.DataFrame(
            {"diaObjectId": pd.Series(dtype="int64"), "assoc_id": pd.Series(dtype="int64")}
        )
    rows = [
        {
            "diaObjectId": int(object_id),
            "assoc_id": int(row.assoc_id),
            "n_objects": int(row.n_objects),
            "is_matched": bool(row.is_matched),
        }
        for row in setb.itertuples(index=False)
        for object_id in str(row.dia_object_ids).split(",")
        if object_id
    ]
    return pd.DataFrame(rows)


def summary(setb: pd.DataFrame) -> dict[str, object]:
    """Summary counts of the group view."""
    if setb.empty:
        return {"n_associations": 0, "n_matched": 0, "n_singletons": 0, "n_objects": 0}
    matched = setb["is_matched"].astype(bool)
    return {
        "n_associations": len(setb),
        "n_matched": int(matched.sum()),
        "n_singletons": int((~matched).sum()),
        "n_objects": int(setb["n_objects"].sum()),
        "largest_group": int(setb["n_objects"].max()),
        "groups_with_3plus": int((setb["n_objects"] >= 3).sum()),
        "median_separation_arcsec": float(setb.loc[matched, "min_separation_arcsec"].median())
        if matched.any()
        else None,
        "median_time_gap_days": float(setb.loc[matched, "max_time_gap_days"].median())
        if matched.any()
        else None,
        "spatial_method": str(setb["spatial_method"].iloc[0]) if len(setb) else None,
    }


# Set B = X union Y, one row per object; used by every route


def empty_setb() -> pd.DataFrame:
    frame = pd.DataFrame({name: pd.Series(dtype="object") for name in SETB_COLUMNS})
    return frame.astype(
        {
            "diaObjectId": "int64",
            "in_set_a": "bool",
            "nDiaSources": "int64",
            "n_companions": "int64",
            "assoc_id": "int64",
            "n_in_group": "int64",
        }
    )


def assemble_setb(
    set_a: pd.DataFrame,
    objects: pd.DataFrame,
    links: pd.DataFrame,
    *,
    method: str,
) -> pd.DataFrame:
    """Build the per-object Set B from Set A, the object table and the linked pairs.

    Every Set A object appears exactly once (X if it has a tie, Y if not);
    every companion appears exactly once, with its ties in ``companion_ids``;
    a pool object that matched nothing is absent. Positions of Set A rows come
    from ``set_a``; every observing span and detection count, Set A included,
    comes from ``objects``, i.e. from the alerts the route used.
    """
    from lenssn import setb as setb_module

    if set_a.empty:
        return empty_setb()

    keep = ["diaObjectId", "ra", "dec", "firstDiaSourceMjdTai", "lastDiaSourceMjdTai"]
    a_rows = set_a.drop_duplicates(subset="diaObjectId").copy()
    pool = objects.drop_duplicates(subset="diaObjectId") if not objects.empty else objects
    spans = (
        pool.assign(diaObjectId=pool["diaObjectId"].astype("int64")).set_index("diaObjectId")
        if not pool.empty
        else None
    )
    a_ids = a_rows["diaObjectId"].astype("int64")
    for column in ("firstDiaSourceMjdTai", "lastDiaSourceMjdTai"):
        a_rows[column] = (
            a_ids.map(spans[column]).astype(float).to_numpy() if spans is not None else np.nan
        )
    a_rows["nDiaSources"] = (
        a_ids.map(spans["nDiaSources"]).fillna(0).astype("int64").to_numpy()
        if spans is not None and "nDiaSources" in spans.columns
        else 0
    )
    if not pool.empty:
        pool = pool[~pool["diaObjectId"].isin(a_rows["diaObjectId"])]
        if "nDiaSources" not in pool.columns:
            pool = pool.assign(nDiaSources=0)
        pool = pd.concat([a_rows[[*keep, "nDiaSources"]], pool[[*keep, "nDiaSources"]]])
    else:
        pool = a_rows[[*keep, "nDiaSources"]]

    per_object = setb_module.assemble(a_rows, links, pool)
    if per_object.empty:
        return empty_setb()

    assoc = group_objects([int(i) for i in per_object["diaObjectId"]], links)
    per_object["assoc_id"] = per_object["diaObjectId"].map(assoc).astype("int64")
    per_object["n_in_group"] = (
        per_object.groupby("assoc_id")["diaObjectId"].transform("size").astype("int64")
    )
    per_object["spatial_method"] = method
    out = per_object[SETB_COLUMNS].reset_index(drop=True)

    # Check the guarantees stated in the docstring.
    if out["diaObjectId"].duplicated().any():
        raise RuntimeError("Set B contains a duplicated object")
    missing = set(a_rows["diaObjectId"].astype("int64")) - set(out["diaObjectId"].astype("int64"))
    if missing:
        raise RuntimeError(f"{len(missing)} Set A object(s) missing from Set B")
    return out


def setb_summary(setb: pd.DataFrame) -> dict[str, object]:
    """Summary counts of the per-object Set B."""
    if setb.empty:
        return {"n_set_b": 0, "n_X": 0, "n_Y": 0}
    x = setb["set_tag"] == "X"
    in_a = setb["in_set_a"].astype(bool)
    return {
        "n_set_b": len(setb),
        "n_X": int(x.sum()),
        "n_X_from_set_a": int((x & in_a).sum()),
        "n_X_companions": int((x & ~in_a).sum()),
        "n_Y": int((~x).sum()),
        "n_set_a": int(in_a.sum()),
        "n_ties": int(setb["n_companions"].sum() // 2),
        "n_groups_matched": int(setb.loc[x, "assoc_id"].nunique()),
        "largest_group": int(setb["n_in_group"].max()),
        "median_separation_arcsec": float(setb.loc[x, "min_separation_arcsec"].median())
        if x.any()
        else None,
        "median_time_gap_days": float(setb.loc[x, "min_time_gap_days"].median())
        if x.any()
        else None,
        "spatial_method": str(setb["spatial_method"].iloc[0]),
    }
