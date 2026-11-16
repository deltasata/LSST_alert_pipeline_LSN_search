"""Part A with the detection count taken from ALeRCE where Lasair's is low.

Lasair's ``objects.nDiaSources`` is Rubin's own counter, which misses
detections made in back-to-back visits; ALeRCE counts each object's alerts
itself. Lasair is asked for the Sherlock-filtered objects with any count,
ALeRCE for the count of those below the cut, and an object is kept if either
count reaches ``sherlock_filter.n_dia_sources_min``. For objects kept on
ALeRCE's count, the count and the first and last detection times come from
ALeRCE, and the column ``detection_count_from`` says so.

Off by default; enabled with ``sherlock_filter.detection_count_from: alerce``
or ``lenssn build-seta --count-from alerce``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from lenssn.logging_utils import get_logger
from lenssn.sources.base import SourceUnavailableError

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("sources.recount")


def fetch_candidates_recounted(
    config: PipelineConfig,
    *,
    start_mjd: float | None = None,
    end_mjd: float | None = None,
    source: Any = None,
    alerce: Any = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return Set A with the detection cut applied to either broker's count.

    Returns ``(set_a, stats)``; ``stats`` records how many objects each count
    admitted.
    """
    if source is None:
        from lenssn.sources.lasair_rest import LasairRestSource

        source = LasairRestSource(config)
    if alerce is None:
        from lenssn import pools

        alerce = pools.get_pool(config, "alerce")

    veto = config.sherlock_filter
    n_min = veto.n_dia_sources_min
    wide = source.fetch_candidates(
        start_mjd=start_mjd,
        end_mjd=end_mjd,
        n_dia_sources_min=1,
        call_limit=veto.recount_call_limit,
    )
    if getattr(source, "truncated", False):
        raise SourceUnavailableError(
            f"Lasair's answer was cut off at {veto.recount_call_limit} calls "
            f"({len(wide):,} objects) with more to come; the recounted Set A would be "
            f"incomplete. Shorten the window or raise sherlock_filter.recount_call_limit."
        )
    stats: dict[str, Any] = {
        "lasair_objects_any_count": len(wide),
        "lasair_calls": getattr(source, "calls_used", None),
        "n_dia_sources_min": n_min,
    }
    if wide.empty:
        return wide.assign(detection_count_from=pd.Series(dtype="object")), stats

    enough = wide["nDiaSources"] >= n_min
    low = wide.loc[~enough]
    stats["kept_on_lasair_count"] = int(enough.sum())
    stats["below_cut_at_lasair"] = len(low)

    counted = alerce.fetch_objects([int(i) for i in low["diaObjectId"]])
    stats["of_those_found_at_alerce"] = len(counted)
    counted = counted[counted["nDiaSources"] >= n_min].set_index("diaObjectId")
    stats["kept_on_alerce_count"] = len(counted)

    out = wide.assign(detection_count_from="lasair")
    rescued = out["diaObjectId"].isin(counted.index) & ~enough
    for column in ("nDiaSources", "firstDiaSourceMjdTai", "lastDiaSourceMjdTai"):
        out.loc[rescued, column] = out.loc[rescued, "diaObjectId"].map(counted[column]).to_numpy()
    out.loc[rescued, "detection_count_from"] = "alerce"
    out = out[enough | rescued].reset_index(drop=True)
    out["nDiaSources"] = out["nDiaSources"].astype("int64")
    stats["set_a"] = len(out)
    logger.info("Set A recounted with ALeRCE: %s", stats)
    return out, stats


__all__ = ["fetch_candidates_recounted"]
