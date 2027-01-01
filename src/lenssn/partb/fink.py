"""Part B via Fink: one cone search per Set A object, issued concurrently.

Fink asks for at most ~10,000 requests per run, so the route refuses a Set A
larger than ``pool.fink.max_requests_per_run``.

A cone returns one row per object with a single epoch, so each object's first
and last detection are rebuilt from ``/api/v1/sources``; the same response
supplies the detection positions for Method 2 and their means for Method 1 (the
position of a cone's row is that of the object's latest alert).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from lenssn import associate
from lenssn.logging_utils import get_logger
from lenssn.partb.base import PartBError, PartBResult, PartBUnavailableError, check_set_a

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("partb.fink")


def _fetch_histories(broker: Any, ids: list[int], *, config: PipelineConfig) -> pd.DataFrame:
    fetch = getattr(broker, "fetch_source_histories", None)
    if fetch is None:
        raise PartBError(
            f"broker {getattr(broker, 'name', '?')!r} has no fetch_source_histories; "
            f"the activity interval cannot be rebuilt, so the temporal criterion "
            f"would compare two points instead of two ranges"
        )
    if not ids:
        return pd.DataFrame(columns=["diaObjectId", "diaSourceId", "midpointMjdTai", "ra", "dec"])
    return fetch(ids, chunk_size=config.associate.history_chunk_size)


class FinkPartB:
    """Part B over Fink cone searches; one request per Set A object."""

    name = "fink"

    def describe(self, config: PipelineConfig) -> dict[str, Any]:
        return {
            "backend": self.name,
            "broker": "Fink LSST REST",
            "access": "one cone search per Set A object, issued concurrently",
            "requests_per_run": "1 cone per Set A object + 1 history call per ~1000 objects",
            "manual_steps": "none",
            "coverage": "2025-10-25 onward",
            "intervals": "rebuilt from /api/v1/sources -- cones return them collapsed",
            "metered": False,
            "workers": config.associate.max_workers,
        }

    def run(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        progress: bool = False,
        broker: Any | None = None,
        **unsupported: Any,
    ) -> PartBResult:
        """Build Set B from Set A with concurrent cone searches."""
        if unsupported:
            raise PartBError(
                f"the Fink route takes no {sorted(unsupported)} option -- retrieval "
                f"strategies exist only on the Pitt-Google route"
            )
        check_set_a(set_a)
        # One request per Set A object; Fink asks for at most ~10,000 per run,
        # so a larger run is refused.
        budget = config.pool.fink.max_requests_per_run
        if budget and len(set_a) > budget:
            raise PartBError(
                f"this route would send {len(set_a):,} requests to Fink, over the "
                f"{budget:,} it is configured to allow. Fink asks that runs of "
                f"~10,000 requests stay rare.\n"
                f"Use --backend pittgoogle (one query), or --backend fink_xmatch "
                f"(one uploaded catalogue), or raise pool.fink.max_requests_per_run "
                f"deliberately after checking with Fink."
            )
        if broker is None:
            from lenssn import pools

            broker = pools.get_pool(config, "fink")

        try:
            objects, links, groups, stats = associate.associate_via_pool_full(
                set_a, broker, config=config, progress=progress
            )
        except Exception as exc:
            if isinstance(exc, PartBError):
                raise
            raise PartBUnavailableError(f"Fink search failed: {exc}") from exc
        if stats.get("failed"):
            raise PartBUnavailableError(
                f"{stats['failed']} of {len(set_a)} Fink position searches failed; "
                f"Set B would be incomplete. Re-run."
            )

        set_b = associate.assemble_setb(
            associate.at_positions_of(set_a, objects),
            objects,
            links,
            method=config.associate.spatial_method,
        )
        stats["backend"] = self.name
        stats["candidates"] = len(set_a)
        stats.update(associate.setb_summary(set_b))
        return PartBResult(setb=set_b, pairs=links, groups=groups, stats=stats)


def build(**_: Any) -> FinkPartB:
    return FinkPartB()
