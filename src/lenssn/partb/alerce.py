"""Part B via ALeRCE: the Set A positions sent as uploaded tables.

ALeRCE indexes the mean position of an object's detections, up to about
1 arcsec from Rubin's object position. The search is therefore widened by
``pool.alerce.position_buffer_arcsec``; Method 1 then compares the mean positions
of the objects' alerts up to T2, Method 2 the positions of the alerts. First and
last detection, and the detection count, are computed from the alerts. ALeRCE
limits requests per network address and closes for about five minutes when the
limit is passed; the pace is set in ``pool.alerce``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from lenssn import associate
from lenssn.logging_utils import get_logger
from lenssn.partb.base import PartBError, PartBResult, PartBUnavailableError, check_set_a

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("partb.alerce")


class AlercePartB:
    """Part B over ALeRCE's query service; no account needed."""

    name = "alerce"

    def describe(self, config: PipelineConfig) -> dict[str, Any]:
        settings = config.pool.alerce
        return {
            "backend": self.name,
            "broker": "ALeRCE query service (TAP)",
            "access": (
                f"{settings.positions_per_upload} positions per uploaded table, one query at a time"
            ),
            "requests_per_run": (
                f"Set A / {settings.positions_per_upload} searches + a few for the positions "
                "and the alerts"
            ),
            "manual_steps": "none",
            "coverage": "2025-10-23 onward",
            "intervals": "complete: first and last detection are computed from the alerts",
            "metered": False,
            "limit": "requests per network address; HTTP 429, then closed ~5 min",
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
        """Build Set B from Set A with position searches on uploaded tables."""
        if unsupported:
            raise PartBError(f"the ALeRCE route takes no {sorted(unsupported)} option")
        check_set_a(set_a)
        if broker is None:
            from lenssn import pools

            broker = pools.get_pool(config, "alerce")

        try:
            objects, links, groups, stats = associate.associate_via_pool_full(
                set_a, broker, config=config, progress=progress
            )
        except Exception as exc:
            if isinstance(exc, PartBError):
                raise
            raise PartBUnavailableError(f"ALeRCE search failed: {exc}") from exc
        if stats.get("failed"):
            # A failed search leaves up to positions_per_upload Set A
            # objects without their companions.
            raise PartBUnavailableError(
                f"{stats['failed']} of {len(set_a)} ALeRCE position searches failed; "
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
        stats["requests_sent"] = getattr(broker, "requests_sent", None)
        stats.update(associate.setb_summary(set_b))
        return PartBResult(setb=set_b, pairs=links, groups=groups, stats=stats)


def build(**_: Any) -> AlercePartB:
    return AlercePartB()
