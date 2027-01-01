"""Part B via Babamul: up to 1,000 position searches per request.

Needs a personal token (``BABAMUL_API_TOKEN`` in ``.env``).

Babamul's object position is that of its first alert, up to about 3 arcsec
from Rubin's object position. Method 1 therefore compares the mean positions of
the objects' alerts up to T2, and can still differ from other routes at the edge
of the radius. Alerts are found by position: a small circle round each object,
keeping the alerts that carry its id.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from lenssn import associate
from lenssn.logging_utils import get_logger
from lenssn.partb.base import PartBError, PartBResult, PartBUnavailableError, check_set_a

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("partb.babamul")


class BabamulPartB:
    """Part B over Babamul's position searches; needs a token."""

    name = "babamul"

    def describe(self, config: PipelineConfig) -> dict[str, Any]:
        settings = config.pool.babamul
        return {
            "backend": self.name,
            "broker": "Babamul web service",
            "access": f"{settings.positions_per_request} positions per request",
            "requests_per_run": (
                f"about 2 x (objects / {settings.positions_per_request}), "
                f"for the neighbours and for their alerts"
            ),
            "manual_steps": "a personal token, BABAMUL_API_TOKEN in .env (free account)",
            "coverage": "not established",
            "intervals": "rebuilt from the alerts -- the object search returns no dates",
            "metered": False,
            "caveat": "an object's position is the mean of its alerts, not Rubin's own",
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
        """Build Set B from Set A with bundled position searches."""
        if unsupported:
            raise PartBError(f"the Babamul route takes no {sorted(unsupported)} option")
        check_set_a(set_a)
        if broker is None:
            from lenssn.pools.babamul import BabamulPool

            broker = BabamulPool(config)
        # Alerts are looked up by position, so the pool needs Set A's positions.
        broker.remember_positions(set_a)

        try:
            objects, links, groups, stats = associate.associate_via_pool_full(
                set_a, broker, config=config, progress=progress
            )
        except Exception as exc:
            if isinstance(exc, PartBError):
                raise
            raise PartBUnavailableError(f"Babamul search failed: {exc}") from exc
        if stats.get("failed"):
            raise PartBUnavailableError(
                f"{stats['failed']} of {len(set_a)} Babamul position searches failed; "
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


def build(**_: Any) -> BabamulPartB:
    return BabamulPartB()
