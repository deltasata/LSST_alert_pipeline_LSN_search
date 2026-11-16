"""Part B: the interface every backend implements.

A backend retrieves the neighbourhood of Set A from one broker. The criteria
(Method 1, Method 2, the time-gap test, transitive grouping) live in
:mod:`lenssn.associate` and are used unchanged by every backend.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

#: Columns a Set A table must carry.
SETA_COLUMNS = ["diaObjectId", "ra", "dec"]


class PartBError(RuntimeError):
    """A backend could not produce Set B."""


class PartBUnavailableError(PartBError):
    """The backend's broker is unreachable, unconfigured, or has no data here."""


@dataclass
class PartBResult:
    """Output of a Part B run.

    ``setb``   one row per object (:data:`associate.SETB_COLUMNS`)
    ``pairs``  one row per association that passed both tests
    ``groups`` one row per transitive group (:data:`associate.GROUP_COLUMNS`)
    ``stats``  run summary: what was fetched, how long it took, how much was read

    Iterating yields ``(setb, stats)``.
    """

    setb: pd.DataFrame
    pairs: pd.DataFrame
    groups: pd.DataFrame
    stats: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Any]:
        yield self.setb
        yield self.stats


@runtime_checkable
class PartBBackend(Protocol):
    """One way of building Set B; implemented once per broker."""

    #: Backend name, matching its key in the registry.
    name: str

    def describe(self, config: PipelineConfig) -> dict[str, Any]:
        """Describe the broker, access pattern, cost and limits, without running."""
        ...

    def run(
        self,
        set_a: pd.DataFrame,
        *,
        config: PipelineConfig,
        progress: bool = False,
        **kwargs: Any,
    ) -> PartBResult:
        """Build Set B from Set A.

        ``**kwargs`` carries backend-specific options (an injected broker, an
        explicit MJD window, a retrieval strategy); they are not portable.
        """
        ...


def check_set_a(set_a: pd.DataFrame) -> None:
    """Raise :class:`PartBError` if Set A is empty or lacks a required column."""
    missing = [c for c in SETA_COLUMNS if c not in set_a.columns]
    if missing:
        raise PartBError(
            f"Set A is missing {missing}; Part B needs {SETA_COLUMNS}. Got: {sorted(set_a.columns)}"
        )
    if set_a.empty:
        raise PartBError("Set A is empty; there is nothing to search around.")
