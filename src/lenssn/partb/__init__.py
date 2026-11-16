"""Part B: registry of interchangeable backends, one per broker.

Backends do not import each other. They share the association criteria in
:mod:`lenssn.associate` and differ only in how the neighbourhood is retrieved.
All return the same columns (:data:`lenssn.associate.SETB_COLUMNS`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lenssn.partb.base import (
    SETA_COLUMNS,
    PartBBackend,
    PartBError,
    PartBResult,
    PartBUnavailableError,
    check_set_a,
)

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

#: Backend name -> "module:factory". Imported lazily, so a backend with a missing
#: optional dependency does not break the others.
REGISTRY: dict[str, str] = {
    "fink": "lenssn.partb.fink:build",
    "fink_xmatch": "lenssn.partb.fink_xmatch:build",
    "pittgoogle": "lenssn.partb.pittgoogle:build",
    "alerce": "lenssn.partb.alerce:build",
    "babamul": "lenssn.partb.babamul:build",
}

__all__ = [
    "REGISTRY",
    "SETA_COLUMNS",
    "PartBBackend",
    "PartBError",
    "PartBResult",
    "PartBUnavailableError",
    "check_set_a",
    "describe_all",
    "get_backend",
]


def get_backend(
    name: str | None = None,
    *,
    config: PipelineConfig | None = None,
    **kwargs: Any,
) -> PartBBackend:
    """Build a Part B backend by name, or from ``partb.backend`` in the config.

    Raises:
        PartBError: no name given, or an unknown name (there is no fallback).
    """
    import importlib

    chosen = name or (config.partb.backend if config is not None else None)
    if chosen is None:
        raise PartBError("no Part B backend given; pass a name or a config")
    if chosen not in REGISTRY:
        raise PartBError(
            f"unknown Part B backend {chosen!r}; known: {sorted(REGISTRY)}. "
            f"Set partb.backend in config/pipeline.yaml."
        )
    module_path, factory = REGISTRY[chosen].split(":")
    built: PartBBackend = getattr(importlib.import_module(module_path), factory)(**kwargs)
    return built


def describe_all(config: PipelineConfig) -> list[dict[str, Any]]:
    """Describe every registered backend without running anything."""
    out: list[dict[str, Any]] = []
    for name in sorted(REGISTRY):
        try:
            out.append(get_backend(name).describe(config))
        except Exception as exc:  # a broken backend is reported as a row
            out.append({"backend": name, "error": f"{type(exc).__name__}: {exc}"})
    return out
