"""Companion-pool providers, one module per broker.

Select with ``pool.provider`` in ``config/pipeline.yaml``; ``lenssn pool-check``
reports which providers are usable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lenssn.pools.base import (
    POOL_COLUMNS,
    CutoutSet,
    PoolCapabilities,
    PoolError,
    PoolSource,
    PoolStatus,
    PoolUnavailableError,
    PoolUnsupportedError,
    empty_pool,
    normalise,
)

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

#: Provider name -> "module:factory". Imported lazily, so a provider whose
#: optional dependency is missing does not break the others.
REGISTRY: dict[str, str] = {
    "fink": "lenssn.pools.fink:build",
    "pittgoogle": "lenssn.pools.pittgoogle:build",
    "alerce": "lenssn.pools.alerce:build",
    "babamul": "lenssn.pools.babamul:build",
}

__all__ = [
    "POOL_COLUMNS",
    "REGISTRY",
    "CutoutSet",
    "PoolCapabilities",
    "PoolError",
    "PoolSource",
    "PoolStatus",
    "PoolUnavailableError",
    "PoolUnsupportedError",
    "empty_pool",
    "get_pool",
    "normalise",
    "resolve",
    "survey",
]


def get_pool(config: PipelineConfig, name: str | None = None, **kwargs: Any) -> PoolSource:
    """Build the configured provider (or ``name``, to override)."""
    import importlib

    provider = name or config.pool.provider
    if provider not in REGISTRY:
        raise PoolError(
            f"unknown pool provider {provider!r}; known: {sorted(REGISTRY)}. "
            f"Set pool.provider in config/pipeline.yaml."
        )
    module_path, factory_name = REGISTRY[provider].split(":")
    factory = getattr(importlib.import_module(module_path), factory_name)
    built: PoolSource = factory(config, **kwargs)
    return built


def resolve(
    config: PipelineConfig,
    *,
    prefer: str | None = None,
    require_real_data: bool | None = None,
    probe: bool = True,
) -> tuple[PoolSource, list[str]]:
    """Pick a working provider: preference first, then the fallback chain.

    Returns ``(provider, notes)``; ``notes`` records each provider tried and
    why it was selected or skipped, since brokers do not return identical data.

    Args:
        prefer: try this provider first, overriding ``pool.provider``.
        require_real_data: skip providers whose ``has_real_data`` is False.
            Defaults to ``pool.require_real_data``.
        probe: call ``status`` on each provider. Set False for offline use.
    """
    want_real = (
        require_real_data if require_real_data is not None else config.pool.require_real_data
    )
    order: list[str] = []
    for candidate in [prefer, config.pool.provider, *config.pool.fallback]:
        if candidate and candidate not in order:
            order.append(candidate)

    notes: list[str] = []
    for name in order:
        try:
            source = get_pool(config, name)
        except Exception as exc:
            notes.append(f"{name}: could not construct ({type(exc).__name__})")
            continue

        if want_real and not source.capabilities.has_real_data:
            notes.append(f"{name}: skipped, carries no real survey data")
            continue
        if not probe:
            notes.append(f"{name}: selected without probing")
            return source, notes

        status = source.status()
        if status.available:
            notes.append(f"{name}: selected ({status.detail})")
            return source, notes
        notes.append(f"{name}: unavailable ({status.detail})")

    raise PoolUnavailableError(
        "no usable companion-pool provider.\n  "
        + "\n  ".join(notes)
        + "\nTried: "
        + ", ".join(order)
    )


def survey(config: PipelineConfig) -> list[PoolStatus]:
    """Status of every registered provider. Never raises."""
    results: list[PoolStatus] = []
    for provider in sorted(REGISTRY):
        try:
            results.append(get_pool(config, provider).status())
        except Exception as exc:  # a broken provider is reported as a row
            results.append(PoolStatus(provider, False, f"{type(exc).__name__}: {str(exc)[:120]}"))
    return results
