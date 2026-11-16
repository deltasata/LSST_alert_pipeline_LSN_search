"""Candidate (Set A) sources, selected by ``alerts.source`` in the config.

``lasair_rest``    Queries a time window, including past nights. Limited to
                   10,000 rows per call and 100 calls per hour. The default.
``lasair_kafka``   Consumes a saved-filter stream. No row limit, but ~7 days
                   of retention and a long-lived consumer process.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from lenssn.sources.base import (
    CANDIDATE_COLUMNS,
    SHERLOCK_COLUMNS,
    AlertSource,
    SourceCapabilities,
    SourceError,
    SourceStatus,
    SourceUnavailableError,
    SourceUnsupportedError,
    empty_candidates,
    normalise,
)

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

REGISTRY: dict[str, str] = {
    "lasair_rest": "lenssn.sources.lasair_rest:build",
    "lasair_kafka": "lenssn.sources.lasair_kafka:build",
}

__all__ = [
    "CANDIDATE_COLUMNS",
    "REGISTRY",
    "SHERLOCK_COLUMNS",
    "AlertSource",
    "SourceCapabilities",
    "SourceError",
    "SourceStatus",
    "SourceUnavailableError",
    "SourceUnsupportedError",
    "empty_candidates",
    "get_source",
    "normalise",
    "resolve",
    "survey",
]


def get_source(config: PipelineConfig, name: str | None = None, **kwargs: Any) -> AlertSource:
    """Build the configured candidate source, or the one called ``name``."""
    import importlib

    chosen = name or config.alerts.source
    if chosen not in REGISTRY:
        raise SourceError(
            f"unknown alert source {chosen!r}; known: {sorted(REGISTRY)}. "
            f"Set alerts.source in config/pipeline.yaml."
        )
    module_path, factory_name = REGISTRY[chosen].split(":")
    factory = getattr(importlib.import_module(module_path), factory_name)
    built: AlertSource = factory(config, **kwargs)
    return built


def resolve(
    config: PipelineConfig,
    *,
    prefer: str | None = None,
    days_ago: float | None = None,
    probe: bool = True,
) -> tuple[AlertSource, list[str]]:
    """Return the first usable source and notes on each one tried.

    The order is ``prefer``, ``alerts.source``, then ``alerts.fallback``. A
    source is skipped if it cannot reach data ``days_ago`` days old.
    """
    order: list[str] = []
    for candidate in [prefer, config.alerts.source, *config.alerts.fallback]:
        if candidate and candidate not in order:
            order.append(candidate)

    notes: list[str] = []
    for name in order:
        try:
            source = get_source(config, name)
        except Exception as exc:
            notes.append(f"{name}: could not construct ({type(exc).__name__})")
            continue

        if days_ago is not None and not source.capabilities.can_reach(days_ago):
            notes.append(
                f"{name}: skipped, cannot reach data {days_ago:.1f} d old "
                f"(retention {source.capabilities.retention_days} d)"
            )
            continue
        if not probe:
            notes.append(f"{name}: selected without probing")
            return source, notes

        status = source.status()
        if status.available:
            notes.append(f"{name}: selected ({status.detail})")
            return source, notes
        notes.append(f"{name}: unavailable ({status.detail})")

    raise SourceUnavailableError(
        "no usable candidate source.\n  " + "\n  ".join(notes) + "\nTried: " + ", ".join(order)
    )


def survey(config: PipelineConfig) -> list[SourceStatus]:
    """Return the status of every registered source; never raises."""
    results: list[SourceStatus] = []
    for name in sorted(REGISTRY):
        try:
            results.append(get_source(config, name).status())
        except Exception as exc:
            results.append(SourceStatus(name, False, f"{type(exc).__name__}: {str(exc)[:120]}"))
    return results
