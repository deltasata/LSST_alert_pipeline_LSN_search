"""lenssn -- collects LSST DIAObjects relevant to a lensed-supernova search.

Selects objects with Lasair's Sherlock classification, associates them in
space and time with other objects, and retrieves their alert data from
public alert brokers.
"""

from __future__ import annotations

from lenssn.config import (
    MissingDiscoveryError,
    PipelineConfig,
    Secrets,
    get_config,
    get_secrets,
    load_config,
)
from lenssn.logging_utils import configure_logging, get_logger, stage_run

__version__ = "0.1.0"

__all__ = [
    "MissingDiscoveryError",
    "PipelineConfig",
    "Secrets",
    "__version__",
    "configure_logging",
    "get_config",
    "get_logger",
    "get_secrets",
    "load_config",
    "stage_run",
]
