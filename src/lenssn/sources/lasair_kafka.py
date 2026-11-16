"""Candidates (Set A) from a Lasair Kafka stream.

Lasair publishes one topic per saved filter, named
``lasair_<userid><filtername>``; the filter is created on the Lasair web site.
The stream retains about 7 days, so older windows are refused. Offsets are
committed by the caller, after its output is safely written
(:meth:`LasairKafkaSource.commit_offsets`).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pandas as pd

from lenssn.logging_utils import get_logger
from lenssn.sources.base import (
    SourceCapabilities,
    SourceStatus,
    SourceUnavailableError,
    SourceUnsupportedError,
    empty_candidates,
    normalise,
)

if TYPE_CHECKING:  # pragma: no cover
    from lenssn.config import PipelineConfig

logger = get_logger("sources.lasair_kafka")

COLUMN_MAP = {
    "diaObjectId": "diaObjectId",
    "objectId": "diaObjectId",
    "ra": "ra",
    "decl": "dec",
    "dec": "dec",
    "firstDiaSourceMjdTai": "firstDiaSourceMjdTai",
    "lastDiaSourceMjdTai": "lastDiaSourceMjdTai",
    "nDiaSources": "nDiaSources",
    "classification": "sherlock_classification",
    "separationArcsec": "host_sep_arcsec",
    "tns_name": "tns_name",
    "glat": "glat",
}


class LasairKafkaSource:
    """Candidates consumed from a Lasair saved-filter topic."""

    name = "lasair_kafka"

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        kafka = config.lasair.kafka
        self.capabilities = SourceCapabilities(
            historical_window=False,
            live_stream=True,
            max_rows_per_query=None,
            max_calls_per_hour=None,
            retention_days=kafka.retention_days,
            needs_consumer_process=True,
        )
        self._consumer: Any = None

    def status(self) -> SourceStatus:
        from lenssn.config import get_secrets

        secrets = get_secrets()
        if not secrets.has_lasair_token:
            return SourceStatus(self.name, False, "LASAIR_TOKEN is not set")
        if not self.config.lasair.kafka.topic:
            return SourceStatus(
                self.name,
                False,
                "lasair.kafka.topic is not set. Topics are lasair_<userid><filtername>, "
                "one per SAVED FILTER -- create it in the Lasair-LSST web UI. It "
                "cannot be auto-detected.",
            )
        try:
            from lenssn import discovery

            topics, advertised = discovery.broker_metadata(self.config)
            survey = discovery.identify_broker_survey(advertised)
        except Exception as exc:
            return SourceStatus(self.name, False, f"{type(exc).__name__}: {str(exc)[:120]}")

        if survey == "ztf":
            return SourceStatus(self.name, False, f"broker {advertised} serves ZTF, not LSST")
        topic = self.config.lasair.kafka.topic
        if topic not in topics:
            return SourceStatus(self.name, False, f"topic {topic!r} is not on this broker")
        return SourceStatus(
            self.name,
            True,
            f"{survey.upper()} broker reachable, topic present, "
            f"~{self.capabilities.retention_days} d retention",
            window_hint=f"last {self.capabilities.retention_days} days only",
        )

    def fetch_candidates(
        self,
        *,
        start_mjd: float | None = None,
        end_mjd: float | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Read the pending messages of the topic into a candidate table.

        Raises :class:`SourceUnsupportedError` if ``start_mjd`` is older than
        the stream's retention. Offsets are not committed here.
        """
        kafka = self.config.lasair.kafka

        # Retention is checked before the topic is required: for a window out
        # of reach, the retention error is the relevant one.
        if start_mjd is not None:
            from astropy.time import Time

            days_ago = float(Time.now().mjd - start_mjd)
            if not self.capabilities.can_reach(days_ago):
                raise SourceUnsupportedError(
                    f"requested data from {days_ago:.1f} days ago, but the Kafka "
                    f"topic retains only ~{kafka.retention_days} days. Those alerts "
                    f"are gone from the stream. Use alerts.source: lasair_rest, "
                    f"which queries the database and can reach historical nights."
                )

        topic = kafka.require_topic()

        from lenssn.config import get_secrets

        token = get_secrets().require_lasair_token()
        try:
            from confluent_kafka import Consumer
        except Exception as exc:  # pragma: no cover
            raise SourceUnavailableError(f"confluent_kafka unavailable: {exc}") from exc

        consumer = Consumer(
            {
                "bootstrap.servers": kafka.broker,
                # The group id is the Lasair token. Keeping it fixed makes a
                # reconnect resume; a new id re-reads the whole retention.
                "group.id": token,
                "auto.offset.reset": "earliest",
                # Offsets advance only through commit_offsets.
                "enable.auto.commit": False,
            }
        )
        collected: list[dict[str, Any]] = []
        try:
            consumer.subscribe([topic])
            budget = limit or kafka.batch_size
            while len(collected) < budget:
                message = consumer.poll(timeout=kafka.poll_timeout_s)
                if message is None:
                    break  # no more messages
                if message.error():
                    logger.warning("kafka error: %s", message.error())
                    continue
                payload = message.value()
                if payload is None:
                    continue
                try:
                    collected.append(json.loads(payload.decode("utf-8")))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    logger.warning("undecodable message on %s; skipped", topic)
        finally:
            # The consumer is kept open so the caller can commit later.
            self._consumer = consumer

        if not collected:
            logger.error(
                "no messages on %s. If the consumer has been down longer than "
                "%d days, those alerts are GONE -- this is data loss, not a quiet night.",
                topic,
                kafka.retention_days,
            )
            return empty_candidates()

        frame = pd.DataFrame(collected).rename(columns=COLUMN_MAP)
        return normalise(frame, source=self.name)

    def commit_offsets(self) -> None:
        """Commit the offsets of the messages read.

        Call it after the output is written: the topic does not replay
        committed messages.
        """
        if self._consumer is None:
            return
        self._consumer.commit(asynchronous=False)
        logger.info("kafka offsets committed")

    def close(self) -> None:
        if self._consumer is not None:
            self._consumer.close()
            self._consumer = None


def build(config: PipelineConfig, **_: Any) -> LasairKafkaSource:
    return LasairKafkaSource(config)
