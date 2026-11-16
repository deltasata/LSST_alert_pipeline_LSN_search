"""Schema discovery for Pitt-Google's BigQuery tables and Lasair's Kafka broker.

Resolves the current alert table (its name carries the alert schema version),
writes its nested schema, partitioning and clustering columns to ``docs/``,
and lists the Lasair topics, optionally decoding one sample message.
The BigQuery side uses metadata calls only, which scan no bytes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lenssn import yaml_edit
from lenssn.config import PipelineConfig, get_secrets
from lenssn.logging_utils import get_logger

logger = get_logger("discovery")

# Pitt-Google's alert tables carry the alert schema version as a suffix,
# e.g. alerts_v10_0.
_VERSION_RE = re.compile(r"_v(\d+)(?:_(\d+))?$", re.IGNORECASE)


@dataclass
class TableCandidate:
    """One table that might be the alert table, with its parsed version."""

    table_id: str
    full_id: str
    version: tuple[int, int] | None = None
    num_rows: int | None = None

    @property
    def sort_key(self) -> tuple[int, int]:
        return self.version if self.version is not None else (-1, -1)


@dataclass
class SchemaReport:
    """Result of the BigQuery discovery."""

    retrieved_utc: str = ""
    source_project: str = ""
    dataset: str = ""
    resolved_dataset: str | None = None
    survey: list[dict[str, Any]] = field(default_factory=list)
    resolved_table: str | None = None
    location: str | None = None
    num_rows: int | None = None
    num_bytes: int | None = None
    partition_column: str | None = None
    partition_type: str | None = None
    clustering_columns: list[str] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_version(table_id: str) -> tuple[int, int] | None:
    """``alerts_v10_0`` -> ``(10, 0)``; ``alerts_v7`` -> ``(7, 0)``; else None."""
    match = _VERSION_RE.search(table_id)
    if match is None:
        return None
    major = int(match.group(1))
    minor = int(match.group(2)) if match.group(2) is not None else 0
    return (major, minor)


def looks_like_alert_table(table_id: str) -> bool:
    """True if the table name is that of an alert table."""
    lowered = table_id.lower()
    return "alert" in lowered and "schema" not in lowered


# BigQuery


def list_datasets(client: Any, project: str) -> list[str]:
    return sorted(dataset.dataset_id for dataset in client.list_datasets(project=project))


def list_tables(client: Any, project: str, dataset: str) -> list[TableCandidate]:
    candidates: list[TableCandidate] = []
    for table in client.list_tables(f"{project}.{dataset}"):
        candidates.append(
            TableCandidate(
                table_id=table.table_id,
                full_id=f"{project}.{dataset}.{table.table_id}",
                version=parse_version(table.table_id),
            )
        )
    return candidates


def choose_alert_table(candidates: list[TableCandidate]) -> TableCandidate | None:
    """Pick the newest versioned alert table, independent of listing order."""
    alerts = [c for c in candidates if looks_like_alert_table(c.table_id)]
    if not alerts:
        return None
    versioned = [c for c in alerts if c.version is not None]
    pool = versioned or alerts
    return max(pool, key=lambda c: (c.sort_key, c.table_id))


def survey_datasets(
    client: Any,
    project: str,
    *,
    match: str = "lsst",
) -> list[dict[str, Any]]:
    """Every alert table in every dataset whose name contains ``match``.

    A project can hold several such datasets; the row counts returned here
    let the caller choose among them. Sorted by row count, largest first.
    """
    found: list[dict[str, Any]] = []
    for dataset in client.list_datasets(project=project):
        name = dataset.dataset_id
        if match.lower() not in name.lower():
            continue
        for table in client.list_tables(f"{project}.{name}"):
            if not looks_like_alert_table(table.table_id):
                continue
            full = f"{project}.{name}.{table.table_id}"
            try:
                meta = client.get_table(full)
            except Exception:  # an unreadable table is not a candidate
                continue
            partitioning = _partitioning_of(meta)
            found.append(
                {
                    "dataset": name,
                    "table": table.table_id,
                    "full_id": full,
                    "version": parse_version(table.table_id),
                    "num_rows": meta.num_rows,
                    "num_bytes": meta.num_bytes,
                    "location": meta.location,
                    "partition_field": partitioning["field"],
                    "clustering": list(meta.clustering_fields or []),
                }
            )
    return sorted(found, key=lambda row: row["num_rows"] or 0, reverse=True)


def choose_from_survey(survey: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Best usable alert table: partitioned, clustered on healpix9, most rows.

    Queries filter on the partition column and the pair search uses healpix9,
    so a table lacking either is not usable.
    """
    usable = [
        row
        for row in survey
        if row["partition_field"] and "healpix9" in row["clustering"] and (row["num_rows"] or 0) > 0
    ]
    if not usable:
        return None
    return max(usable, key=lambda row: ((row["num_rows"] or 0), row["version"] or (0, 0)))


def flatten_schema(schema: Any, prefix: str = "") -> list[tuple[str, str, str]]:
    """Every path in the nested schema, e.g. ``diaSource.ra``: ``(path, type, mode)``."""
    rows: list[tuple[str, str, str]] = []
    for field_ in schema:
        path = f"{prefix}{field_.name}"
        rows.append((path, field_.field_type, field_.mode or "NULLABLE"))
        if field_.field_type in {"RECORD", "STRUCT"} and field_.fields:
            rows.extend(flatten_schema(field_.fields, prefix=f"{path}."))
    return rows


def dump_schema(table: Any, out_dir: Path) -> tuple[Path, Path]:
    """Write ``bq_schema.json`` (full, nested) and ``bq_schema_paths.txt``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "table": str(table.full_table_id).replace(":", "."),
        "num_rows": table.num_rows,
        "num_bytes": table.num_bytes,
        "partitioning": _partitioning_of(table),
        "clustering_fields": list(table.clustering_fields or []),
        "schema": [f.to_api_repr() for f in table.schema],
    }
    json_path = out_dir / "bq_schema.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    paths = flatten_schema(table.schema)
    width = max((len(p) for p, _, _ in paths), default=0)
    text_path = out_dir / "bq_schema_paths.txt"
    text_path.write_text(
        "\n".join(f"{p:<{width}}  {t:<10} {m}" for p, t, m in paths) + "\n",
        encoding="utf-8",
    )
    return json_path, text_path


def _partitioning_of(table: Any) -> dict[str, Any]:
    partitioning = getattr(table, "time_partitioning", None)
    if partitioning is None:
        return {"kind": "none", "field": None, "type": None}
    return {
        "kind": "time",
        "field": partitioning.field,
        "type": partitioning.type_,
        "require_partition_filter": getattr(table, "require_partition_filter", None),
    }


def discover_bigquery(
    config: PipelineConfig,
    *,
    write_back: bool = True,
    client: Any | None = None,
) -> SchemaReport:
    """Resolve the alert table, dump its schema, report partitioning."""
    from lenssn import bq

    project = config.bigquery.source_project
    dataset = config.bigquery.dataset
    report = SchemaReport(
        retrieved_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        source_project=project,
        dataset=dataset,
    )

    if client is None:
        client = bq.get_client(config)

    datasets = list_datasets(client, project)
    logger.info("datasets in %s: %s", project, ", ".join(datasets) or "(none)")

    # Survey every lsst* dataset; the configured name may not exist.
    survey = survey_datasets(client, project, match="lsst")
    report.survey = survey
    report.candidates = [
        {"table_id": row["table"], "full_id": row["full_id"], "version": row["version"]}
        for row in survey
    ]

    if dataset not in datasets:
        report.warnings.append(
            f"configured dataset {dataset!r} does not exist in {project}; available: {datasets}"
        )

    best = choose_from_survey(survey)
    if best is None:
        report.warnings.append(
            f"no usable alert table in {project}: need a partitioned, "
            f"healpix9-clustered table with rows. Surveyed {len(survey)}."
        )
        return report

    if best["dataset"] != dataset:
        report.warnings.append(
            f"resolved to dataset {best['dataset']!r}, not the configured "
            f"{dataset!r} -- picked on row count and partitioning, not on name"
        )

    table = client.get_table(best["full_id"])
    report.resolved_table = best["full_id"]
    report.resolved_dataset = best["dataset"]
    report.location = table.location
    report.num_rows = table.num_rows
    report.num_bytes = table.num_bytes

    partitioning = _partitioning_of(table)
    report.partition_column = partitioning["field"]
    report.partition_type = partitioning["type"]
    report.clustering_columns = list(table.clustering_fields or [])

    # A mismatch with the configured columns is reported, not fatal.
    if report.partition_column != config.bigquery.partition_column:
        report.warnings.append(
            f"partition column is {report.partition_column!r}, config expects "
            f"{config.bigquery.partition_column!r} -- every query filters on this"
        )
    missing = [c for c in config.bigquery.clustering_columns if c not in report.clustering_columns]
    if missing:
        report.warnings.append(
            f"clustering columns {missing} absent (found {report.clustering_columns}) "
            f"-- the pair search joins on healpix9"
        )

    dump_schema(table, config.paths.docs)

    if write_back:
        updates: dict[str, Any] = {
            "bigquery.dataset": best["dataset"],
            "bigquery.table": best["table"],
            "bigquery.table_fqn": best["full_id"],
        }
        if table.location:
            updates["bigquery.location"] = table.location
        yaml_edit.update_file(config.repo_root / "config" / "pipeline.yaml", updates)
        logger.info("wrote %s back to config/pipeline.yaml", ", ".join(updates))

    return report


# Lasair Kafka


def broker_metadata(
    config: PipelineConfig, *, timeout: float = 25.0
) -> tuple[list[str], list[str]]:
    """``(topics, advertised_broker_hostnames)`` for the configured broker.

    Listing metadata needs no token; consuming does.
    """
    from confluent_kafka.admin import AdminClient

    admin = AdminClient({"bootstrap.servers": config.lasair.kafka.broker})
    metadata = admin.list_topics(timeout=timeout)
    advertised = sorted(f"{b.host}:{b.port}" for b in metadata.brokers.values())
    return sorted(metadata.topics), advertised


def list_kafka_topics(config: PipelineConfig, *, timeout: float = 25.0) -> list[str]:
    """Every topic the Lasair broker advertises."""
    topics, _ = broker_metadata(config, timeout=timeout)
    return topics


def identify_broker_survey(advertised: list[str]) -> str:
    """``"lsst"``, ``"ztf"``, or ``"unknown"`` from the broker's own advertisement.

    A Kafka broker reports the hostnames clients should reconnect on, and
    Lasair's name the survey::

        kafka.lsst.ac.uk:9092              -> lasair-ztf-kafka_pub.lsst.ac.uk:9092
        lasair-lsst-kafka.lsst.ac.uk:9092  -> lasair-lsst-kafka_pub.lsst.ac.uk:9092

    The dialled host name does not identify the survey (``kafka.lsst.ac.uk``
    serves ZTF), and neither do topic names.
    """
    joined = " ".join(advertised).lower()
    has_lsst = "-lsst-" in joined or "lsst-kafka" in joined
    has_ztf = "-ztf-" in joined or "ztf-kafka" in joined
    if has_lsst and not has_ztf:
        return "lsst"
    if has_ztf and not has_lsst:
        return "ztf"
    return "unknown"


def sample_kafka_message(
    config: PipelineConfig,
    topic: str,
    *,
    timeout: float = 30.0,
) -> dict[str, Any] | None:
    """Read and decode one message from ``topic``, without committing offsets."""
    from confluent_kafka import Consumer

    token = get_secrets().require_lasair_token()
    consumer = Consumer(
        {
            "bootstrap.servers": config.lasair.kafka.broker,
            # Lasair authenticates the stream by group id, which is the token.
            "group.id": token,
            "auto.offset.reset": "earliest",
            # Sampling must not move the stored offsets.
            "enable.auto.commit": False,
        }
    )
    try:
        consumer.subscribe([topic])
        message = consumer.poll(timeout=timeout)
        if message is None or message.error():
            return None
        payload = message.value()
        if payload is None:
            return None
        return decode_message(payload)
    finally:
        consumer.close()


def decode_message(payload: bytes) -> dict[str, Any]:
    """Decode a message as JSON (Lasair filter streams) or, failing that, Avro."""
    try:
        decoded: dict[str, Any] = json.loads(payload.decode("utf-8"))
        return decoded
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass

    import io

    import fastavro

    reader = fastavro.reader(io.BytesIO(payload))
    for record in reader:
        return dict(record) if isinstance(record, dict) else {}
    return {}


def sherlock_fields(message: dict[str, Any]) -> list[str]:
    """Paths of the fields in a message that look like Sherlock output."""
    found: list[str] = []

    def walk(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                path = f"{prefix}{key}"
                lowered = key.lower()
                if any(
                    marker in lowered
                    for marker in ("sherlock", "classification", "separation", "tns", "host")
                ):
                    found.append(path)
                walk(value, f"{path}.")
        elif isinstance(node, list) and node:
            walk(node[0], prefix)

    walk(message)
    return sorted(set(found))


def discover_lasair(
    config: PipelineConfig,
    *,
    write_back: bool = True,
    sample: bool = True,
) -> dict[str, Any]:
    """Verify the broker's survey, list topics, optionally decode a sample.

    No topic is chosen automatically: Lasair topics are named
    ``lasair_<userid><filtername>``, one per saved filter, and there is no
    general all-alerts topic.
    """
    report: dict[str, Any] = {
        "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "broker": config.lasair.kafka.broker,
        "advertised_brokers": [],
        "survey": "unknown",
        "n_topics": 0,
        "topics": [],
        "configured_topic": config.lasair.kafka.topic,
        "topic_exists": None,
        "sample_topic": None,
        "sample_fields": [],
        "sherlock_fields": [],
        "warnings": [],
        "errors": [],
    }

    topics, advertised = broker_metadata(config)
    survey = identify_broker_survey(advertised)
    report["topics"] = topics
    report["n_topics"] = len(topics)
    report["advertised_brokers"] = advertised
    report["survey"] = survey

    if survey == "ztf":
        # An error, not a warning: the stream would carry another survey's alerts.
        report["errors"].append(
            f"broker {config.lasair.kafka.broker} advertises itself as {advertised} "
            f"-- this is the ZTF instance. Set lasair.kafka.broker to the LSST "
            f"broker (lasair-lsst-kafka.lsst.ac.uk:9092)."
        )
        logger.error("configured Kafka broker serves ZTF, not LSST: %s", advertised)
        return report
    if survey == "unknown":
        report["warnings"].append(
            f"broker {advertised} does not self-identify as lsst or ztf; "
            f"confirm manually before trusting this stream"
        )

    configured = config.lasair.kafka.topic
    if configured:
        report["topic_exists"] = configured in topics
        if not report["topic_exists"]:
            report["errors"].append(
                f"configured topic {configured!r} is not on this broker. Saved-filter "
                f"topics only exist once the filter is created and has streamed."
            )
            return report
        report["sample_topic"] = configured
    else:
        report["warnings"].append(
            "lasair.kafka.topic is not set, and it cannot be auto-detected: topics are "
            "named lasair_<userid><filtername>, one per saved filter. Create the "
            "Sherlock filter on the Lasair-LSST web UI, then set its topic here."
        )

    if sample and report["sample_topic"]:
        try:
            message = sample_kafka_message(config, report["sample_topic"])
        except RuntimeError as exc:  # no token
            report["warnings"].append(str(exc))
            message = None
        if message is None:
            report["warnings"].append(
                f"no message available on {report['sample_topic']} within the timeout"
            )
        else:
            report["sample_fields"] = sorted(message)
            report["sherlock_fields"] = sherlock_fields(message)
            config.paths.docs.mkdir(parents=True, exist_ok=True)
            (config.paths.docs / "lasair_sample_message.json").write_text(
                json.dumps(message, indent=2, default=str), encoding="utf-8"
            )

    if write_back:
        (config.paths.docs).mkdir(parents=True, exist_ok=True)
        (config.paths.docs / "lasair_broker.json").write_text(
            json.dumps({k: v for k, v in report.items() if k != "topics"}, indent=2),
            encoding="utf-8",
        )

    return report
