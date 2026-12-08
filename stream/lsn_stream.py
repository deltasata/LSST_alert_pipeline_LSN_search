"""The pipeline driven by an alert stream: Parts A, B and C on small batches.

This is the stream pipeline. It imports the filter settings, criteria and broker
routes of the archive pipeline (``src/lenssn``) and changes none of them.
Settings: ``stream/stream.yaml``.

    # replay what arrived in the last 24 hours, as if it were arriving now
    python stream/lsn_stream.py --topic <topic> --replay-hours 24

    # listen from now on (stop with Ctrl-C; a re-start resumes)
    python stream/lsn_stream.py --topic <topic> --follow

For each batch of messages:

  Part A   the objects named in the messages, through the same filter as the
           archive pipeline (config/pipeline.yaml, sherlock_filter)
  Part B   companions of those objects, through Babamul or Fink
  Part C   light curves and stamps of every Set B object, through Babamul

Replay never moves the reading position in the stream. Follow mode records it
only after a batch is complete, so a batch that failed is read again.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
TAI_MINUS_UTC_S = 37.0
MJD_UNIX_EPOCH = 40587.0
LASAIR_CONDITION_LIMIT = 4096

#: The columns of a Lasair filter topic that let the filter run locally.
FILTER_FIELDS = (
    "glat",
    "nDiaSources",
    "firstDiaSourceMjdTai",
    "tns_name",
    "classification",
    "separationArcsec",
)


# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------


@dataclass
class Trigger:
    """One stream message, reduced to what the pipeline needs."""

    dia_object_id: int
    arrived_unix: float
    ra: float | None = None
    dec: float | None = None
    #: MJD (TAI) of the newest detection named in the message, if any.
    last_mjd: float | None = None
    #: The filter's columns, when the message carries all of them.
    row: dict[str, Any] | None = None


def decode_lasair(payload: bytes, arrived_unix: float) -> Trigger | None:
    """A Lasair filter message: JSON whose columns are the filter's own."""
    try:
        message = json.loads(payload)
    except ValueError:
        return None
    object_id = message.get("diaObjectId", message.get("o"))
    if object_id is None:
        return None
    ra = message.get("ra", message.get("r"))
    dec = message.get("decl", message.get("dec", message.get("d")))
    complete = all(name in message for name in FILTER_FIELDS) and ra is not None
    row = {
        name: message.get(name) for name in ("ra", "decl", "lastDiaSourceMjdTai", *FILTER_FIELDS)
    }
    return Trigger(
        dia_object_id=int(object_id),
        arrived_unix=arrived_unix,
        ra=ra,
        dec=dec,
        last_mjd=message.get("lastDiaSourceMjdTai"),
        row=row | {"diaObjectId": int(object_id)} if complete else None,
    )


def decode_fink(payload: bytes, key: bytes | None, arrived_unix: float) -> Trigger | None:
    """A Fink live-stream message: the whole Rubin alert, its layout in the key."""
    import fastavro

    if not key:
        return None
    try:
        schema = fastavro.parse_schema(json.loads(key))
        alert = fastavro.schemaless_reader(io.BytesIO(payload), schema)
    except Exception:
        return None
    source = alert.get("diaSource") or {}
    object_id = source.get("diaObjectId") or (alert.get("diaObject") or {}).get("diaObjectId")
    if not object_id:  # a solar-system alert has no object
        return None
    return Trigger(
        dia_object_id=int(object_id),
        arrived_unix=arrived_unix,
        ra=source.get("ra"),
        dec=source.get("dec"),
        last_mjd=source.get("midpointMjdTai"),
    )


def mjd_tai_to_unix(mjd_tai: float) -> float:
    return (mjd_tai - MJD_UNIX_EPOCH) * 86400.0 - TAI_MINUS_UTC_S


def unix_to_mjd(unix: float) -> float:
    return unix / 86400.0 + MJD_UNIX_EPOCH


# ---------------------------------------------------------------------------
# Part A: the archive pipeline's filter, on the objects of one batch
# ---------------------------------------------------------------------------


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def passes_filter(row: dict[str, Any], veto: Any, now_mjd: float) -> bool:
    """The Sherlock filter of ``LasairRestSource.build_conditions``, on one row.

    Clause for clause the same as the query the archive pipeline sends, so an
    object passes here exactly when it passes there.
    """
    glat, n_det, first = row.get("glat"), row.get("nDiaSources"), row.get("firstDiaSourceMjdTai")
    if _missing(glat) or abs(glat) <= veto.glat_abs_min:
        return False
    if _missing(n_det) or n_det < veto.n_dia_sources_min:
        return False
    if veto.require_tns_null and not _missing(row.get("tns_name")):
        return False
    label = row.get("classification")
    if not _missing(label) and label in veto.exclude_classifications:
        return False
    separation = row.get("separationArcsec")
    if not _missing(separation) and not (
        veto.host_sep_arcsec_min <= separation <= veto.host_sep_arcsec_max
    ):
        return False
    return not (_missing(first) or first < now_mjd - veto.first_detection_within_days)


def build_set_a(
    triggers: list[Trigger], *, config: Any, settings: dict[str, Any], now_mjd: float
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Set A of one batch, and how it was obtained."""
    from lenssn.sources.base import empty_candidates, normalise
    from lenssn.sources.lasair_rest import COLUMN_MAP, SELECTED, TABLES, LasairRestSource

    newest: dict[int, Trigger] = {}
    for trigger in triggers:
        newest[trigger.dia_object_id] = trigger  # later messages replace earlier ones
    info: dict[str, Any] = {"messages": len(triggers), "objects": len(newest), "lasair_calls": 0}
    local = [t for t in newest.values() if t.row is not None]
    remote = [t.dia_object_id for t in newest.values() if t.row is None]
    kept = [t.row for t in local if passes_filter(t.row, config.sherlock_filter, now_mjd)]
    info["filtered_here"] = len(local)

    if remote:
        source = LasairRestSource(config)
        base = source.build_conditions(
            start_mjd=now_mjd - config.sherlock_filter.first_detection_within_days
        )
        # Lasair refuses a condition longer than 4,096 characters; an id with
        # its comma takes 20.
        fits = (LASAIR_CONDITION_LIMIT - len(base) - 40) // 20
        step = max(1, min(settings["part_a"]["lookup_ids_per_call"], fits))
        chunks = [remote[i : i + step] for i in range(0, len(remote), step)]
        allowed = settings["part_a"]["lookup_max_calls_per_batch"]
        if len(chunks) > allowed:
            info["not_looked_up"] = sum(len(c) for c in chunks[allowed:])
            chunks = chunks[:allowed]
        for chunk in chunks:
            ids = ", ".join(str(i) for i in chunk)
            rows = source._lasair().query(
                selected=SELECTED,
                tables=TABLES,
                conditions=f"{base} AND objects.diaObjectId IN ({ids})",
                limit=len(chunk),
            )
            info["lasair_calls"] += 1
            kept.extend(rows or [])
        info["looked_up_at_lasair"] = sum(len(c) for c in chunks)

    if not kept:
        return empty_candidates(), info | {"set_a": 0}
    frame = pd.DataFrame(kept).rename(columns=COLUMN_MAP)
    frame = normalise(frame, source="stream").drop_duplicates("diaObjectId", ignore_index=True)
    # Part A's window [T1, T2], which Part B's companion window starts from.
    frame["window_start_mjd"] = now_mjd - config.sherlock_filter.first_detection_within_days
    frame["window_end_mjd"] = now_mjd
    return frame, info | {"set_a": len(frame)}


# ---------------------------------------------------------------------------
# one batch through Parts A, B, C
# ---------------------------------------------------------------------------


@dataclass
class Batch:
    triggers: list[Trigger] = field(default_factory=list)

    @property
    def objects(self) -> int:
        return len({t.dia_object_id for t in self.triggers})


def process_batch(
    batch: Batch, *, config: Any, settings: dict[str, Any], out_root: Path, label: str
) -> dict[str, Any]:
    """Parts A, B and C for one batch. Returns the timings and counts."""
    from lenssn import bulk
    from lenssn.partb import get_backend

    out = out_root / label
    out.mkdir(parents=True, exist_ok=True)
    arrived = [t.arrived_unix for t in batch.triggers]
    delays = sorted(
        t.arrived_unix - mjd_tai_to_unix(t.last_mjd)
        for t in batch.triggers
        if t.last_mjd is not None
    )
    summary: dict[str, Any] = {
        "batch": label,
        "first_arrival_utc": dt.datetime.fromtimestamp(min(arrived), dt.UTC).isoformat(),
        "last_arrival_utc": dt.datetime.fromtimestamp(max(arrived), dt.UTC).isoformat(),
        # time from the exposure to the message being in the stream
        "exposure_to_stream_s": (
            {
                "median": round(delays[len(delays) // 2]),
                "min": round(delays[0]),
                "max": round(delays[-1]),
            }
            if delays
            else None
        ),
    }

    started = time.perf_counter()
    set_a, info = build_set_a(
        batch.triggers, config=config, settings=settings, now_mjd=unix_to_mjd(max(arrived))
    )
    summary["part_a"] = info | {"seconds": round(time.perf_counter() - started, 1)}
    set_a.to_parquet(out / "seta.parquet", index=False)
    if set_a.empty:
        return _close(out, summary)

    started = time.perf_counter()
    config.associate.spatial_method = settings["part_b"]["spatial_method"]
    result = get_backend(settings["part_b"]["route"]).run(set_a, config=config)
    result.setb.to_parquet(out / "setb.parquet", index=False)
    result.pairs.to_parquet(out / "pairs.parquet", index=False)
    result.groups.to_parquet(out / "groups.parquet", index=False)
    summary["part_b"] = {
        "route": settings["part_b"]["route"],
        "method": settings["part_b"]["spatial_method"],
        "seconds": round(time.perf_counter() - started, 1),
        "requests": result.stats.get("requests_sent"),
        "set_b": len(result.setb),
        "pairs": len(result.pairs),
        "companions_outside_set_a": int((~result.setb["in_set_a"]).sum()),
    }

    if settings["part_c"]["route"] == "babamul":
        started = time.perf_counter()
        pool = bulk._babamul(config)
        curves = bulk.lightcurves_babamul(result.setb, broker=pool)
        curves.to_parquet(out / "lightcurves_babamul.parquet", index=False)
        summary["part_c"] = {
            "alerts": len(curves),
            "objects_with_alerts": int(curves["diaObjectId"].nunique()) if len(curves) else 0,
            "lightcurve_seconds": round(time.perf_counter() - started, 1),
        }
        # Whether the broker already holds the triggering alert: per Set A
        # object, the newest alert in its light curve against the newest
        # detection named in the message.
        told = {t.dia_object_id: t.last_mjd for t in batch.triggers if t.last_mjd is not None}
        held = curves.groupby("diaObjectId")["midpointMjdTai"].max() if len(curves) else {}
        in_a = [int(i) for i in set_a["diaObjectId"] if int(i) in told]
        summary["part_c"]["set_a_objects_checked"] = len(in_a)
        summary["part_c"]["trigger_alert_already_held"] = sum(
            1 for i in in_a if i in held and held[i] >= told[i] - 1e-6
        )
        if settings["part_c"]["stamps"] and len(curves):
            started = time.perf_counter()
            babamul = config.pool.babamul
            stats = bulk.stamps_babamul(
                curves,
                broker=pool,
                out_dir=out_root / "stamps_babamul",
                batch_size=babamul.stamps_per_request,
                max_workers=babamul.max_workers,
                extra_layers=config.partc.alerce_extra_layers,
                progress=False,
            )
            summary["part_c"]["stamps"] = stats
            summary["part_c"]["stamp_seconds"] = round(time.perf_counter() - started, 1)
    return _close(out, summary)


def _close(out: Path, summary: dict[str, Any]) -> dict[str, Any]:
    summary["total_seconds"] = round(
        sum(
            part.get(name, 0)
            for part in (
                summary.get("part_a", {}),
                summary.get("part_b", {}),
                summary.get("part_c", {}),
            )
            for name in ("seconds", "lightcurve_seconds", "stamp_seconds")
        ),
        1,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    with (out.parent / "batches.jsonl").open("a") as handle:
        handle.write(json.dumps(summary, default=str) + "\n")
    return summary


# ---------------------------------------------------------------------------
# reading the stream
# ---------------------------------------------------------------------------


def connection(settings: dict[str, Any], config: Any) -> dict[str, Any]:
    trigger = settings["trigger"]
    if trigger["broker"] == "lasair":
        return {"bootstrap.servers": config.lasair.kafka.broker}
    if trigger["broker"] == "fink":
        registered = yaml.safe_load(
            (Path.home() / ".finkclient" / "lsst_credentials.yml").read_text()
        )
        return {"bootstrap.servers": registered["servers"]}
    raise SystemExit(f"unknown trigger.broker {trigger['broker']!r}: lasair or fink")


def decode(settings: dict[str, Any], message: Any) -> Trigger | None:
    arrived = message.timestamp()[1] / 1000.0
    if settings["trigger"]["broker"] == "fink":
        return decode_fink(message.value(), message.key(), arrived)
    return decode_lasair(message.value(), arrived)


def replay(settings: dict[str, Any], config: Any, *, hours: float) -> Iterator[Batch]:
    """Batches of what arrived in the last ``hours``; commits no reading position."""
    from confluent_kafka import Consumer, TopicPartition

    topic = settings["trigger"]["topic"]
    consumer = Consumer(
        connection(settings, config)
        | {"group.id": "lenssn-stream-replay", "enable.auto.commit": False}
    )
    partitions = list(consumer.list_topics(topic, timeout=30).topics[topic].partitions)
    since = int((time.time() - hours * 3600) * 1000)
    starts = consumer.offsets_for_times(
        [TopicPartition(topic, p, since) for p in partitions], timeout=30
    )
    ends = {
        p: consumer.get_watermark_offsets(TopicPartition(topic, p), timeout=30)[1]
        for p in partitions
    }
    todo = [tp for tp in starts if 0 <= tp.offset < ends[tp.partition]]
    triggers: list[Trigger] = []
    if todo:
        consumer.assign(todo)
        open_partitions = {tp.partition for tp in todo}
        while open_partitions:
            message = consumer.poll(15)
            if message is None:
                break
            if message.error():
                continue
            if message.offset() >= ends[message.partition()] - 1:
                open_partitions.discard(message.partition())
            trigger = decode(settings, message)
            if trigger is not None:
                triggers.append(trigger)
    consumer.close()
    triggers.sort(key=lambda t: t.arrived_unix)
    batch = Batch()
    for trigger in triggers:
        too_long = batch.triggers and (
            trigger.arrived_unix - batch.triggers[0].arrived_unix > settings["batch"]["seconds"]
        )
        if too_long or batch.objects >= settings["batch"]["max_objects"]:
            yield batch
            batch = Batch()
        batch.triggers.append(trigger)
    if batch.triggers:
        yield batch


def follow(settings: dict[str, Any], config: Any) -> Iterator[tuple[Batch, Any]]:
    """Batches as they arrive, each with the consumer, so the caller can commit."""
    from confluent_kafka import Consumer

    consumer = Consumer(
        connection(settings, config)
        | {
            "group.id": settings["trigger"]["group_id"],
            "enable.auto.commit": False,
            "auto.offset.reset": settings["trigger"]["start"],
        }
    )
    consumer.subscribe([settings["trigger"]["topic"]])
    batch, opened = Batch(), time.time()
    try:
        while True:
            message = consumer.poll(settings["batch"]["poll_seconds"])
            if message is not None and not message.error():
                trigger = decode(settings, message)
                if trigger is not None:
                    if not batch.triggers:
                        opened = time.time()
                    batch.triggers.append(trigger)
            full = batch.objects >= settings["batch"]["max_objects"]
            if batch.triggers and (full or time.time() - opened >= settings["batch"]["seconds"]):
                yield batch, consumer
                batch = Batch()
    finally:
        consumer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--settings", default=str(ROOT / "stream" / "stream.yaml"))
    parser.add_argument("--topic", help="overrides trigger.topic")
    parser.add_argument("--broker", help="overrides trigger.broker: lasair | fink")
    parser.add_argument("--part-b", help="overrides part_b.route: babamul | fink")
    parser.add_argument("--replay-hours", type=float, help="replay the last N hours and stop")
    parser.add_argument("--follow", action="store_true", help="listen from now on")
    parser.add_argument("--max-batches", type=int, default=0, help="stop after N batches")
    parser.add_argument("--label", default="", help="name of the output folder for this run")
    args = parser.parse_args()

    from lenssn.config import load_config

    settings = yaml.safe_load(Path(args.settings).read_text())
    if args.topic:
        settings["trigger"]["topic"] = args.topic
    if args.broker:
        settings["trigger"]["broker"] = args.broker
    if args.part_b:
        settings["part_b"]["route"] = args.part_b
    if not settings["trigger"]["topic"]:
        raise SystemExit("no topic: set trigger.topic in stream/stream.yaml or pass --topic")
    if bool(args.follow) == (args.replay_hours is not None):
        raise SystemExit("choose one of --follow or --replay-hours N")
    config = load_config()
    run = args.label or f"{dt.datetime.now(dt.UTC):%Y-%m-%dT%H%M%S}"
    out_root = ROOT / settings["output"]["dir"] / run
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "settings.json").write_text(json.dumps(settings, indent=1))
    print(
        f"topic {settings['trigger']['topic']} ({settings['trigger']['broker']}); output {out_root}"
    )

    def report(summary: dict[str, Any]) -> None:
        print(json.dumps(summary, default=str), flush=True)

    done = 0
    if args.follow:
        for batch, consumer in follow(settings, config):
            label = f"batch_{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%S}"
            report(
                process_batch(
                    batch, config=config, settings=settings, out_root=out_root, label=label
                )
            )
            consumer.commit(asynchronous=False)  # commit only after the batch is complete
            done += 1
            if args.max_batches and done >= args.max_batches:
                break
    else:
        for batch in replay(settings, config, hours=args.replay_hours):
            first = dt.datetime.fromtimestamp(batch.triggers[0].arrived_unix, dt.UTC)
            label = f"batch_{first:%Y%m%dT%H%M%S}"
            report(
                process_batch(
                    batch, config=config, settings=settings, out_root=out_root, label=label
                )
            )
            done += 1
            if args.max_batches and done >= args.max_batches:
                break
    print(f"{done} batch(es) done")


if __name__ == "__main__":
    main()
