"""Report whether the alert streams are open. For each topic of a Kafka broker:
how many messages it holds, how many arrived in the last hour / today (UTC) /
last 24 h, and when the newest one arrived. Reads positions only and commits
nothing, so no consumer group's reading position is moved.

    python stream/probe_streams.py lasair
    python stream/probe_streams.py fink
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

import yaml
from confluent_kafka import Consumer, TopicPartition

ROOT = Path(__file__).resolve().parents[1]


def settings(which: str) -> dict[str, object]:
    if which == "lasair":
        cfg = yaml.safe_load((ROOT / "config" / "pipeline.yaml").read_text())
        return {
            "bootstrap.servers": cfg["lasair"]["kafka"]["broker"],
            "group.id": "lenssn-probe-readonly",
        }
    if which == "fink":
        cred = yaml.safe_load((Path.home() / ".finkclient" / "lsst_credentials.yml").read_text())
        out: dict[str, object] = {"bootstrap.servers": cred["servers"], "group.id": cred["groupid"]}
        if cred.get("password"):
            out |= {
                "security.protocol": "sasl_plaintext",
                "sasl.mechanism": "SCRAM-SHA-512",
                "sasl.username": cred["username"],
                "sasl.password": cred["password"],
            }
        return out
    raise SystemExit(f"unknown stream {which!r}")


def main() -> None:
    which = sys.argv[1]
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    consumer = Consumer(
        settings(which) | {"enable.auto.commit": False, "session.timeout.ms": 10000}
    )
    meta = consumer.list_topics(timeout=30)
    print("advertised:", sorted(f"{b.host}:{b.port}" for b in meta.brokers.values()))
    # Fink's broker also carries thousands of personal delivery topics
    # (ftransfer_*, fxmatch_*); they are not the live stream.
    skip = ("__", "ftransfer_", "fxmatch_")
    topics = sorted(t for t in meta.topics if not t.startswith(skip) and only in t)
    print(len(meta.topics), "topics;", len(topics), "examined")
    now = dt.datetime.now(dt.UTC)
    marks = {
        "last_hour": now - dt.timedelta(hours=1),
        "today_utc": now.replace(hour=0, minute=0, second=0, microsecond=0),
        "last_24h": now - dt.timedelta(hours=24),
        "last_7d": now - dt.timedelta(days=7),
    }
    rows = []
    for topic in topics:
        parts = list(meta.topics[topic].partitions)
        row: dict[str, object] = {"topic": topic, "partitions": len(parts), "held": 0}
        row |= dict.fromkeys(marks, 0)
        highs = {}
        try:
            for p in parts:
                low, high = consumer.get_watermark_offsets(TopicPartition(topic, p), timeout=15)
                highs[p] = high
                row["held"] += high - low
            if row["held"]:
                for name, when in marks.items():
                    found = consumer.offsets_for_times(
                        [TopicPartition(topic, p, int(when.timestamp() * 1000)) for p in parts],
                        timeout=15,
                    )
                    row[name] = sum(
                        highs[tp.partition] - tp.offset for tp in found if tp.offset >= 0
                    )
                # how recent the newest message is, in steps (no message is read)
                for minutes in (10, 60, 360, 1440, 4320, 10080):
                    when = now - dt.timedelta(minutes=minutes)
                    found = consumer.offsets_for_times(
                        [TopicPartition(topic, p, int(when.timestamp() * 1000)) for p in parts],
                        timeout=15,
                    )
                    if any(tp.offset >= 0 and highs[tp.partition] > tp.offset for tp in found):
                        row["newest_within_min"] = minutes
                        break
        except Exception as exc:  # an unreadable topic is recorded and skipped
            row["error"] = str(exc)[:120]
        rows.append(row)
    consumer.close()
    out = ROOT / "data" / "logs" / f"stream_{now:%Y-%m-%d}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"topics_{which}_{now:%H%M}.json"
    path.write_text(json.dumps({"asked_utc": now.isoformat(), "rows": rows}, indent=1))
    active = sorted((r for r in rows if r["last_7d"]), key=lambda r: -int(r["last_24h"]))
    today = sum(1 for r in rows if r["today_utc"])
    hour = sum(1 for r in rows if r["last_hour"])
    print(f"asked at {now:%Y-%m-%d %H:%M:%S} UTC")
    print(f"topics with a message in the last 7 days: {len(active)}; today: {today}; 1 h: {hour}")
    head = f"{'held':>9s} {'7d':>9s} {'24h':>8s} {'today':>8s} {'1h':>7s}"
    print(f"{'topic':58s} {head}  newest within (min)")
    for r in active[:45]:
        counts = f"{r['held']:9d} {r['last_7d']:9d} {r['last_24h']:8d} {r['today_utc']:8d}"
        recent = f"{r['last_hour']:7d}  {r.get('newest_within_min')}"
        print(f"{str(r['topic'])[:58]:58s} {counts} {recent}")
    print("written:", path)


if __name__ == "__main__":
    started = time.perf_counter()
    main()
    print(f"{time.perf_counter() - started:.0f} s")
