# The stream pipeline

Listens to one alert-stream topic and, every few minutes, runs Parts A, B and
C on the objects that received a new alert. It uses the archive pipeline's
package (`src/lenssn`), filter, criteria and broker routes, and changes none
of them.

| part | what | how |
|---|---|---|
| A | keep the objects that pass the filter (`sherlock_filter` in `config/pipeline.yaml`) | from the message itself if it carries the filter's columns; otherwise one look-up at Lasair per 150 objects |
| B | companions, same radius and time gap as the archive pipeline | Babamul (default) or Fink |
| C | light curves and stamps of every Set B object | Babamul; stamps go to one folder shared by all batches |

## Files

| file | what |
|---|---|
| `lsn_stream.py` | the pipeline |
| `stream.yaml` | its settings (topic, batch length, routes) |
| `probe_streams.py` | is a stream open? message counts per topic for the last hour / today / 24 h / 7 days, reading no message |
| `tests/test_stream.py` | tests of the message reading and the filter (`pytest stream/tests`) |

## Commands

```bash
python stream/probe_streams.py lasair        # is Lasair's stream open?
python stream/probe_streams.py fink          # is Fink's?

# replay the last 24 hours as if they were arriving now (moves nothing)
python stream/lsn_stream.py --topic <topic> --replay-hours 24

# listen from now on; Ctrl-C stops; a re-start continues where it stopped
python stream/lsn_stream.py --topic <topic> --follow

# variants
python stream/lsn_stream.py --broker fink --topic fink_extragalactic_new_candidate_lsst --replay-hours 24
python stream/lsn_stream.py --topic <topic> --replay-hours 24 --part-b fink
```

Output, under `data/stream/<run>/`:

- `batch_<time>/` with `seta.parquet`, `setb.parquet`, `pairs.parquet`,
  `groups.parquet`, `lightcurves_babamul.parquet`, `summary.json`
- `stamps_babamul/`, shared by all batches
- `batches.jsonl`, one line per batch

## The trigger topic

**Lasair.** A topic exists for each saved filter that has its stream switched
on. [`docs/lasair_stream_filter.md`](../docs/lasair_stream_filter.md) gives the
filter to save. If the topic carries the filter's columns, Part A needs no
request to Lasair.

**Fink.** Needs a registration with `fink-client`
(`~/.finkclient/lsst_credentials.yml`). A Fink message is the whole alert;
Part A then looks the objects up at Lasair, which allows 100 calls an hour and
about 170 object ids per call, so a busy topic can exceed that.

## Status

Tested on replays of recorded nights with both triggers and both Part B
routes. The follow mode has not yet been run on a night with arriving alerts.
