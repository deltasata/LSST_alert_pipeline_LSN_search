# lenssn

[![tests](https://github.com/deltasata/LSST_alert_pipeline_LSN_search/actions/workflows/ci.yml/badge.svg)](https://github.com/deltasata/LSST_alert_pipeline_LSN_search/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**In short:** a production data pipeline for a rare-event search in the Rubin Observatory LSST
survey (~10M alerts per night). It pulls events from six external data providers through REST
APIs and Kafka streams, cross-matches them in space and time with SQL that runs on both BigQuery
and DuckDB, and stores the complete time series and image stamps as Parquet. Typed config, a CLI,
cost guards on BigQuery, and 500+ automated tests (pytest, ruff, mypy) that run on every push.

Collects the Rubin/LSST DIAObjects relevant to a search for gravitationally
lensed supernovae and other lensed transients, together with their complete
alert data: photometry, timestamps, DIASource records and the time series of
postage stamps (science, template, difference).

It does **not** select lensed-supernova candidates. The output is meant to be
inclusive; candidate selection is a separate, downstream task.

Throughout, an **alert** is one detection (one DIASource, one stamp triplet)
and an **object** is one DIAObject, i.e. the time series of alerts at one
position.

## What it does

| part | result | how |
|---|---|---|
| **A** | **Set A**: objects first detected in a recent window that pass a contaminant filter | Lasair, with its Sherlock classification |
| **B** | **Set B**: Set A plus every object associated with a Set A object in space and time | a second broker supplies the companions, including objects that are not in Set A |
| **C** | light curves, full alert records and stamps of every Set B object | one or two brokers, chosen per product |

### Part A: the filter

Set in `sherlock_filter` of `config/pipeline.yaml`. As shipped: Galactic
latitude |b| > 5°, at least 2 detections, first detection within the last
100 days, no TNS name, Sherlock class not one of VS, CV, BS, AGN, VARIABLE,
and host separation either unknown or between 0.5″ and 10″.

### Part B: the association

Two spatial methods, selectable per run:

| method | compares |
|---|---|
| **Method 1** (`object`) | the objects' representative positions: associated if within the radius |
| **Method 2** (`alert`) | the positions of the individual alerts: associated if any pair of alerts is within the radius |

Then a temporal condition on the two objects' observation intervals
`[first, last]`:

```
gap = max(0, max(first_A, first_B) - min(last_A, last_B))      keep gap <= t
```

As shipped the radius is 10″ and `t` is 100 days (`pair_search` in the
settings). Associations are transitive (A–B and B–C form one group), every
associated object is kept whether or not it is in Set A, and Set A objects
with no companion are kept as single members. Only associations that involve
a Set A object are recorded.

## Two pipelines

| name | what it is | where |
|---|---|---|
| **archive pipeline** | asks the brokers' archives for a time window, after the fact; Parts A, B, C on one large Set A | `src/lenssn`, the `lenssn` command, `config/pipeline.yaml` |
| **stream pipeline** | listens to an alert stream and runs Parts A, B, C on the small set of objects that received an alert in the last few minutes | [`stream/`](./stream/README.md) |

The rest of this file is about the archive pipeline.

## Brokers and routes

| broker | account | Part A | Part B | light curves | stamps | other |
|---|---|---|---|---|---|---|
| **Lasair** | token | yes | – | – | yes (default) | stream trigger |
| **Pitt-Google** | Google Cloud project | – | yes (default) | yes (default) | closed, see below | alert counts |
| **ALeRCE** | none | detection counts | yes | yes | yes, small sets | forced photometry |
| **Babamul** | token | – | yes | yes | yes | – |
| **Fink** | none (registration for the stream and the crossmatch) | – | yes, two routes | yes | yes, small sets | stream trigger, alert counts |
| **ANTARES** | none | – | – | – | – | annotation of Set B |

Things worth knowing before choosing:

- **Pitt-Google** is queried through BigQuery and is metered: every query is
  estimated first, refused above a per-query limit, and entered in a ledger
  with a monthly limit (`bigquery.cost_guard`). Part B has three ways of
  asking (`pairs`, `cone`, `pixels`) that give the same Set B. Its stamps are
  in a requester-pays bucket and need extra permissions on your own project.
- **Fink** offers two Part B routes. `fink` sends one cone search per Set A
  object and refuses a Set A larger than `pool.fink.max_requests_per_run`
  (10,000), the load Fink asks users to keep rare. `fink_xmatch` uses one
  crossmatch job against an uploaded catalogue; the job is submitted by hand
  on Fink's web form. Fink's stamp route sends one request per alert and is
  for small sets only.
- **ALeRCE** answers HTTP 429 for some minutes after too many requests from
  one address, so every request is paced (`pool.alerce.min_interval_s`); its
  stamp route is slow and limited to `partc.alerce_max_alerts_per_run`.
- **Babamul** gives each object the position of its first alert, not Rubin's
  object position. Method 2 through Babamul is exact; Method 1 can differ at
  the edge of the radius.
- **Lasair** stamps are fetched per alert without a token. Where Lasair has no
  image for an alert, that alert and the next alert of the same object are
  fetched from ALeRCE instead (`partc.lasair_fallback`).
- **Lasair's detection count** is Rubin's own counter, which can run low for
  objects seen in back-to-back visits. `build-seta --count-from alerce` uses
  ALeRCE's count of the alerts for objects below the cut.
- Postage stamps are not all the same size (most are 30×30 pixels; brighter
  sources get larger ones). The three images of one alert always match.

## Installation

Python 3.12.

```bash
conda env create -f environment.yml
conda activate lsst_alerts_multi_brok_test
pip install -e .
```

or, without conda:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Credentials

Copy `.env.example` to `.env` and fill in what you need:

| for | what |
|---|---|
| Lasair (Part A) | an API token from your Lasair profile |
| Pitt-Google | your own Google Cloud project and a service-account key with the BigQuery Job User role |
| Babamul | an API token from your Babamul profile |
| Fink stream / crossmatch | a registration with `fink-client` |

`.env` and `.secrets/` are ignored by git. `git config core.hooksPath
.githooks` enables a check that refuses to commit anything shaped like a
secret.

`lenssn doctor` reports which credentials are found.

## Running

The whole chain with the settings in `config/pipeline.yaml`:

```bash
python scripts/run_pipeline.py                     # Parts A, B, C
python scripts/run_pipeline.py --max-objects 1000  # Part C on the first 1,000 objects
```

Or one part at a time:

```bash
# Part A
lenssn build-seta                      # window from the settings
lenssn build-seta --days 30            # another window
lenssn build-seta --count-from alerce  # ALeRCE's detection counts

# Part B
lenssn build-setb                                   # default route and method
lenssn build-setb --backend babamul --spatial-method alert
lenssn build-setb --backend pittgoogle --strategy cone --spatial-method object

# Part B through Fink's crossmatch service
lenssn fink-catalogue                  # writes the catalogue to upload
#   submit it on Fink's data-transfer page, fetch the result with finkctl, then
lenssn build-setb --backend fink_xmatch --delivery <folder>

# Part C
lenssn fetch-data --product lightcurves                # default route
lenssn fetch-data --product lightcurves --route babamul
lenssn fetch-data --product full                       # light curves, records, stamps
lenssn fetch-data --product full --route babamul --max-objects 100
lenssn fetch-data --product forced                     # forced photometry (ALeRCE)
```

`--backend` is one of `pittgoogle`, `alerce`, `babamul`, `fink`,
`fink_xmatch`; `--route` for light curves is one of `pittgoogle`, `fink`,
`alerce`, `babamul`, and for stamps one of `lasair`, `babamul`, `alerce`,
`fink`, `pittgoogle`. `--night` is a label for the output folder (a date),
not a time filter. Re-running a finished step does nothing unless `--force`
is given.

Other commands:

| command | what |
|---|---|
| `lenssn annotate-setb` | adds ANTARES's catalogue matches, tags and grouping to Set B |
| `lenssn count-alerts --from T1 --to T2` | how many alerts LSST sent between two UTC times, from Pitt-Google, Fink and Lasair separately |
| `lenssn partb-check` | describes the Part B routes |
| `lenssn doctor`, `source-check`, `pool-check` | check credentials and which brokers answer |
| `lenssn discover-schema`, `discover-topics` | read the Pitt-Google table layout; check which survey a Lasair stream serves |
| `lenssn config-show` | prints the settings in use |

Every command has `--help`.

## Output

Under `data/` (ignored by git):

| path | content |
|---|---|
| `candidates/seta_<date>.parquet` | Set A, one row per object |
| `candidates/setb/night=<label>/part-*.parquet` | Set B, one row per object: whether it has a companion, whether it is in Set A, its group |
| `candidates/setb/night=<label>/pairs.parquet` | the associated pairs, with separation and time gap |
| `candidates/setb/night=<label>/groups.parquet` | one row per group |
| `raw/setb_night=<label>/lightcurves_<route>.parquet` | one row per alert: time, band, fluxes and errors, position |
| `raw/setb_night=<label>/stamps_<route>/` | one compressed NumPy file per alert with the three images |
| `bq_usage.jsonl` | the ledger of BigQuery queries |

## Layout

| path | content |
|---|---|
| `src/lenssn/sources/` | Part A: Set A from Lasair |
| `src/lenssn/partb/` | Part B: one file per route; the routes share only the criteria |
| `src/lenssn/associate.py` | the association criteria and the assembly of Set B |
| `src/lenssn/pools/` | access to each broker |
| `src/lenssn/bulk.py`, `lasair_stamps.py` | Part C |
| `src/lenssn/bq.py` | BigQuery access and the cost guard |
| `src/lenssn/cli.py` | the `lenssn` command |
| `config/pipeline.yaml` | all settings |
| `stream/` | the stream pipeline |
| `tests/`, `stream/tests/` | tests; none needs the network |

## Development

```bash
pip install -e ".[dev]"
pytest
pytest stream/tests
ruff check src tests stream
mypy
```

## License

MIT.
