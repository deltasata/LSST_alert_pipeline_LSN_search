"""``lenssn`` command line interface.

One command per part of the pipeline, plus discovery and diagnostic commands.
Every command takes ``--config``; commands that write a night's output skip a
night that is already complete unless ``--force`` is given.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer

from lenssn import __version__
from lenssn.config import PipelineConfig, load_config
from lenssn.logging_utils import configure_logging

app = typer.Typer(
    name="lenssn",
    help="Lensed-supernova candidate pipeline over the LSST alert stream.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Path to pipeline.yaml (default: config/pipeline.yaml)."),
]
NightOption = Annotated[
    str | None,
    typer.Option("--night", help="Night to process, YYYY-MM-DD (default: most recent)."),
]
ForceOption = Annotated[
    bool,
    typer.Option("--force", help="Re-run even if this night's checkpoint is already complete."),
]


def _load(config_path: Path | None) -> PipelineConfig:
    cfg = load_config(config_path)
    configure_logging(cfg.logging.level)
    return cfg


@app.command("version")
def version_cmd() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("config-show")
def config_show(
    config: ConfigOption = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit JSON instead of a summary.")
    ] = False,
) -> None:
    """Show the resolved configuration and flag anything discovery must fill in."""
    cfg = _load(config)

    if as_json:
        typer.echo(json.dumps(cfg.model_dump(mode="json"), indent=2))
        return

    typer.secho(f"repo root        {cfg.repo_root}", bold=True)
    typer.echo(f"lasair endpoint  {cfg.lasair.api_endpoint}")
    typer.echo(f"lasair kafka     {cfg.lasair.kafka.broker}  group={cfg.lasair.kafka.group_id}")
    typer.echo(f"bq source        {cfg.bigquery.source_project}.{cfg.bigquery.dataset}")
    typer.echo(f"bq partition     {cfg.bigquery.partition_column}")
    typer.echo(f"bq clustering    {', '.join(cfg.bigquery.clustering_columns)}")
    typer.echo(
        f"cost guard       {cfg.bigquery.cost_guard.max_gb_scanned:g} GB/query, "
        f"{cfg.bigquery.cost_guard.monthly_budget_gb:g} GB/month"
    )
    typer.echo(
        f'pair search      {cfg.pair_search.radius_arcsec_min:g}"-'
        f'{cfg.pair_search.radius_arcsec:g}", gap < '
        f"{cfg.pair_search.time_gap_days_max:g} d, healpix order "
        f"{cfg.pair_search.healpix_order}"
    )
    typer.echo(
        f"sherlock veto    |b| > {cfg.sherlock_filter.glat_abs_min:g} deg, "
        f"nDiaSources >= {cfg.sherlock_filter.n_dia_sources_min}, "
        f"first detection < {cfg.sherlock_filter.first_detection_within_days:g} d ago"
    )
    typer.echo(f"  excluding      {', '.join(cfg.sherlock_filter.exclude_classifications)}")

    unresolved = _unresolved(cfg)
    typer.echo()
    if unresolved:
        typer.secho("Awaiting schema discovery:", fg=typer.colors.YELLOW, bold=True)
        for key in unresolved:
            typer.secho(f"  - {key}", fg=typer.colors.YELLOW)
        typer.secho("  run: lenssn discover-schema", fg=typer.colors.YELLOW)
    else:
        typer.secho("All discovery values resolved.", fg=typer.colors.GREEN)


def _unresolved(cfg: PipelineConfig) -> list[str]:
    """Config values that schema discovery is responsible for filling in."""
    pending: list[str] = []
    if not cfg.bigquery.table_fqn and not cfg.bigquery.table:
        pending.append("bigquery.table / bigquery.table_fqn")
    if not cfg.bigquery.location:
        pending.append("bigquery.location")
    if not cfg.lasair.kafka.topic:
        pending.append("lasair.kafka.topic")
    if not cfg.cutouts.bucket:
        pending.append("cutouts.bucket")
    return pending


@app.command("doctor")
def doctor(config: ConfigOption = None) -> None:
    """Offline health check: config valid, imports present, secrets available."""
    import importlib
    import os
    import sys

    ok = True

    typer.secho("config", bold=True)
    try:
        cfg = _load(config)
        typer.secho("  ok   pipeline.yaml parses and validates", fg=typer.colors.GREEN)
    except Exception as exc:  # doctor reports problems, it never raises them
        typer.secho(f"  FAIL {type(exc).__name__}: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    typer.secho("interpreter", bold=True)
    typer.echo(f"  python {sys.version.split()[0]}  {sys.executable}")
    # An inherited PYTHONPATH can shadow the project's imports.
    pythonpath = os.environ.get("PYTHONPATH", "")
    if pythonpath:
        typer.secho(
            f"  WARN PYTHONPATH is set ({pythonpath!r}). It can shadow project "
            "imports; consider unsetting it.",
            fg=typer.colors.YELLOW,
        )

    typer.secho("imports", bold=True)
    for module in (
        "lasair",
        "pittgoogle",
        "confluent_kafka",
        "astropy",
        "hpgeom",
        "duckdb",
        "pandas",
        "pyarrow",
        "google.cloud.bigquery",
    ):
        try:
            importlib.import_module(module)
            typer.secho(f"  ok   {module}", fg=typer.colors.GREEN)
        except Exception as exc:  # doctor reports problems, it never raises them
            ok = False
            typer.secho(f"  FAIL {module}: {type(exc).__name__}", fg=typer.colors.RED)

    typer.secho("secrets", bold=True)
    from lenssn.config import Secrets

    secrets = Secrets()
    # The Lasair token can come from the environment or from a file;
    # has_lasair_token covers both. The origin is a path, never the token itself.
    for label, present, detail in (
        ("LASAIR_TOKEN", secrets.has_lasair_token, secrets.lasair_token_origin),
        ("GOOGLE_APPLICATION_CREDENTIALS", secrets.google_application_credentials is not None, ""),
        ("GCP_PROJECT_ID", bool(secrets.gcp_project_id), ""),
    ):
        if present:
            suffix = f"  <- {detail}" if detail else ""
            typer.secho(f"  ok   {label} is set{suffix}", fg=typer.colors.GREEN)
        else:
            typer.secho(f"  --   {label} is not set", fg=typer.colors.YELLOW)

    typer.secho("paths", bold=True)
    for name, value in cfg.paths.model_dump().items():
        exists = Path(value).is_dir()
        typer.echo(f"  {'ok  ' if exists else '--  '} {name}: {value}")

    typer.echo()
    if _unresolved(cfg):
        typer.secho(
            "Schema discovery has not run yet (lenssn discover-schema).",
            fg=typer.colors.YELLOW,
        )
    raise typer.Exit(code=0 if ok else 1)


@app.command("source-check")
def source_check(
    config: ConfigOption = None,
    days_ago: Annotated[
        float | None,
        typer.Option("--days-ago", help="Check which sources can still reach data this old."),
    ] = None,
) -> None:
    """Survey candidate sources: REST vs Kafka, and what each can still reach."""
    from lenssn import sources

    cfg = _load(config)
    typer.secho(f"configured source: {cfg.alerts.source}", bold=True)
    typer.echo()

    for status in sources.survey(cfg):
        colour = typer.colors.GREEN if status.available else typer.colors.YELLOW
        current = "  <- configured" if status.name == cfg.alerts.source else ""
        typer.secho(
            f"  {'ok  ' if status.available else '--  '}{status.name}{current}",
            fg=colour,
            bold=True,
        )
        typer.echo(f"       {status.detail}")
        try:
            caps = sources.get_source(cfg, status.name).capabilities
            typer.echo(
                f"       historical={caps.historical_window}  live={caps.live_stream}  "
                f"retention={caps.retention_days or 'unbounded'}  "
                f"needs_process={caps.needs_consumer_process}"
            )
            if days_ago is not None:
                reach = caps.can_reach(days_ago)
                typer.secho(
                    f"       can reach data {days_ago:g} d old: {reach}",
                    fg=typer.colors.GREEN if reach else typer.colors.RED,
                )
        except Exception:  # capabilities are informational
            pass
        typer.echo()


@app.command("pool-check")
def pool_check(config: ConfigOption = None) -> None:
    """Survey every companion-pool provider: which ones hold LSST data."""
    from lenssn import pools

    cfg = _load(config)
    typer.secho(f"configured provider: {cfg.pool.provider}", bold=True)
    typer.echo()

    for status in pools.survey(cfg):
        marker = "ok  " if status.available else "FAIL"
        colour = typer.colors.GREEN if status.available else typer.colors.RED
        current = "  <- configured" if status.name == cfg.pool.provider else ""
        typer.secho(f"  {marker} {status.name}{current}", fg=colour, bold=True)
        typer.echo(f"       {status.detail}")
        if status.n_alerts:
            typer.echo(f"       alerts    {status.n_alerts:,}")
        if status.first_night or status.last_night:
            typer.echo(f"       coverage  {status.first_night} .. {status.last_night}")
        if status.schema_version:
            typer.echo(f"       schema    {status.schema_version}")
        try:
            caps = pools.get_pool(cfg, status.name).capabilities
            typer.echo(
                f"       can do    bulk_window={caps.bulk_window}  cone={caps.cone}  "
                f"metered={caps.metered}"
            )
        except Exception:  # capabilities are informational
            pass
        typer.echo()


@app.command("search")
def search(
    ra: Annotated[float, typer.Option("--ra", help="Field centre RA, degrees.")],
    dec: Annotated[float, typer.Option("--dec", help="Field centre Dec, degrees.")],
    field_radius: Annotated[
        float, typer.Option("--field-radius", help="Field radius in arcsec to search within.")
    ] = 600.0,
    provider: Annotated[
        str | None, typer.Option("--provider", help="Force a broker: fink | pittgoogle.")
    ] = None,
    allow_simulated: Annotated[
        bool, typer.Option("--allow-simulated", help="Permit providers with no real data.")
    ] = False,
    min_detections: Annotated[
        int | None, typer.Option("--min-detections", help="Override nDiaSources cut.")
    ] = None,
    config: ConfigOption = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Where to write the pairs parquet.")
    ] = None,
) -> None:
    """Pair search in one field of the sky, against any broker.

    Pick a broker with --provider, or let the configured fallback chain choose;
    the same search runs either way.
    """
    from lenssn import pools, stage3_pairs

    cfg = _load(config)

    try:
        source, notes = pools.resolve(cfg, prefer=provider, require_real_data=not allow_simulated)
    except pools.PoolUnavailableError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    typer.secho("broker selection", bold=True)
    for note in notes:
        typer.echo(f"  {note}")
    caps = source.capabilities
    typer.echo(
        f"  capabilities: bulk_window={caps.bulk_window} cone={caps.cone} "
        f"cutouts={caps.cutouts} metered={caps.metered} real_data={caps.has_real_data}"
    )
    if not caps.has_real_data:
        typer.secho("  WARNING: this provider carries SIMULATED data only.", fg=typer.colors.YELLOW)

    typer.secho(f'\nfetching field at ({ra}, {dec}) r={field_radius}"', bold=True)
    try:
        field = source.fetch_cone(ra, dec, field_radius)
    except Exception as exc:
        typer.secho(f"  fetch failed: {type(exc).__name__}: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc
    typer.echo(f"  {len(field):,} objects")
    if field.empty:
        typer.secho("  nothing to search.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=0)

    # Rebuild activity intervals before the nDiaSources cut: a cone returns one
    # row per object, with the detection count and the interval collapsed, so
    # cutting first would discard objects that have long histories.
    if not caps.intervals_complete:
        rebuild = getattr(source, "rebuild_intervals", None)
        if rebuild is not None:
            typer.echo("  rebuilding activity intervals from source histories...")
            field = rebuild(field)
            spans = (field["lastDiaSourceMjdTai"] - field["firstDiaSourceMjdTai"]).astype(float)
            typer.echo(
                f"  {int((spans > 0).sum()):,} objects now have a real interval "
                f"(max span {spans.max():.1f} d)"
            )

    floor = min_detections if min_detections is not None else cfg.sherlock_filter.n_dia_sources_min
    candidates = field[field["nDiaSources"] >= floor]
    typer.echo(f"  {len(candidates):,} candidates with nDiaSources >= {floor}")
    if candidates.empty:
        typer.secho(
            f"  No object in this field has >= {floor} detections. Lower it with "
            f"--min-detections 1 to inspect, but note a single detection cannot "
            f"give an activity interval.",
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(code=0)

    # The pool is the full field, not the filtered candidates: a companion
    # need not pass the candidate cuts.
    pairs = stage3_pairs.find_pairs(candidates, field, config=cfg, backend="local")
    typer.secho(f"\npairs found: {len(pairs):,}", bold=True)
    if pairs.empty:
        raise typer.Exit(code=0)

    typer.echo(
        pairs[["object_id_1", "object_id_2", "separation_arcsec", "time_gap_days"]]
        .head(15)
        .to_string(index=False)
    )
    destination = out or (cfg.paths.candidates / f"pairs_{source.name}_{ra:.3f}_{dec:+.3f}.parquet")
    destination.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(destination, index=False)
    typer.secho(f"\nsaved -> {destination}", fg=typer.colors.GREEN)


def _mjd(t: Any) -> float:
    from astropy.time import Time

    return float(Time(t).mjd)


def _print_parta(summary: dict[str, Any]) -> None:
    """The steps of Part A (``lenssn.parta``), one line each."""
    if summary.get("a00_note"):
        typer.secho(f"  A00: {summary['a00_note']}", fg=typer.colors.YELLOW)
    else:
        typer.echo(
            f"  A00: {summary['a00_objects']:,} objects with an alert in the window "
            f"(Pitt-Google, {summary.get('a00_seconds')} s)"
        )
    typer.echo(
        f"  A0:  {summary['a0_objects']:,} objects ({summary['made_with']}); "
        f"{summary['a0_with_sherlock_row']:,} with a Sherlock row; "
        f"{summary['lasair_calls']} Lasair calls"
    )
    if summary.get("first_alert_before_window"):
        typer.echo(
            f"       {summary['first_alert_before_window']:,} removed: first alert before "
            "T1 - L (Lasair's first detection left it out)"
        )
    count = summary.get("count") or {}
    if count:
        typer.echo(
            f"  count: {count.get('rule')} by {count.get('broker')}, {count.get('seconds')} s"
            + (f", {count['bigquery_gib']} GiB" if count.get("bigquery_gib") else "")
            + (f" ({count['note']})" if count.get("note") else "")
        )
    for step in summary.get("removed_by_filter", []):
        typer.echo(f"    removed by {step['filter']:22s} {step['removed']:>9,}")
    typer.echo(
        f"  Set A: {summary['seta_objects']:,} objects "
        f"({summary['kept_without_sherlock_row']:,} without a Sherlock row), "
        f"{summary['seconds']} s"
    )


@app.command("build-seta")
def build_seta(
    config: ConfigOption = None,
    days: Annotated[
        float | None,
        typer.Option(
            "--days", help="Window length. Default: sherlock_filter.first_detection_within_days."
        ),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output file. Default: data/candidates/seta_<date>.parquet"),
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="parquet | csv")] = "parquet",
    count_from: Annotated[
        str | None,
        typer.Option(
            "--count-from",
            help="pittgoogle | lasair | alerce: whose detection count the 'at least N "
            "detections' cut uses. Default: sherlock_filter.detection_count_from.",
        ),
    ] = None,
    force: ForceOption = False,
) -> None:
    """Part A: fetch Set A from Lasair and write it to a dated file.

    The window bounds the first detection: an object is kept only if it was
    first seen inside it. The window ends at the time of the run, so a
    scheduled run needs no arguments.
    """
    from datetime import UTC, date, datetime, timedelta

    from lenssn.alert_counts import TAI_MINUS_UTC_S
    from lenssn.logging_utils import stage_run
    from lenssn.sources.lasair_rest import LasairRestSource

    cfg = _load(config)
    source = LasairRestSource(cfg)
    count_from = count_from or cfg.sherlock_filter.detection_count_from
    if count_from not in {"pittgoogle", "lasair", "alerce"}:
        typer.secho("--count-from must be pittgoogle, lasair or alerce", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    end_utc = datetime.now(UTC)
    start_utc = end_utc - timedelta(
        days=days if days is not None else cfg.sherlock_filter.first_detection_within_days
    )
    # Lasair's times are TAI.
    start_mjd, end_mjd = (_mjd(t) + TAI_MINUS_UTC_S / 86400.0 for t in (start_utc, end_utc))

    today = date.today().isoformat()
    suffix = "csv" if fmt == "csv" else "parquet"
    destination = out or (cfg.paths.candidates / f"seta_{today}.{suffix}")
    if destination.is_file() and not force:
        typer.secho(f"{destination} already exists; --force to overwrite.", fg=typer.colors.GREEN)
        raise typer.Exit(code=0)

    typer.secho("Set A window (bounds FIRST detection)", bold=True)
    typer.echo(
        f"  {start_utc:%Y-%m-%d %H:%M} .. {end_utc:%Y-%m-%d %H:%M} UTC  "
        f"(MJD TAI {start_mjd:.4f} .. {end_mjd:.4f}, {end_mjd - start_mjd:g} d)"
    )

    with stage_run("build-seta", run_log=cfg.logging.run_log, night=today) as record:
        if count_from == "pittgoogle":
            from lenssn.parta import build_seta as parta_build

            frame, summary = parta_build(cfg, start_utc, end_utc)
            _print_parta(summary)
            record.api_calls = summary["lasair_calls"]
        elif count_from == "alerce":
            from lenssn.sources.recount import fetch_candidates_recounted

            frame, recount = fetch_candidates_recounted(
                cfg, start_mjd=start_mjd, end_mjd=end_mjd, source=source
            )
            typer.echo("  detections counted by ALeRCE where Lasair's count is below the cut:")
            for key, value in recount.items():
                typer.echo(f"    {key:28s} {value}")
        else:
            frame = source.fetch_candidates(start_mjd=start_mjd, end_mjd=end_mjd)
        if count_from != "pittgoogle":
            record.api_calls = source.calls_used
            typer.echo(f"  {len(frame):,} objects in {source.calls_used} API call(s)")
        record.rows_out = len(frame)

    if frame.empty:
        typer.secho("  empty Set A -- nothing written.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=0)

    if "sherlock_classification" in frame.columns:
        counts = frame["sherlock_classification"].value_counts(dropna=False)
        typer.echo("  " + ", ".join(f"{k}={v:,}" for k, v in counts.items()))

    destination.parent.mkdir(parents=True, exist_ok=True)
    if suffix == "csv":
        frame.to_csv(destination, index=False)
    else:
        frame.to_parquet(destination, index=False)
    typer.secho(f"wrote {destination}", fg=typer.colors.GREEN)


@app.command("build-setb")
def build_setb(
    seta: Annotated[
        Path | None,
        typer.Option("--seta", help="Set A parquet/csv. Default: newest data/candidates/seta_*."),
    ] = None,
    backend: Annotated[
        str | None,
        typer.Option(
            "--backend",
            help="pittgoogle | alerce | babamul | fink | fink_xmatch. "
            "Default: partb.backend in config.",
        ),
    ] = None,
    night: NightOption = None,
    spatial_method: Annotated[
        str | None,
        typer.Option(
            "--spatial-method",
            help="object = Method 1 (representative positions); alert = Method 2 "
            "(any alert vs any alert). Default: associate.spatial_method.",
        ),
    ] = None,
    strategy: Annotated[
        str | None,
        typer.Option(
            "--strategy",
            help="Pitt-Google route only: pairs | cone | pixels. "
            "Default: partb.pittgoogle.strategy.",
        ),
    ] = None,
    delivery: Annotated[
        Path | None,
        typer.Option(
            "--delivery",
            help="fink_xmatch route only: the directory finkctl transfer wrote.",
        ),
    ] = None,
    download: Annotated[
        bool, typer.Option("--download/--no-download", help="Also pull photometry + cutouts.")
    ] = False,
    max_cutouts: Annotated[
        int | None, typer.Option("--max-cutouts", help="Cap cutout downloads (try a slice first).")
    ] = None,
    force: ForceOption = False,
    config: ConfigOption = None,
) -> None:
    """Part B: Set A -> Set B, via the chosen backend.

    Independent implementations, selected by --backend or partb.backend:

      pittgoogle   one bulk SQL query, metered
      alerce       position searches, no account
      babamul      position searches, needs a token
      fink         one cone search per Set A object, free
      fink_xmatch  reads a Fink crossmatch delivery (see fink-catalogue)

    All return identical columns, so nothing downstream depends on which ran.
    """
    from datetime import date

    from lenssn import associate, bulk, checkpoint, partb
    from lenssn.logging_utils import stage_run

    cfg = _load(config)
    night_str = night or date.today().isoformat()
    stage_root = cfg.paths.candidates / "setb"
    part_dir = checkpoint.partition_dir(stage_root, night_str)

    if checkpoint.should_skip(part_dir, force=force):
        marker = checkpoint.read_marker(part_dir)
        typer.secho(
            f"{night_str} already complete ({marker.get('rows')} rows).", fg=typer.colors.GREEN
        )
        typer.echo("  re-run with --force to rebuild")
        raise typer.Exit(code=0)

    # -- Set A ------------------------------------------------------------
    if seta is None:
        found = sorted(cfg.paths.candidates.glob("seta_*.parquet"))
        if not found:
            typer.secho(
                "No Set A found. Run `lenssn build-seta` first, or pass --seta.",
                fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)
        seta = found[-1]
    set_a = pd.read_csv(seta) if seta.suffix == ".csv" else pd.read_parquet(seta)
    typer.secho(f"Set A  {seta.name}", bold=True)
    typer.echo(f"  {len(set_a):,} objects")

    # -- backend ----------------------------------------------------------
    if spatial_method is not None:
        if spatial_method not in associate.SPATIAL_METHODS:
            typer.secho(
                f"--spatial-method must be one of {associate.SPATIAL_METHODS}", fg=typer.colors.RED
            )
            raise typer.Exit(code=1)
        cfg = cfg.model_copy(
            update={
                "associate": cfg.associate.model_copy(update={"spatial_method": spatial_method})
            }
        )
    try:
        chosen = partb.get_backend(backend, config=cfg)
    except partb.PartBError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    typer.secho(f"\nPart B backend: {chosen.name}", bold=True)
    for key, value in chosen.describe(cfg).items():
        if key != "backend":
            typer.echo(f"  {key:20s} {value}")
    typer.echo(
        f"  {'criteria':20s} method {cfg.associate.spatial_method}, "
        f'{cfg.pair_search.radius_arcsec:g}", gap <= {cfg.pair_search.time_gap_days_max:g} d'
    )

    extra: dict[str, Any] = {}
    if delivery is not None:
        if chosen.name != "fink_xmatch":
            typer.secho("--delivery applies to the fink_xmatch route only.", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        extra["delivery"] = delivery
    if strategy is not None:
        if chosen.name != "pittgoogle":
            typer.secho("--strategy applies to the Pitt-Google route only.", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        extra["strategy"] = strategy

    with stage_run("build-setb", run_log=cfg.logging.run_log, night=night_str) as record:
        record.rows_in = len(set_a)
        try:
            result = chosen.run(set_a, config=cfg, progress=True, **extra)
        except partb.PartBError as exc:
            typer.secho(f"\n{type(exc).__name__}: {exc}", fg=typer.colors.RED)
            raise typer.Exit(code=1) from exc
        frame, search_stats = result.setb, result.stats

        typer.secho("\nsearch", bold=True)
        for key, value in search_stats.items():
            typer.echo(f"  {key:28s} {value}")

        record.rows_out = len(frame)
        stats = associate.setb_summary(frame)
        typer.secho("\nSet B = X + Y  (one row per object)", bold=True)
        for stat_name, stat_value in stats.items():
            typer.echo(f"  {stat_name:26s} {stat_value}")

        checkpoint.write_night(
            frame, stage_root, night_str, force=force, backend=chosen.name, **stats
        )
        # The two other views of the same result, beside the per-object table.
        result.pairs.to_parquet(part_dir / "pairs.parquet", index=False)
        result.groups.to_parquet(part_dir / "groups.parquet", index=False)
        typer.secho(
            f"\nwrote {checkpoint.partition_dir(stage_root, night_str)}  "
            f"(part-*.parquet = Set B, plus pairs.parquet and groups.parquet)",
            fg=typer.colors.GREEN,
        )

        if download:
            out_dir = cfg.paths.raw / f"setb_night={night_str}"
            typer.secho(f"\ndownloading the full product into {out_dir}", bold=True)
            full_stats = bulk.download_full_alerts(
                frame, config=cfg, out_dir=out_dir, max_objects=max_cutouts, force=force
            )
            typer.echo(f"  {full_stats}")


@app.command("fetch-data")
def fetch_data(
    night: NightOption = None,
    setb: Annotated[
        Path | None,
        typer.Option("--setb", help="A Set B parquet. Default: the night's checkpoint."),
    ] = None,
    product: Annotated[
        str,
        typer.Option(
            "--product",
            help="lightcurves | full (light curves + records + stamps) | forced "
            "(forced photometry, from ALeRCE)",
        ),
    ] = "full",
    route: Annotated[
        str | None,
        typer.Option(
            "--route",
            help="Where the data comes from: pittgoogle | fink | alerce | babamul. For "
            "--product full this is the STAMP route (lasair | ampel | babamul | alerce | "
            "fink | pittgoogle); the detection list follows --lightcurve-route.",
        ),
    ] = None,
    lightcurve_route: Annotated[
        str | None,
        typer.Option(
            "--lightcurve-route",
            help="--product full only: which broker supplies the detection list. "
            "Default: partc.lightcurve_route (pittgoogle, the more complete list).",
        ),
    ] = None,
    max_objects: Annotated[
        int | None, typer.Option("--max-objects", help="First N Set B objects only (a trial).")
    ] = None,
    epochs: Annotated[
        str | None,
        typer.Option("--epochs", help="all, or an integer: first N detections per object."),
    ] = None,
    force: ForceOption = False,
    config: ConfigOption = None,
) -> None:
    """Part C: the data for every Set B object -- light curves, or everything.

      lightcurves   one row per detection: time, band, fluxes, errors, position
      full          the above + every field of every detection + the postage-stamp
                    series (science/template/difference per detection)
      forced        forced photometry, one row per measurement (ALeRCE only)

    Light curves: Pitt-Google, Fink, ALeRCE or Babamul. Stamps: Lasair (default),
    AMPEL, Babamul, ALeRCE, Fink or Pitt-Google. See config partc:.
    """
    from datetime import date

    from lenssn import bulk, checkpoint
    from lenssn.logging_utils import stage_run

    cfg = _load(config)
    if product not in bulk.PRODUCTS:
        typer.secho(f"--product must be one of {bulk.PRODUCTS}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    allowed = bulk.STAMP_ROUTES if product == "full" else bulk.ROUTES
    if route is not None and route not in allowed:
        typer.secho(f"--route must be one of {allowed} for {product}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    night_str = night or date.today().isoformat()
    if setb is None:
        part_dir = checkpoint.partition_dir(cfg.paths.candidates / "setb", night_str)
        if not checkpoint.is_complete(part_dir):
            typer.secho(f"no completed Set B for {night_str} at {part_dir}", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        frame = checkpoint.read_night(cfg.paths.candidates / "setb", night_str)
    else:
        frame = pd.read_parquet(setb)
    epochs_value: int | str | None = None
    if epochs is not None:
        epochs_value = "all" if epochs == "all" else int(epochs)

    out_dir = cfg.paths.raw / f"setb_night={night_str}"
    typer.secho(
        f"Set B: {len(frame):,} objects -> {product} via {route or 'config'} into {out_dir}",
        bold=True,
    )
    with stage_run(f"fetch-data:{product}", run_log=cfg.logging.run_log, night=night_str) as record:
        record.rows_in = len(frame)
        if product == "lightcurves":
            path = bulk.download_lightcurves(
                frame, config=cfg, out_dir=out_dir, route=route, force=force
            )
            n = len(pd.read_parquet(path))
            record.rows_out = n
            typer.secho(f"wrote {path}  ({n:,} detections)", fg=typer.colors.GREEN)
        elif product == "forced":
            path = bulk.download_forced_photometry(frame, config=cfg, out_dir=out_dir, force=force)
            n = len(pd.read_parquet(path))
            record.rows_out = n
            typer.secho(f"wrote {path}  ({n:,} forced measurements)", fg=typer.colors.GREEN)
        else:
            try:
                stats = bulk.download_full_alerts(
                    frame,
                    config=cfg,
                    out_dir=out_dir,
                    route=route,
                    lightcurve_route=lightcurve_route,
                    max_objects=max_objects,
                    epochs_per_object=epochs_value,
                    force=force,
                )
            except PermissionError as exc:  # the message names the missing role
                typer.secho(f"\n{exc}", fg=typer.colors.RED)
                raise typer.Exit(code=1) from exc
            record.rows_out = int(stats.get("detections", 0))
            for key, value in stats.items():
                typer.echo(f"  {key:20s} {value}")
            typer.secho(f"wrote {out_dir}", fg=typer.colors.GREEN)


@app.command("annotate-setb")
def annotate_setb(
    night: NightOption = None,
    force: ForceOption = False,
    config: ConfigOption = None,
) -> None:
    """Add ANTARES's view of every Set B object: catalogue matches, tags, grouping.

    Writes antares.parquet beside Set B (one row per object ANTARES holds)
    and reports how many Set B pairs ANTARES groups into one of its own
    objects. No account needed. Set B itself is not changed.
    """
    from datetime import date

    from lenssn import checkpoint
    from lenssn.antares import AntaresClient, pairs_sharing_a_locus

    cfg = _load(config)
    night_str = night or date.today().isoformat()
    part_dir = checkpoint.partition_dir(cfg.paths.candidates / "setb", night_str)
    if not checkpoint.is_complete(part_dir):
        typer.secho(f"no completed Set B for {night_str} at {part_dir}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    destination = part_dir / "antares.parquet"
    if destination.is_file() and not force:
        typer.secho(f"{destination} already exists; --force to refetch.", fg=typer.colors.GREEN)
        raise typer.Exit(code=0)
    frame = checkpoint.read_night(cfg.paths.candidates / "setb", night_str)
    client = AntaresClient(cfg)
    annotation = client.annotate([int(i) for i in frame["diaObjectId"]], progress=True)
    annotation.to_parquet(destination, index=False)
    typer.echo(
        f"  {len(annotation):,} of {len(frame):,} Set B objects found at ANTARES "
        f"in {client.requests_sent} request(s)"
    )
    with_catalogue = int((annotation["antares_catalogs"] != "").sum())
    typer.echo(f"  {with_catalogue:,} have at least one catalogue match there")
    pairs_path = part_dir / "pairs.parquet"
    if pairs_path.is_file():
        pairs = pd.read_parquet(pairs_path)
        same = pairs_sharing_a_locus(pairs, annotation)
        typer.echo(
            f"  {int(same.sum()):,} of {len(pairs):,} pairs lie in one ANTARES object"
            + (
                f" (largest separation {pairs.loc[same, 'separation_arcsec'].max():.2f} arcsec)"
                if same.any()
                else ""
            )
        )
    typer.secho(f"wrote {destination}", fg=typer.colors.GREEN)


@app.command("count-alerts")
def count_alerts(
    t1: Annotated[
        str, typer.Option("--from", help="Start, UTC: YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS.")
    ],
    t2: Annotated[
        str,
        typer.Option(
            "--to", help="End, UTC. A bare date includes that whole day: --to 2026-01-31."
        ),
    ],
    broker: Annotated[
        list[str] | None,
        typer.Option("--broker", help="pittgoogle, fink, lasair; repeat to choose. Default: all."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Directory for the tables. Default: data/counts/<from>_<to>/"),
    ] = None,
    config: ConfigOption = None,
) -> None:
    """Count the alerts LSST sent between two times, per broker.

    Each broker is asked separately and reported separately; one failing does
    not stop the others. Lasair counts objects, by Sherlock class; it keeps no
    per-alert table. Fink answers in whole UTC nights only.
    """
    from datetime import timedelta

    from lenssn import alert_counts

    one_day = timedelta(days=1)
    cfg = _load(config)
    try:
        start, end = alert_counts.parse_window(t1, t2, max_days=cfg.alert_counts.max_window_days)
        results = alert_counts.count_all(cfg, start, end, broker or list(alert_counts.BROKERS))
    except alert_counts.AlertCountError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    def stamp(moment: Any) -> str:
        return str(moment.strftime("%Y-%m-%dT%H%M%S").replace("T000000", ""))

    # A window ending at midnight is named by its last whole day, as typed.
    last = stamp(end) if stamp(end) != end.strftime("%Y-%m-%d") else str(end.date() - one_day)
    destination = out or (cfg.paths.data_root / "counts" / f"{stamp(start)}_{last}")
    destination.mkdir(parents=True, exist_ok=True)

    typer.secho(f"Alerts from {start:%Y-%m-%d %H:%M:%S} to {end:%Y-%m-%d %H:%M:%S} UTC", bold=True)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        for result in results:
            typer.echo("")
            typer.secho(f"{result.broker}  ({result.cost})", bold=True)
            typer.echo(f"  {result.note}")
            if not result.ok:
                typer.secho(f"  FAILED: {result.error}", fg=typer.colors.RED)
            if not result.per_day.empty:
                typer.echo(result.per_day.to_string(index=False))
                path = destination / f"{result.broker}.csv"
                result.per_day.to_csv(path, index=False)
    typer.echo("")
    typer.secho(f"tables written to {destination}", fg=typer.colors.GREEN)
    if not all(r.ok for r in results):
        raise typer.Exit(code=1)


@app.command("fink-catalogue")
def fink_catalogue(
    seta: Annotated[
        Path | None,
        typer.Option("--seta", help="Set A parquet. Default: newest data/candidates/seta_*."),
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Where to write the catalogue to upload.")
    ] = None,
    config: ConfigOption = None,
) -> None:
    """Part B, Fink crossmatch: write the catalogue to upload, and the steps to follow.

    Fink's crossmatch takes one uploaded catalogue instead of one request per
    object. The job is submitted through Fink's web form (there is no API for
    it), so this command prepares the file and prints what to enter.
    """
    from lenssn.partb.fink_xmatch import write_catalogue

    cfg = _load(config)
    if seta is None:
        found = sorted(cfg.paths.candidates.glob("seta_*.parquet"))
        if not found:
            typer.secho("No Set A found. Run `lenssn build-seta` first.", fg=typer.colors.RED)
            raise typer.Exit(code=1)
        seta = found[-1]
    set_a = pd.read_parquet(seta)
    destination = out or (cfg.paths.candidates / f"fink_xmatch_catalogue_{seta.stem}.csv")
    plan = write_catalogue(set_a, destination, config=cfg)

    typer.secho(f"Set A: {len(set_a):,} objects from {seta.name}", bold=True)
    typer.secho(f"\nwrote {plan['catalogue']}  ({plan['rows']:,} rows)", fg=typer.colors.GREEN)
    typer.secho("\nNow, by hand:", bold=True)
    typer.echo(f"  1. open   {plan['submit_at']}")
    typer.echo(f"  2. upload {plan['catalogue']}")
    typer.echo(f"  3. set the crossmatch radius to {plan['radius_arcsec']:g} arcsec")
    typer.echo(
        f"  4. request MJD {plan['mjd_range_to_request'][0]} .. {plan['mjd_range_to_request'][1]}"
    )
    typer.echo("  5. select these fields:")
    for field in plan["fields_to_select"]:
        typer.echo(f"       - {field}")
    typer.secho(f"  6. apply NO Fink filter -- {plan['filters_to_select']}", fg=typer.colors.YELLOW)
    typer.echo(f"  7. {plan['then']}")
    typer.echo(
        "\n  then:  lenssn build-setb --backend fink_xmatch --delivery <dir> --spatial-method alert"
    )
    typer.secho(f"\n  ({plan['note']})", fg=typer.colors.YELLOW)


@app.command("partb-check")
def partb_check(config: ConfigOption = None) -> None:
    """Compare the Part B backends: coverage, access pattern, cost."""
    from lenssn import partb

    cfg = _load(config)
    typer.secho(f"configured backend: {cfg.partb.backend}", bold=True)
    typer.echo()
    for described in partb.describe_all(cfg):
        name = described.pop("backend")
        marker = "  <- configured" if name == cfg.partb.backend else ""
        typer.secho(f"  {name}{marker}", bold=True, fg=typer.colors.GREEN)
        for key, value in described.items():
            typer.echo(f"       {key:20s} {value}")
        typer.echo()


@app.command("init-dirs")
def init_dirs(config: ConfigOption = None) -> None:
    """Create the data/ directory tree."""
    cfg = _load(config)
    cfg.paths.mkdirs()
    typer.secho(f"created data tree under {cfg.paths.data_root}", fg=typer.colors.GREEN)


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


@app.command("discover-schema")
def discover_schema(
    config: ConfigOption = None,
    write_back: Annotated[
        bool,
        typer.Option(
            "--write-back/--no-write-back", help="Record resolved names in pipeline.yaml."
        ),
    ] = True,
) -> None:
    """Resolve the BigQuery table name and dump the nested schema."""
    from lenssn import discovery

    cfg = _load(config)
    try:
        report = discovery.discover_bigquery(cfg, write_back=write_back)
    except RuntimeError as exc:  # missing credentials, reported not raised
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc
    except Exception as exc:  # report a GCP error as one line
        typer.secho(f"{type(exc).__name__}: {str(exc).splitlines()[0]}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    typer.secho(f"alert tables surveyed in {report.source_project}", bold=True)
    for row in report.survey:
        marker = "->" if row["full_id"] == report.resolved_table else "  "
        rows = f"{row['num_rows']:,}" if row["num_rows"] is not None else "?"
        size = f"{(row['num_bytes'] or 0) / 2**30:.3f} GiB"
        clustered = "healpix9" if "healpix9" in row["clustering"] else "-"
        typer.echo(
            f"   {marker} {row['dataset']}.{row['table']:<14} {rows:>12} rows  "
            f"{size:>10}  part={row['partition_field'] or '-'}  clust={clustered}"
        )

    if report.resolved_table is None:
        typer.secho("No alert table resolved.", fg=typer.colors.RED)
        for warning in report.warnings:
            typer.secho(f"  ! {warning}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    typer.secho("resolved", bold=True)
    typer.echo(f"  table            {report.resolved_table}")
    typer.echo(f"  location         {report.location}")
    typer.echo(f"  rows             {report.num_rows:,}" if report.num_rows else "  rows  unknown")
    typer.echo(
        f"  size             {(report.num_bytes or 0) / 1e12:.2f} TB"
        if report.num_bytes
        else "  size  unknown"
    )
    typer.echo(f"  partitioned on   {report.partition_column} ({report.partition_type})")
    typer.echo(f"  clustered on     {', '.join(report.clustering_columns) or '(none)'}")
    typer.echo(f"  schema dumped    {cfg.paths.docs / 'bq_schema.json'}")
    typer.echo(f"  field paths      {cfg.paths.docs / 'bq_schema_paths.txt'}")

    for warning in report.warnings:
        typer.secho(f"  ! {warning}", fg=typer.colors.YELLOW)


@app.command("discover-topics")
def discover_topics(
    config: ConfigOption = None,
    sample: Annotated[
        bool, typer.Option("--sample/--no-sample", help="Also decode one message (needs a token).")
    ] = True,
    write_back: Annotated[
        bool,
        typer.Option("--write-back/--no-write-back", help="Record the survey check in docs/."),
    ] = True,
    show_topics: Annotated[
        int, typer.Option("--show-topics", help="How many topic names to print.")
    ] = 0,
) -> None:
    """Verify the Lasair broker's survey and list its topics."""
    from lenssn import discovery

    cfg = _load(config)
    report = discovery.discover_lasair(cfg, write_back=write_back, sample=sample)

    typer.secho(f"broker dialled     {report['broker']}", bold=True)
    typer.echo(f"  advertises itself as {', '.join(report['advertised_brokers'])}")

    survey = report["survey"]
    colour = {"lsst": typer.colors.GREEN, "ztf": typer.colors.RED}.get(survey, typer.colors.YELLOW)
    typer.secho(f"  survey             {survey.upper()}", fg=colour, bold=True)
    typer.echo(f"  topics             {report['n_topics']}")

    if report["configured_topic"]:
        mark = "present" if report["topic_exists"] else "ABSENT"
        typer.echo(f"  configured topic   {report['configured_topic']} ({mark})")

    if show_topics:
        typer.secho(f"  first {show_topics} topics:", bold=True)
        for topic in report["topics"][:show_topics]:
            typer.echo(f"    {topic}")

    if report["sample_fields"]:
        typer.secho("  top-level fields in one message:", bold=True)
        for name in report["sample_fields"]:
            typer.echo(f"    {name}")
    if report["sherlock_fields"]:
        typer.secho("  Sherlock fields (confirmed, not assumed):", bold=True)
        for name in report["sherlock_fields"]:
            typer.echo(f"    {name}")

    for warning in report["warnings"]:
        typer.secho(f"  ! {warning}", fg=typer.colors.YELLOW)
    for error in report["errors"]:
        typer.secho(f"  ERROR {error}", fg=typer.colors.RED, bold=True)
    if report["errors"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":  # pragma: no cover
    app()
