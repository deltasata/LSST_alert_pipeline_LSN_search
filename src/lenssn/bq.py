"""BigQuery access and the cost guard that every query passes through.

BigQuery bills on bytes scanned, not bytes returned. :func:`run_query` checks the
monthly budget, applies static rules (no ``SELECT *``, partition filter required),
estimates the scan with a free dry run, refuses a query over the per-query ceiling
or the monthly budget, records every outcome in a ledger, and only then executes.

No other module issues queries or constructs a client; a test enforces this.
Sizes are binary: 1 GB in the configuration means 1 GiB = 2^30 bytes.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lenssn.config import PipelineConfig, Secrets, get_secrets
from lenssn.logging_utils import get_logger

if TYPE_CHECKING:  # pragma: no cover - import only for type checking
    import pandas as pd

logger = get_logger("bq")

GIB = 1024**3
TIB = 1024**4

# Matches `SELECT *` and `SELECT t.*`, but not `SELECT COUNT(*)`.
_SELECT_STAR_RE = re.compile(r"\bSELECT\s+(?:[A-Za-z_]\w*\s*\.\s*)?\*", re.IGNORECASE)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


class CostGuardError(RuntimeError):
    """A query was refused on cost grounds."""


class BudgetExceededError(CostGuardError):
    """The monthly ledger total is spent; no further queries will run."""


class QueryRuleError(CostGuardError):
    """The query violates a static rule (``SELECT *``, no partition filter)."""


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------


def get_client(config: PipelineConfig, *, secrets: Secrets | None = None) -> Any:
    """Return a ``bigquery.Client``; the only place one is constructed.

    Free metadata calls (``list_datasets``, ``get_table``) may use the client
    directly. The data lives in Pitt-Google's public project; jobs are billed
    to the project named by ``GCP_PROJECT_ID``.
    """
    from google.cloud import bigquery

    sec = secrets if secrets is not None else get_secrets()
    project = sec.require_gcp_project()

    if sec.google_application_credentials is not None:
        from google.oauth2 import service_account

        credentials = service_account.Credentials.from_service_account_file(
            str(sec.require_credentials())
        )
        return bigquery.Client(
            project=project, credentials=credentials, location=config.bigquery.location
        )

    # Fall back to Application Default Credentials.
    return bigquery.Client(project=project, location=config.bigquery.location)


# ---------------------------------------------------------------------------
# static query rules
# ---------------------------------------------------------------------------


def strip_sql_comments(sql: str) -> str:
    """Remove ``--`` and ``/* */`` comments so the static rules see only the query."""
    return _BLOCK_COMMENT_RE.sub(" ", _LINE_COMMENT_RE.sub(" ", sql))


def validate_sql(
    sql: str,
    *,
    config: PipelineConfig,
    require_partition_filter: bool = True,
) -> None:
    """Raise :class:`QueryRuleError` on ``SELECT *`` or a missing partition filter."""
    body = strip_sql_comments(sql)

    if _SELECT_STAR_RE.search(body):
        raise QueryRuleError(
            "SELECT * is forbidden. BigQuery is columnar, so naming "
            "two columns instead of all of them is roughly a 100x cost "
            "reduction. Name the columns you need."
        )

    if require_partition_filter:
        partition_column = config.bigquery.partition_column
        if partition_column.lower() not in body.lower():
            raise QueryRuleError(
                f"query does not reference the partition column "
                f"{partition_column!r} (every query must filter on it). "
                f"Without a partition filter this scans the whole archive.\n"
                f"If this really is a partition-free query, pass "
                f"require_partition_filter=False deliberately."
            )


# ---------------------------------------------------------------------------
# ledger
# ---------------------------------------------------------------------------


def _month_key(when: datetime | None = None) -> str:
    return (when or datetime.now(UTC)).strftime("%Y-%m")


def _sql_fingerprint(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()[:16]


def append_ledger(config: PipelineConfig, entry: dict[str, Any]) -> None:
    """Append one JSON line to the usage ledger."""
    path = Path(config.bigquery.cost_guard.ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def read_ledger(config: PipelineConfig) -> list[dict[str, Any]]:
    """Return every ledger entry; a malformed line is skipped with a warning."""
    path = Path(config.bigquery.cost_guard.ledger_path)
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("skipping malformed ledger line %d in %s", number, path)
    return entries


def daily_bytes_used(config: PipelineConfig, *, day: str | None = None) -> int:
    """Bytes scanned on one UTC day (``YYYY-MM-DD``); only ``executed`` entries count."""
    target = day or datetime.now(UTC).date().isoformat()
    total = 0
    for entry in read_ledger(config):
        if entry.get("status") != "executed" or not str(entry.get("ts_utc", "")).startswith(target):
            continue
        total += int(entry.get("bytes_billed") or entry.get("bytes_estimated") or 0)
    return total


def monthly_bytes_used(config: PipelineConfig, *, month: str | None = None) -> int:
    """Bytes scanned this month; only ``executed`` entries count."""
    target = month or _month_key()
    total = 0
    for entry in read_ledger(config):
        if entry.get("status") != "executed" or entry.get("month") != target:
            continue
        total += int(entry.get("bytes_billed") or entry.get("bytes_estimated") or 0)
    return total


def ledger_summary(config: PipelineConfig, *, month: str | None = None) -> dict[str, Any]:
    """Usage totals for one month: queries, bytes, estimated cost, remaining budget."""
    target = month or _month_key()
    entries = [e for e in read_ledger(config) if e.get("month") == target]
    used = monthly_bytes_used(config, month=target)
    budget = config.bigquery.cost_guard.monthly_budget_gb * GIB
    return {
        "month": target,
        "queries_executed": sum(1 for e in entries if e.get("status") == "executed"),
        "queries_refused": sum(1 for e in entries if e.get("status") == "refused"),
        "bytes_scanned": used,
        "gib_scanned": round(used / GIB, 4),
        "usd_estimated": round(used / TIB * config.bigquery.cost_guard.usd_per_tib, 4),
        "budget_gib": config.bigquery.cost_guard.monthly_budget_gb,
        "budget_remaining_gib": round(max(0.0, budget - used) / GIB, 4),
        "budget_fraction_used": round(used / budget, 6) if budget else None,
    }


# ---------------------------------------------------------------------------
# query parameters
# ---------------------------------------------------------------------------


def _scalar_type(value: Any) -> str:
    if isinstance(value, bool):
        return "BOOL"
    if isinstance(value, int):
        return "INT64"
    if isinstance(value, float):
        return "FLOAT64"
    if isinstance(value, datetime):
        return "TIMESTAMP"
    return "STRING"


def to_query_parameters(params: dict[str, Any]) -> list[Any]:
    """Build typed BigQuery parameters; a list, tuple or set becomes an array."""
    from google.cloud import bigquery

    built: list[Any] = []
    for name, value in params.items():
        if isinstance(value, (list, tuple, set)):
            items = list(value)
            if not items:
                raise ValueError(
                    f"array parameter {name!r} is empty; an IN UNNEST over nothing "
                    f"matches nothing and still scans the partition"
                )
            built.append(bigquery.ArrayQueryParameter(name, _scalar_type(items[0]), items))
        else:
            built.append(bigquery.ScalarQueryParameter(name, _scalar_type(value), value))
    return built


# ---------------------------------------------------------------------------
# the guard
# ---------------------------------------------------------------------------


#: Set once the Storage Read API has been shown to be unavailable, so the
#: fallback warning is emitted once per process rather than once per query.
_STORAGE_API_DENIED = False


def _download(job: Any, config: PipelineConfig) -> pd.DataFrame:
    """Download a finished job as a DataFrame, preferring the Storage Read API.

    The Storage Read API needs ``roles/bigquery.readSessionUser`` on the billing
    project. Without it the slower REST download is used: the scan is already
    billed when the download starts, so failing here would waste it.

    Takes the job, not the row iterator: a failed Storage Read attempt leaves
    the iterator partially consumed, and only a fresh ``job.result()`` can be
    retried.
    """
    global _STORAGE_API_DENIED

    if not config.bigquery.use_storage_read_api or _STORAGE_API_DENIED:
        return job.result().to_dataframe(create_bqstorage_client=False)

    from google.api_core import exceptions as gexc

    try:
        return job.result().to_dataframe(create_bqstorage_client=True)
    except (gexc.PermissionDenied, gexc.Forbidden) as exc:
        _STORAGE_API_DENIED = True
        logger.warning(
            "Storage Read API unavailable (%s); falling back to the slower REST "
            "download for this and later queries. To enable it, grant "
            "roles/bigquery.readSessionUser to the service account on your own "
            "project, or set bigquery.use_storage_read_api: false to silence this.",
            type(exc).__name__,
        )
        return job.result().to_dataframe(create_bqstorage_client=False)


def estimate_bytes(
    sql: str,
    *,
    config: PipelineConfig,
    params: dict[str, Any] | None = None,
    client: Any | None = None,
) -> int:
    """Bytes this query would scan, via a dry-run job. Free to call."""
    from google.cloud import bigquery

    job_config = bigquery.QueryJobConfig(
        dry_run=True,
        use_query_cache=False,
        query_parameters=to_query_parameters(params) if params else [],
    )
    active = client if client is not None else get_client(config)
    job = active.query(sql, job_config=job_config)
    return int(job.total_bytes_processed or 0)


def run_query(
    sql: str,
    *,
    config: PipelineConfig,
    max_gb_scanned: float | None = None,
    params: dict[str, Any] | None = None,
    dry_run_only: bool = False,
    require_partition_filter: bool = True,
    client: Any | None = None,
    label: str | None = None,
) -> pd.DataFrame:
    """Dry-run, cost-check, record in the ledger, then execute.

    Args:
        max_gb_scanned: per-query ceiling in GiB, overriding the config default.
        dry_run_only: estimate and record, but do not execute. Returns an empty
            frame.
        require_partition_filter: set False only for a query that does not
            touch the partitioned table.
        label: free-text note recorded in the ledger.

    Raises:
        QueryRuleError: ``SELECT *``, or no partition filter.
        CostGuardError: the estimate exceeds the per-query ceiling.
        BudgetExceededError: the month's budget is spent, or this query would
            spend it.
    """
    guard = config.bigquery.cost_guard
    cap_gib = max_gb_scanned if max_gb_scanned is not None else guard.max_gb_scanned
    cap_bytes = int(cap_gib * GIB)
    budget_bytes = int(guard.monthly_budget_gb * GIB)
    month = _month_key()
    fingerprint = _sql_fingerprint(sql)

    def record(status: str, **extra: Any) -> None:
        append_ledger(
            config,
            {
                "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "month": month,
                "status": status,
                "label": label,
                "sql_sha256": fingerprint,
                "sql_preview": " ".join(sql.split())[:200],
                "max_gib_allowed": cap_gib,
                **extra,
            },
        )

    # 1. Monthly budget already spent.
    used = monthly_bytes_used(config, month=month)
    if used >= budget_bytes:
        record("refused", reason="monthly budget already spent", bytes_used_this_month=used)
        raise BudgetExceededError(
            f"monthly BigQuery budget is spent: {used / GIB:.2f} GiB used of "
            f"{guard.monthly_budget_gb:g} GiB for {month}. No further queries "
            f"will run. Raise bigquery.cost_guard.monthly_budget_gb only if you "
            f"mean it -- the free tier is ~1 TiB/month."
        )

    # 1b. Daily budget already spent.
    daily_bytes = int(guard.daily_budget_gb * GIB) if guard.daily_budget_gb else None
    used_today = daily_bytes_used(config) if daily_bytes is not None else 0
    if daily_bytes is not None and used_today >= daily_bytes:
        record("refused", reason="daily budget already spent", bytes_used_today=used_today)
        raise BudgetExceededError(
            f"daily BigQuery budget is spent: {used_today / GIB:.2f} GiB used of "
            f"{guard.daily_budget_gb:g} GiB today (UTC). Raise "
            f"bigquery.cost_guard.daily_budget_gb or wait for the next day."
        )

    # 2. Static rules. A refusal is recorded too: the ledger lists every attempt.
    try:
        validate_sql(sql, config=config, require_partition_filter=require_partition_filter)
    except QueryRuleError as exc:
        record("refused", reason=str(exc).splitlines()[0])
        raise

    # 3. Dry run (free).
    active = client if client is not None else get_client(config)
    estimated = estimate_bytes(sql, config=config, params=params, client=active)
    estimated_gib = estimated / GIB
    estimated_usd = estimated / TIB * guard.usd_per_tib
    logger.info(
        "dry run: %.4f GiB (~$%.4f), cap %.2f GiB, month used %.2f/%.0f GiB",
        estimated_gib,
        estimated_usd,
        cap_gib,
        used / GIB,
        guard.monthly_budget_gb,
    )

    # 4. Per-query ceiling.
    if estimated > cap_bytes:
        record(
            "refused",
            reason="exceeds per-query ceiling",
            bytes_estimated=estimated,
            gib_estimated=round(estimated_gib, 4),
            usd_estimated=round(estimated_usd, 4),
        )
        raise CostGuardError(
            f"query would scan {estimated_gib:.2f} GiB, over the "
            f"{cap_gib:g} GiB per-query ceiling (~${estimated_usd:.2f}).\n"
            f"Narrow the partition filter or the column list. Pass "
            f"max_gb_scanned= only if you have looked at the estimate and mean it."
        )

    # 5. Monthly budget including this query.
    if used + estimated > budget_bytes:
        record(
            "refused",
            reason="would exceed monthly budget",
            bytes_estimated=estimated,
            bytes_used_this_month=used,
        )
        raise BudgetExceededError(
            f"query would scan {estimated_gib:.2f} GiB, taking {month} to "
            f"{(used + estimated) / GIB:.2f} GiB against a budget of "
            f"{guard.monthly_budget_gb:g} GiB."
        )

    # 6. Daily budget including this query.
    if daily_bytes is not None and used_today + estimated > daily_bytes:
        record(
            "refused",
            reason="would exceed daily budget",
            bytes_estimated=estimated,
            bytes_used_today=used_today,
        )
        raise BudgetExceededError(
            f"query would scan {estimated_gib:.2f} GiB, taking today (UTC) to "
            f"{(used_today + estimated) / GIB:.2f} GiB against a daily budget of "
            f"{guard.daily_budget_gb:g} GiB."
        )

    if dry_run_only:
        record(
            "dry_run",
            bytes_estimated=estimated,
            gib_estimated=round(estimated_gib, 4),
            usd_estimated=round(estimated_usd, 4),
        )
        import pandas as pd

        return pd.DataFrame()

    # 6. Execute.
    from google.cloud import bigquery

    job_config = bigquery.QueryJobConfig(
        query_parameters=to_query_parameters(params) if params else [],
    )
    job = active.query(sql, job_config=job_config)
    frame = _download(job, config)

    billed = int(getattr(job, "total_bytes_billed", None) or estimated)
    record(
        "executed",
        bytes_estimated=estimated,
        bytes_billed=billed,
        gib_estimated=round(estimated_gib, 4),
        gib_billed=round(billed / GIB, 4),
        usd_estimated=round(billed / TIB * guard.usd_per_tib, 4),
        cache_hit=bool(getattr(job, "cache_hit", False)),
        job_id=getattr(job, "job_id", None),
        rows=len(frame),
        month_total_after=used + billed,
    )
    logger.info(
        "executed: %d rows, %.4f GiB billed, month now %.2f GiB",
        len(frame),
        billed / GIB,
        (used + billed) / GIB,
    )
    return frame
