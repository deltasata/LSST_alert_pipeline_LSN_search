"""The BigQuery cost guard: dry run, per-query ceiling, ledger, monthly budget, query rules.

No network. A fake client stands in for ``bigquery.Client`` and records its calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from lenssn import bq
from lenssn.bq import GIB, BudgetExceededError, CostGuardError, QueryRuleError
from lenssn.config import PipelineConfig, load_config

# Valid by the static rules: names its columns, filters the partition column.
GOOD_SQL = """
SELECT diaObjectId, diaSource.ra, diaSource.dec
FROM `proj.lsst.alerts_v10_0`
WHERE kafkaPublishTimestamp > @since
"""


# --------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------


class FakeJob:
    def __init__(
        self,
        *,
        total_bytes_processed: int = 0,
        frame: pd.DataFrame | None = None,
        total_bytes_billed: int | None = None,
        cache_hit: bool = False,
        job_id: str = "fake-job-1",
    ) -> None:
        self.total_bytes_processed = total_bytes_processed
        self.total_bytes_billed = total_bytes_billed
        self.cache_hit = cache_hit
        self.job_id = job_id
        self._frame = frame if frame is not None else pd.DataFrame({"diaObjectId": [1, 2]})
        self.bqstorage_requested: bool | None = None

    def result(self) -> FakeJob:
        return self

    def to_dataframe(self, create_bqstorage_client: bool = False) -> pd.DataFrame:
        self.bqstorage_requested = create_bqstorage_client
        return self._frame


class FakeClient:
    """Records every call, so that their order can be asserted."""

    def __init__(
        self,
        *,
        estimate: int,
        billed: int | None = None,
        frame: pd.DataFrame | None = None,
    ) -> None:
        self.estimate = estimate
        self.billed = billed
        self.frame = frame
        self.calls: list[tuple[str, Any]] = []
        self.jobs: list[FakeJob] = []

    @property
    def dry_runs(self) -> list[tuple[str, Any]]:
        return [c for c in self.calls if getattr(c[1], "dry_run", False)]

    @property
    def real_runs(self) -> list[tuple[str, Any]]:
        return [c for c in self.calls if not getattr(c[1], "dry_run", False)]

    def query(self, sql: str, job_config: Any = None) -> FakeJob:
        self.calls.append((sql, job_config))
        if job_config is not None and getattr(job_config, "dry_run", False):
            return FakeJob(total_bytes_processed=self.estimate)
        job = FakeJob(
            total_bytes_processed=self.estimate,
            total_bytes_billed=self.billed,
            frame=self.frame,
        )
        self.jobs.append(job)
        return job


@pytest.fixture
def cfg(tmp_path: Path) -> PipelineConfig:
    """The shipped config, with the ledger in a temporary directory."""
    config = load_config()
    config.bigquery.cost_guard.ledger_path = tmp_path / "bq_usage.jsonl"
    return config


def ledger(config: PipelineConfig) -> list[dict[str, Any]]:
    return bq.read_ledger(config)


def seed_ledger(config: PipelineConfig, entries: list[dict[str, Any]]) -> None:
    for entry in entries:
        bq.append_ledger(config, entry)


# --------------------------------------------------------------------------
# the dry run is mandatory and comes first
# --------------------------------------------------------------------------


def test_dry_run_always_happens_before_execution(cfg: PipelineConfig) -> None:
    client = FakeClient(estimate=1 * GIB)
    bq.run_query(GOOD_SQL, config=cfg, params={"since": 1}, client=client)

    assert len(client.calls) == 2
    assert client.calls[0][1].dry_run is True
    # QueryJobConfig leaves dry_run as None when unset, which is falsy.
    assert not client.calls[1][1].dry_run


def test_dry_run_disables_the_query_cache(cfg: PipelineConfig) -> None:
    """A cached dry run would report 0 bytes."""
    client = FakeClient(estimate=1 * GIB)
    bq.run_query(GOOD_SQL, config=cfg, params={"since": 1}, client=client)
    assert client.calls[0][1].use_query_cache is False


def test_estimate_bytes_is_free_and_does_not_execute(cfg: PipelineConfig) -> None:
    client = FakeClient(estimate=7 * GIB)
    assert bq.estimate_bytes(GOOD_SQL, config=cfg, client=client) == 7 * GIB
    assert client.real_runs == []


# --------------------------------------------------------------------------
# the per-query ceiling aborts, it does not warn
# --------------------------------------------------------------------------


def test_refuses_when_estimate_exceeds_ceiling(cfg: PipelineConfig) -> None:
    client = FakeClient(estimate=int(6.5 * GIB))  # config ceiling is 5 GiB
    with pytest.raises(CostGuardError, match="per-query ceiling"):
        bq.run_query(GOOD_SQL, config=cfg, client=client)


def test_a_refused_query_never_executes(cfg: PipelineConfig) -> None:
    """A refused query is dry-run only; the real job is never submitted."""
    client = FakeClient(estimate=100 * GIB)
    with pytest.raises(CostGuardError):
        bq.run_query(GOOD_SQL, config=cfg, client=client)
    assert client.dry_runs != []
    assert client.real_runs == []


def test_runs_when_just_under_the_ceiling(cfg: PipelineConfig) -> None:
    client = FakeClient(estimate=int(4.99 * GIB))
    frame = bq.run_query(GOOD_SQL, config=cfg, client=client)
    assert len(frame) == 2
    assert client.real_runs != []


def test_max_gb_scanned_override_is_honoured(cfg: PipelineConfig) -> None:
    client = FakeClient(estimate=int(6.5 * GIB))
    frame = bq.run_query(GOOD_SQL, config=cfg, max_gb_scanned=10.0, client=client)
    assert len(frame) == 2


def test_override_still_has_a_ceiling(cfg: PipelineConfig) -> None:
    """An override raises the ceiling; it does not remove it."""
    client = FakeClient(estimate=int(11 * GIB))
    with pytest.raises(CostGuardError):
        bq.run_query(GOOD_SQL, config=cfg, max_gb_scanned=10.0, client=client)


# --------------------------------------------------------------------------
# ledger
# --------------------------------------------------------------------------


def test_ledger_records_an_execution(cfg: PipelineConfig) -> None:
    client = FakeClient(estimate=2 * GIB, billed=3 * GIB)
    bq.run_query(GOOD_SQL, config=cfg, client=client, label="stage0")

    entries = ledger(cfg)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["status"] == "executed"
    assert entry["label"] == "stage0"
    assert entry["bytes_estimated"] == 2 * GIB
    assert entry["bytes_billed"] == 3 * GIB
    assert entry["rows"] == 2
    assert entry["sql_sha256"]


def test_ledger_records_refusals_too(cfg: PipelineConfig) -> None:
    """A refused query is recorded with its estimate."""
    client = FakeClient(estimate=50 * GIB)
    with pytest.raises(CostGuardError):
        bq.run_query(GOOD_SQL, config=cfg, client=client)

    entries = ledger(cfg)
    assert len(entries) == 1
    assert entries[0]["status"] == "refused"
    assert entries[0]["reason"] == "exceeds per-query ceiling"
    assert entries[0]["bytes_estimated"] == 50 * GIB


def test_ledger_never_stores_the_full_sql(cfg: PipelineConfig) -> None:
    client = FakeClient(estimate=1 * GIB)
    bq.run_query(GOOD_SQL, config=cfg, client=client)
    assert len(ledger(cfg)[0]["sql_preview"]) <= 200


def test_ledger_appends_rather_than_overwrites(cfg: PipelineConfig) -> None:
    for _ in range(3):
        bq.run_query(GOOD_SQL, config=cfg, client=FakeClient(estimate=1 * GIB))
    assert len(ledger(cfg)) == 3


def test_billed_bytes_are_what_count_not_the_estimate(cfg: PipelineConfig) -> None:
    """BigQuery can bill more than the dry run predicted; the billed bytes are counted."""
    client = FakeClient(estimate=1 * GIB, billed=4 * GIB)
    bq.run_query(GOOD_SQL, config=cfg, client=client)
    assert bq.monthly_bytes_used(cfg) == 4 * GIB


def test_refused_queries_do_not_consume_budget(cfg: PipelineConfig) -> None:
    """A refusal adds nothing to the month's total."""
    with pytest.raises(CostGuardError):
        bq.run_query(GOOD_SQL, config=cfg, client=FakeClient(estimate=50 * GIB))
    assert bq.monthly_bytes_used(cfg) == 0


def test_dry_run_only_does_not_consume_budget(cfg: PipelineConfig) -> None:
    client = FakeClient(estimate=3 * GIB)
    frame = bq.run_query(GOOD_SQL, config=cfg, dry_run_only=True, client=client)
    assert frame.empty
    assert client.real_runs == []
    assert bq.monthly_bytes_used(cfg) == 0
    assert ledger(cfg)[0]["status"] == "dry_run"


def test_monthly_total_ignores_other_months(cfg: PipelineConfig) -> None:
    seed_ledger(
        cfg,
        [
            {"month": "1999-01", "status": "executed", "bytes_billed": 900 * GIB},
            {"month": bq._month_key(), "status": "executed", "bytes_billed": 2 * GIB},
        ],
    )
    assert bq.monthly_bytes_used(cfg) == 2 * GIB


def test_malformed_ledger_line_is_skipped_not_fatal(cfg: PipelineConfig) -> None:
    """An unreadable ledger line is skipped; the other lines still count."""
    path = Path(cfg.bigquery.cost_guard.ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"month": bq._month_key(), "status": "executed", "bytes_billed": GIB})
        + "\nnot json at all\n",
        encoding="utf-8",
    )
    assert bq.monthly_bytes_used(cfg) == GIB


# --------------------------------------------------------------------------
# monthly budget
# --------------------------------------------------------------------------


def test_refuses_everything_once_the_budget_is_spent(cfg: PipelineConfig) -> None:
    seed_ledger(
        cfg,
        [{"month": bq._month_key(), "status": "executed", "bytes_billed": 900 * GIB}],
    )
    client = FakeClient(estimate=1)
    with pytest.raises(BudgetExceededError, match="budget is spent"):
        bq.run_query(GOOD_SQL, config=cfg, client=client)


def test_spent_budget_refuses_before_even_a_dry_run(cfg: PipelineConfig) -> None:
    """With the budget spent, not even a dry run is sent."""
    seed_ledger(
        cfg,
        [{"month": bq._month_key(), "status": "executed", "bytes_billed": 900 * GIB}],
    )
    client = FakeClient(estimate=1)
    with pytest.raises(BudgetExceededError):
        bq.run_query(GOOD_SQL, config=cfg, client=client)
    assert client.calls == []


def test_query_that_would_cross_the_budget_is_refused(cfg: PipelineConfig) -> None:
    """Under the per-query ceiling, but over what is left of the month."""
    seed_ledger(
        cfg,
        [{"month": bq._month_key(), "status": "executed", "bytes_billed": 798 * GIB}],
    )
    client = FakeClient(estimate=int(4 * GIB))  # under the 5 GiB per-query cap
    with pytest.raises(BudgetExceededError, match="taking"):
        bq.run_query(GOOD_SQL, config=cfg, client=client)
    assert client.real_runs == []


def test_query_that_fits_in_the_remaining_budget_runs(cfg: PipelineConfig) -> None:
    seed_ledger(
        cfg,
        [{"month": bq._month_key(), "status": "executed", "bytes_billed": 700 * GIB}],
    )
    frame = bq.run_query(GOOD_SQL, config=cfg, client=FakeClient(estimate=2 * GIB))
    assert len(frame) == 2


# --------------------------------------------------------------------------
# static query rules
# --------------------------------------------------------------------------


def test_select_star_is_refused(cfg: PipelineConfig) -> None:
    sql = "SELECT * FROM t WHERE kafkaPublishTimestamp > @since"
    with pytest.raises(QueryRuleError, match="SELECT \\* is forbidden"):
        bq.run_query(sql, config=cfg, client=FakeClient(estimate=1))


def test_qualified_star_is_refused(cfg: PipelineConfig) -> None:
    sql = "SELECT a.* FROM t AS a WHERE kafkaPublishTimestamp > @since"
    with pytest.raises(QueryRuleError, match="SELECT \\*"):
        bq.run_query(sql, config=cfg, client=FakeClient(estimate=1))


def test_count_star_is_allowed(cfg: PipelineConfig) -> None:
    """COUNT(*) reads no columns and is not caught by the SELECT * rule."""
    sql = "SELECT COUNT(*) AS n FROM t WHERE kafkaPublishTimestamp > @since"
    frame = bq.run_query(sql, config=cfg, client=FakeClient(estimate=1024))
    assert len(frame) == 2


def test_commented_out_select_star_is_allowed(cfg: PipelineConfig) -> None:
    sql = """
    -- SELECT * FROM t  (the slow way)
    /* also SELECT * here */
    SELECT diaObjectId FROM t WHERE kafkaPublishTimestamp > @since
    """
    frame = bq.run_query(sql, config=cfg, client=FakeClient(estimate=1024))
    assert len(frame) == 2


def test_missing_partition_filter_is_refused(cfg: PipelineConfig) -> None:
    sql = "SELECT diaObjectId FROM t WHERE diaObjectId = 1"
    with pytest.raises(QueryRuleError, match="partition column"):
        bq.run_query(sql, config=cfg, client=FakeClient(estimate=1))


def test_partition_column_in_a_comment_does_not_count(cfg: PipelineConfig) -> None:
    """A mention of the partition column in a SQL comment is not a filter."""
    sql = "-- kafkaPublishTimestamp is the partition column\nSELECT diaObjectId FROM t"
    with pytest.raises(QueryRuleError, match="partition column"):
        bq.run_query(sql, config=cfg, client=FakeClient(estimate=1))


def test_partition_filter_can_be_waived_deliberately(cfg: PipelineConfig) -> None:
    sql = "SELECT diaObjectId FROM small_lookup_table"
    frame = bq.run_query(
        sql, config=cfg, require_partition_filter=False, client=FakeClient(estimate=1024)
    )
    assert len(frame) == 2


def test_rule_violations_are_caught_before_any_client_call(cfg: PipelineConfig) -> None:
    client = FakeClient(estimate=1)
    with pytest.raises(QueryRuleError):
        bq.run_query("SELECT * FROM t WHERE kafkaPublishTimestamp > 1", config=cfg, client=client)
    assert client.calls == []


def test_rule_violations_still_reach_the_ledger(cfg: PipelineConfig) -> None:
    """The ledger records attempts, not only charged queries."""
    with pytest.raises(QueryRuleError):
        bq.run_query("SELECT * FROM t WHERE kafkaPublishTimestamp > 1", config=cfg)
    entries = ledger(cfg)
    assert len(entries) == 1
    assert entries[0]["status"] == "refused"
    assert "SELECT *" in entries[0]["reason"]
    # Refused before the dry run, so there is no estimate.
    assert "bytes_estimated" not in entries[0]


# --------------------------------------------------------------------------
# result download and parameters
# --------------------------------------------------------------------------


def test_download_uses_the_storage_read_api(cfg: PipelineConfig) -> None:
    """Results are downloaded through the Storage Read API."""
    client = FakeClient(estimate=1 * GIB)
    bq.run_query(GOOD_SQL, config=cfg, client=client)
    assert client.jobs[0].bqstorage_requested is True


def test_array_parameter_for_in_unnest(cfg: PipelineConfig) -> None:
    """A list becomes an array parameter, so many objects fit in one query."""
    params = bq.to_query_parameters({"ids": [1, 2, 3]})
    assert params[0].array_type == "INT64"
    assert params[0].values == [1, 2, 3]


def test_empty_array_parameter_is_rejected(cfg: PipelineConfig) -> None:
    """An IN UNNEST over nothing matches nothing but still scans."""
    with pytest.raises(ValueError, match="empty"):
        bq.to_query_parameters({"ids": []})


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, "INT64"), (1.5, "FLOAT64"), ("x", "STRING"), (True, "BOOL")],
)
def test_scalar_parameter_types(value: object, expected: str) -> None:
    params = bq.to_query_parameters({"p": value})
    assert params[0].type_ == expected


def test_bool_is_not_mistaken_for_int() -> None:
    """bool is a subclass of int in Python, so it is tested first."""
    assert bq.to_query_parameters({"p": True})[0].type_ == "BOOL"


# --------------------------------------------------------------------------
# the usage summary
# --------------------------------------------------------------------------


def test_ledger_summary_totals(cfg: PipelineConfig) -> None:
    bq.run_query(GOOD_SQL, config=cfg, client=FakeClient(estimate=2 * GIB, billed=2 * GIB))
    with pytest.raises(CostGuardError):
        bq.run_query(GOOD_SQL, config=cfg, client=FakeClient(estimate=50 * GIB))

    summary = bq.ledger_summary(cfg)
    assert summary["queries_executed"] == 1
    assert summary["queries_refused"] == 1
    assert summary["gib_scanned"] == 2.0
    assert summary["budget_remaining_gib"] == 798.0
    assert 0 < summary["budget_fraction_used"] < 0.01


def test_summary_on_an_empty_ledger(cfg: PipelineConfig) -> None:
    summary = bq.ledger_summary(cfg)
    assert summary["queries_executed"] == 0
    assert summary["bytes_scanned"] == 0
    assert summary["budget_remaining_gib"] == 800.0
