"""Static check: no module other than ``bq.py`` talks to BigQuery directly.

BigQuery bills on bytes scanned. A direct ``client.query(...)`` would skip the
dry run, the per-query ceiling, the ledger and the monthly budget. The check
reads the source, so it also covers code paths that no test executes.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "lenssn"
# bq.py is the one module allowed to touch the BigQuery client directly.
ALLOWED = {"bq.py"}


def _modules() -> list[Path]:
    return sorted(p for p in SRC.rglob("*.py") if p.name not in ALLOWED)


class _Visitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.violations: list[tuple[int, str]] = []

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute):
            # <anything>.query(...), unless the receiver is plainly another
            # service: the Lasair REST client, for one, also has `.query()`.
            if func.attr == "query" and not self._is_other_broker(func.value):
                self.violations.append((node.lineno, "direct .query() call"))
            # bigquery.Client(...)
            if (
                func.attr == "Client"
                and isinstance(func.value, ast.Name)
                and func.value.id in {"bigquery", "bq"}
            ):
                self.violations.append((node.lineno, "bigquery.Client() construction"))
        self.generic_visit(node)

    @staticmethod
    def _is_other_broker(receiver: ast.expr) -> bool:
        """True if the object being queried is plainly not BigQuery."""
        try:
            source = ast.unparse(receiver).lower()
        except Exception:  # pragma: no cover - unparse is total in practice
            return False
        return any(marker in source for marker in ("lasair", "fink", "duckdb", "connection"))


@pytest.mark.parametrize("module", _modules(), ids=lambda p: p.name)
def test_no_direct_bigquery_access(module: Path) -> None:
    tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    visitor = _Visitor()
    visitor.visit(tree)
    assert not visitor.violations, (
        f"{module.relative_to(SRC)} bypasses the cost guard: "
        + "; ".join(f"line {line}: {what}" for line, what in visitor.violations)
        + ".\nEvery query must go through lenssn.bq.run_query()."
    )


def test_the_guard_would_actually_catch_something(tmp_path: Path) -> None:
    """The check flags a file that does access BigQuery directly."""
    offender = tmp_path / "offender.py"
    offender.write_text(
        "from google.cloud import bigquery\n"
        "client = bigquery.Client()\n"
        "client.query('SELECT * FROM t')\n",
        encoding="utf-8",
    )
    visitor = _Visitor()
    visitor.visit(ast.parse(offender.read_text(encoding="utf-8")))
    assert len(visitor.violations) == 2


def test_the_guard_does_not_flag_other_brokers() -> None:
    """A Lasair or DuckDB .query() is not a BigQuery bypass."""
    visitor = _Visitor()
    visitor.visit(
        ast.parse(
            "self._lasair().query(selected='x', tables='objects', conditions='')\n"
            "lasair_client.query('a', 'b', 'c')\n"
            "connection.execute('SELECT 1')\n"
        )
    )
    assert visitor.violations == []


def test_the_guard_still_flags_an_ambiguous_client() -> None:
    """A receiver that is not plainly another service is still flagged."""
    visitor = _Visitor()
    visitor.visit(ast.parse("client.query('SELECT 1')\n"))
    assert len(visitor.violations) == 1


def test_no_select_star_in_sql_directory() -> None:
    """No SELECT *: BigQuery charges per column read."""
    sql_dir = SRC.parents[1] / "sql"
    if not sql_dir.is_dir():
        pytest.skip("sql/ not populated yet")
    offenders = [
        p.name for p in sql_dir.glob("*.sql") if "select *" in p.read_text(encoding="utf-8").lower()
    ]
    assert not offenders, f"SELECT * found in {offenders}"
