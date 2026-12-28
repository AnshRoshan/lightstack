"""Ordinary catalog queries run on DB-enforced read-only connections and bounded results."""

import sqlite3

import pytest
from sqlalchemy import event

from lightstack.errors import ToolError
from lightstack.stores.sql_catalog import SQLCatalog


@pytest.fixture
def catalog(tmp_path):
    db = tmp_path / "catalog.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE items(n INTEGER NOT NULL)")
        conn.executemany("INSERT INTO items VALUES (?)", ((i,) for i in range(205)))
    cat = SQLCatalog({"example": f"sqlite:///{db}"})
    yield cat
    cat._engine("example").dispose()


def test_native_read_only_and_bounded_output(catalog):
    checks = []
    engine = catalog._engine("example")

    @event.listens_for(engine, "before_cursor_execute")
    def observe(connection, cursor, statement, parameters, context, executemany):
        if statement.startswith("SELECT n"):
            checks.append(cursor.connection.execute("PRAGMA query_only").fetchone()[0])

    response = catalog.query("example", "SELECT n FROM items ORDER BY n")
    lines = response.splitlines()
    assert checks == [1]
    assert lines[2:-1] == [str(i) for i in range(200)]
    assert lines[-1] == "(showing first 200 rows)"
    assert lines[0] == "QUERY on example:"


def test_cte_explicit_limit_and_literal_colon(catalog):
    out = catalog.query("example", "WITH page AS (SELECT n FROM items LIMIT 1) SELECT ':demo' FROM page;")
    assert out.splitlines()[-1] == ":demo"
    assert "showing first" not in out


def test_query_error_hides_driver_details(catalog):
    with pytest.raises(ToolError, match="query failed") as exc:
        catalog.query("example", "SELECT private_column_name FROM items")
    assert "private_column_name" not in str(exc.value)


def test_unsupported_dialect_does_not_open_connection(monkeypatch):
    from types import SimpleNamespace

    engine = SimpleNamespace(dialect=SimpleNamespace(name="unverified"))
    catalog = SQLCatalog({"example": "unverified://"})
    monkeypatch.setattr(catalog, "_engine", lambda name: engine)
    with pytest.raises(ToolError, match="read-only queries are not supported"):
        catalog.query("example", "SELECT 1")

def test_schema_is_scoped_metadata_not_row_values_or_connection_details(catalog):
    digest = catalog.schema_digest("example")
    assert digest == "DATABASE example:\n  items(n INTEGER)"
    assert "sqlite:" not in digest
    assert "204" not in digest
