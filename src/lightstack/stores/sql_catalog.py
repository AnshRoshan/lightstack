"""SQL catalog: register external databases, expose read-only text-to-SQL tool."""

from __future__ import annotations

import re
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine, inspect

from ..errors import ToolError
from ..utils import get_logger, truncate

log = get_logger("lightstack.sql")

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|grant|revoke|pragma|vacuum|replace|merge|copy|truncate)\b",
    re.IGNORECASE,
)
_MAX_ROWS = 200


@contextmanager
def _read_connection(engine):
    """Use a catalog-owned connection. The backend, not the SQL filter, enforces read-only."""
    dialect = engine.dialect.name
    if dialect not in {"sqlite", "postgresql"}:
        raise ToolError(f"read-only queries are not supported for dialect {dialect!r}")
    with engine.connect() as conn:
        if dialect == "sqlite":
            conn.exec_driver_sql("PRAGMA query_only=ON")
            ready = conn.exec_driver_sql("PRAGMA query_only").scalar_one() == 1
        else:
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            ready = conn.exec_driver_sql("SHOW transaction_read_only").scalar_one() == "on"
        if not ready:
            raise ToolError("database did not confirm a read-only connection")
        # Closing rolls back the transaction; SQLite's pooled handle stays query-only.
        yield conn


class SQLCatalog:
    def __init__(self, databases: dict[str, str]):
        self.databases = dict(databases)

    @lru_cache(maxsize=16)
    def _engine(self, name: str):
        if name not in self.databases:
            raise ToolError(f"unknown database {name!r}; registered: {list(self.databases)}")
        try:
            return create_engine(self.databases[name], pool_pre_ping=True)
        except Exception:
            raise ToolError(f"cannot open registered database {name!r}") from None

    def schema_digest(self, name: str) -> str:
        engine = self._engine(name)
        lines = [f"DATABASE {name}:"]
        remaining = max(0, 8_000 - len(lines[0]))
        try:
            with _read_connection(engine) as conn:
                insp = inspect(conn)
                quote = engine.dialect.identifier_preparer.quote
                for table in sorted(insp.get_table_names())[:80]:
                    cols = [
                        f"{quote(col['name'])} {col.get('type', '')}"
                        for col in insp.get_columns(table)[:40]
                    ]
                    line = f"  {quote(table)}({', '.join(cols)})"
                    if len(line) + 1 > remaining:
                        lines.append("  (more schema omitted)")
                        break
                    lines.append(line)
                    remaining -= len(line) + 1
        except ToolError:
            raise
        except Exception:
            raise ToolError(f"schema unavailable for {name!r}") from None
        return "\n".join(lines)

    def all_schemas(self) -> str:
        if not self.databases:
            return ""
        parts = []
        for name in self.databases:
            try:
                parts.append(self.schema_digest(name))
            except Exception:
                parts.append(f"DATABASE {name}: unavailable")
        return "\n\n".join(parts)

    def query(self, name: str, sql: str) -> str:
        sql = sql.strip().rstrip(";").strip()
        if not sql:
            raise ToolError("empty SQL")
        first_word = sql.split()[0].lower()
        if first_word not in ("select", "with", "explain"):
            raise ToolError("only SELECT/WITH/EXPLAIN queries are allowed")
        if _FORBIDDEN.search(sql):
            raise ToolError("write keywords detected — read-only access only")
        if ";" in sql:
            raise ToolError("only one SQL statement is allowed")
        engine = self._engine(name)
        try:
            with _read_connection(engine) as conn:
                if first_word in ("select", "with") and engine.dialect.supports_server_side_cursors:
                    conn = conn.execution_options(stream_results=True, max_row_buffer=_MAX_ROWS + 1)
                with conn.exec_driver_sql(sql, execution_options={"no_parameters": True}) as result:
                    cols = list(result.keys())
                    rows = result.fetchmany(_MAX_ROWS + 1)
        except ToolError:
            raise
        except Exception:
            # A driver exception can contain credentials, SQL literals, or connection info.
            raise ToolError(f"query failed on {name!r}; check the query and database configuration") from None
        truncated = len(rows) > _MAX_ROWS
        rows = rows[:_MAX_ROWS]
        out = [f"QUERY on {name}:", f"columns: {', '.join(cols)}"]
        for row in rows:
            out.append(" | ".join("" if v is None else truncate(str(v), 120) for v in row))
        if truncated:
            out.append(f"(showing first {_MAX_ROWS} rows)")
        return "\n".join(out)
