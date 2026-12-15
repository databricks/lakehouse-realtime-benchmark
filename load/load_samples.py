"""Load benchmark tables from `samples` using Spark or a writable SQL warehouse.

`ensure_loaded` accepts a Spark session; `ensure_loaded_sql` accepts a Databricks SQL
Connector connection to a writable Serverless SQL warehouse. Neither path uses the
Lakehouse//RT warehouse for writes. Tables are managed Delta (liquid clustering on
customer/orders/lineitem at SF1000 only) with
`delta.parquet.format.version = 2.12.0`, via CTAS from the pre-built `samples` datasets:

  TPC-H      -> samples.tpch_sf<scale>.<table>     (scale in 1/10/100/1000)

The caller selects a destination catalog explicitly. Existing tables are reused by
default. Force reload requires no existing workload tables in the dedicated schema;
it never replaces an existing table, even one with this harness's ownership marker.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from numbers import Integral
from typing import Optional
from uuid import uuid4

# Source datasets live in the shared `samples` catalog (a module constant, not a user input).
SOURCE_CATALOG = "samples"

PREPARATION_PENDING = "benchmark.preparation_pending"
HARNESS_OWNER = "benchmark.harness_owner"
HARNESS_OWNER_VALUE = "lakehouse-rt-benchmark"
CREATION_ID = "benchmark.creation_id"


def _load_table_properties(creation_id: str) -> str:
    return (
        "TBLPROPERTIES ('delta.parquet.format.version' = '2.12.0', "
        f"'{PREPARATION_PENDING}' = 'true', "
        f"'{HARNESS_OWNER}' = '{HARNESS_OWNER_VALUE}', "
        f"'{CREATION_ID}' = '{creation_id}')"
    )

# TPC-H: 8 tables. Clustering keys are applied at SF1000.
TPCH_TABLES = ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]
TPCH_CLUSTER_KEY = {"customer": "c_mktsegment", "lineitem": "l_shipdate", "orders": "o_orderdate"}
TPCH_CLUSTERED_SCALES = {"1000"}

# Canonical benchmark row counts.
TPCH_ROWS_PER_SF = {
    "region": 5, "nation": 25, "supplier": 10_000, "customer": 150_000,
    "part": 200_000, "partsupp": 800_000, "orders": 1_500_000,
}
TPCH_FIXED_ROWS = {"region": 5, "nation": 25}  # same at every scale
TPCH_LINEITEM_ROWS = {
    "1": 6_001_215,
    "10": 59_986_052,
    "100": 600_037_902,
    "1000": 5_999_989_709,
}


def _qualified_name(*parts: str) -> str:
    """Quote each identifier so catalog and schema names can contain special characters."""
    return ".".join("`" + part.replace("`", "``") + "`" for part in parts)


def _run_sql(executor, operation: str, target: str, sql: str, *, fetch: bool = False):
    """Run SQL through Spark or a Connector connection, with operation context."""
    try:
        if hasattr(executor, "sql"):
            result = executor.sql(sql)
            return result.collect() if fetch else []
        cursor = executor.cursor()
        try:
            cursor.execute(sql)
            if not fetch:
                return []
            rows = cursor.fetchall()
            description = cursor.description
            if description:
                columns = [getattr(column, "name", None) or column[0]
                           for column in description]
                return [row if isinstance(row, dict) else dict(zip(columns, row))
                        for row in rows]
            return rows
        finally:
            cursor.close()
    except Exception as e:
        raise RuntimeError(f"{operation} failed for {target}: {e}") from e


class _ConnectorExecutor:
    """Expose only cursors, even if a connection offers a similarly named SQL helper."""

    def __init__(self, connection):
        self.connection = connection

    def cursor(self):
        return self.connection.cursor()


def _field(row, name: str, position: int):
    """Read Spark Row, Connector Row, dict, or tuple results."""
    if hasattr(row, "asDict"):
        row = row.asDict()
    if isinstance(row, dict):
        if name in row:
            return row[name]
        for key, value in row.items():
            if str(key).casefold() == name.casefold():
                return value
        return list(row.values())[position]
    try:
        return row[name]
    except (KeyError, TypeError, IndexError, ValueError):
        return row[position]


def _describe_detail(executor, target: str) -> Mapping:
    rows = _run_sql(executor, "DESCRIBE DETAIL", target,
                    f"DESCRIBE DETAIL {target}", fetch=True)
    if len(rows) != 1:
        raise ValueError("DESCRIBE DETAIL returned no unique table row")
    row = rows[0].asDict() if hasattr(rows[0], "asDict") else rows[0]
    if not isinstance(row, Mapping):
        raise ValueError("DESCRIBE DETAIL returned no named metadata")
    return row


def _named_metadata(row: Mapping, name: str):
    """Read a named metadata field without accepting an unrelated positional value."""
    return next((value for key, value in row.items()
                 if str(key).casefold() == name.casefold()), None)


def _delta_table_id(executor, target: str) -> str:
    detail = _describe_detail(executor, target)
    if str(_named_metadata(detail, "format") or "").casefold() != "delta":
        raise ValueError("DESCRIBE DETAIL did not report Delta format")
    table_id = _named_metadata(detail, "id")
    if not isinstance(table_id, str) or not table_id.strip():
        raise ValueError("DESCRIBE DETAIL did not report a Delta table ID")
    return table_id.strip()


def capture_table_versions(executor, catalog: str, schema: str) -> dict[str, dict]:
    """Read each table's Delta ID and version through Spark or a SQL Connector.

    Detail is read on both sides of history to reject a recreation during a
    snapshot. Missing identity or version evidence fails closed.
    """
    if any(not isinstance(part, str) or not part for part in (catalog, schema)):
        raise ValueError("catalog and schema must be non-empty strings")
    if callable(getattr(executor, "cursor", None)):
        executor = _ConnectorExecutor(executor)
    elif not callable(getattr(executor, "sql", None)):
        raise TypeError("executor must be a Spark session or SQL Connector connection")

    versions = {}
    for table in TPCH_TABLES:
        target = _qualified_name(catalog, schema, table)
        try:
            table_id = _delta_table_id(executor, target)
            rows = _run_sql(executor, "DESCRIBE HISTORY", target,
                            f"DESCRIBE HISTORY {target} LIMIT 1", fetch=True)
            if len(rows) != 1:
                raise ValueError("Delta history returned no current commit")
            row = rows[0].asDict() if hasattr(rows[0], "asDict") else rows[0]
            if not isinstance(row, Mapping):
                raise ValueError("Delta history has no named version column")
            version = row.get("version")
            if isinstance(version, bool) or not isinstance(version, Integral) or version < 0:
                raise ValueError("Delta history has no valid non-negative version")
            if _delta_table_id(executor, target) != table_id:
                raise ValueError("Delta table ID changed during the snapshot")
        except Exception as exc:
            raise RuntimeError(
                f"Delta identity/version unverified for {target}: metadata or history "
                f"was unavailable or changed ({type(exc).__name__})"
            ) from exc
        versions[table] = {"table_id": table_id, "version": int(version)}
    return versions


def assert_table_versions_unchanged(before: Mapping[str, Mapping],
                                    after: Mapping[str, Mapping]) -> None:
    """Reject partial snapshots, table recreation, or writes during a run."""
    expected = set(TPCH_TABLES)
    for label, versions in (("before", before), ("after", after)):
        if not isinstance(versions, Mapping) or set(versions) != expected:
            raise RuntimeError(
                f"Delta identity/version unverified: {label} snapshot must contain all "
                f"{len(TPCH_TABLES)} benchmark tables"
            )
        if any(
            not isinstance(item, Mapping)
            or not isinstance(item.get("table_id"), str)
            or not item["table_id"].strip()
            or isinstance(item.get("version"), bool)
            or not isinstance(item.get("version"), Integral)
            or item["version"] < 0
            for item in versions.values()
        ):
            raise RuntimeError(
                f"Delta identity/version unverified: {label} snapshot has invalid evidence"
            )
    changed = [table for table in TPCH_TABLES if before[table] != after[table]]
    if changed:
        descriptions = []
        for table in changed:
            old, new = before[table], after[table]
            changes = []
            if old["table_id"] != new["table_id"]:
                changes.append("table identity changed")
            if old["version"] != new["version"]:
                changes.append(f"version {old['version']} -> {new['version']}")
            descriptions.append(f"{table} ({'; '.join(changes)})")
        raise RuntimeError(
            "benchmark tables changed during measurement: "
            + ", ".join(descriptions)
        )


def _list_tables(executor, catalog: str, schema: str) -> set[str]:
    namespace = _qualified_name(catalog, schema)
    rows = _run_sql(executor, "SHOW TABLES", namespace,
                    f"SHOW TABLES IN {namespace}", fetch=True)
    return {str(_field(row, "tableName", 1)) for row in rows}


def _verify_tables(executor, catalog: str, schema: str, expected: set[str]) -> None:
    namespace = _qualified_name(catalog, schema)
    actual = _list_tables(executor, catalog, schema)
    missing = sorted(expected - actual)
    if missing:
        raise RuntimeError(f"SHOW TABLES verification failed for {namespace}: missing {missing}")
    print(f"verified {namespace}: {', '.join(sorted(expected))}")


def _verify_row_count(target: str, actual: int, expected: int) -> None:
    if actual != expected:
        raise RuntimeError(f"row-count verification failed for {target}: expected {expected}, found {actual}")


def _table_property(executor, target: str, key: str) -> str | None:
    rows = _run_sql(executor, "SHOW TBLPROPERTIES", target,
                    f"SHOW TBLPROPERTIES {target} ('{key}')", fetch=True)
    for row in rows:
        value = str(_field(row, "value", 1))
        if value != "Table does not have property":
            return value
    return None


def _preparation_pending(executor, target: str) -> bool:
    return _table_property(executor, target, PREPARATION_PENDING) == "true"


def _columns(executor, table: str) -> list[tuple[str, str]]:
    """Read ordered column names and types without scanning table data."""
    rows = _run_sql(executor, "DESCRIBE TABLE", table,
                    f"DESCRIBE TABLE {table}", fetch=True)
    columns = []
    for row in rows:
        name = str(_field(row, "col_name", 0) or "").strip()
        if not name or name.startswith("#"):
            break
        data_type = str(_field(row, "data_type", 1) or "").strip()
        if not data_type:
            raise RuntimeError(f"DESCRIBE TABLE returned no type for {table}.{name}")
        columns.append((name.casefold(), re.sub(r"\s+", "", data_type.casefold())))
    if not columns:
        raise RuntimeError(f"DESCRIBE TABLE returned no columns for {table}")
    return columns


def _table_type(executor, target: str) -> tuple[str, str | None]:
    """Read the authoritative managed/external type from extended table metadata."""
    try:
        rows = _run_sql(executor, "DESCRIBE TABLE EXTENDED", target,
                        f"DESCRIBE TABLE EXTENDED {target}", fetch=True)
    except RuntimeError:
        return "unverified", "DESCRIBE TABLE EXTENDED unavailable"
    in_details = False
    for row in rows:
        row = row.asDict() if hasattr(row, "asDict") else row
        if not isinstance(row, Mapping):
            return "unverified", "DESCRIBE TABLE EXTENDED returned unnamed metadata"
        key = str(_named_metadata(row, "col_name") or "").strip().casefold()
        if key.startswith("# detailed table information"):
            in_details = True
            continue
        if in_details and key in {"type", "table type"}:
            value = str(_named_metadata(row, "data_type") or "").strip().upper()
            if value in {"MANAGED", "EXTERNAL"}:
                return value, None
            return "unverified", f"unrecognized table type {value!r}"
    return "unverified", "table Type absent from extended metadata"


def _statistics(executor, table: str, columns: list[tuple[str, str]],
                row_count: int) -> dict:
    """Report table/column statistics when the workspace exposes SHOW STATISTICS."""
    try:
        rows = _run_sql(executor, "SHOW STATISTICS", table,
                        f"SHOW STATISTICS FROM {table} FOR ALL COLUMNS AS JSON",
                        fetch=True)
        if len(rows) != 1:
            raise ValueError("expected one statistics row")
        payload = _field(rows[0], "json", 0)
        if isinstance(payload, str):
            payload = json.loads(payload)
        stats = payload["statistics"]
        if not isinstance(stats, dict):
            raise ValueError("statistics were not an object")
        reported_rows = stats.get("num_rows")
        if reported_rows is None:
            table_status = "missing"
        elif int(reported_rows) != row_count:
            table_status = "stale"
        else:
            table_status = "present"
        column_stats = stats.get("column_statistics")
        if not isinstance(column_stats, dict):
            column_stats = {}
        normalized = {str(name).casefold(): value for name, value in column_stats.items()}
        missing_columns = [
            name for name, _ in columns
            if not isinstance(normalized.get(name), dict)
            or normalized[name].get("distinct_count") is None
            or normalized[name].get("num_nulls") is None
        ]
        return {
            "table": table_status,
            "columns": "missing" if missing_columns else "present",
            "missing_columns": missing_columns,
            "reported_rows": reported_rows,
        }
    except (RuntimeError, ValueError, TypeError, KeyError, IndexError) as error:
        return {
            "table": "unavailable",
            "columns": "unavailable",
            "missing_columns": [],
            "reason": str(error).splitlines()[0][:300],
        }


def _inspect_table(executor, target: str, source: str, row_count: int) -> dict:
    """Validate reusable table shape and layout without changing the table."""
    target_columns = _columns(executor, target)
    detail = _describe_detail(executor, target)
    data_format = str(_named_metadata(detail, "format") or "").casefold()
    if data_format != "delta":
        raise RuntimeError(f"{target} must be Delta; found format {data_format!r}")
    table_type, table_type_reason = _table_type(executor, target)
    if table_type != "MANAGED":
        print(f"WARNING: {target} table type is {table_type}: {table_type_reason or 'external table'}")
    property_value = _table_property(executor, target, "delta.parquet.format.version")
    if property_value != "2.12.0":
        raise RuntimeError(
            f"{target} requires delta.parquet.format.version=2.12.0; "
            f"found {property_value!r}"
        )

    try:
        source_columns = _columns(executor, source)
    except RuntimeError as error:
        schema_status = "source_unavailable"
        source_reason = str(error).splitlines()[0][:300]
        print(f"WARNING: source schema unavailable for {target}: {source_reason}")
    else:
        if target_columns != source_columns:
            raise RuntimeError(
                f"schema mismatch for {target} versus {source}: "
                f"expected {source_columns!r}, found {target_columns!r}"
            )
        schema_status = "matched"
        source_reason = None

    stats = _statistics(executor, target, target_columns, row_count)
    if stats["table"] != "present" or stats["columns"] != "present":
        print(f"WARNING: statistics for {target}: table={stats['table']}, "
              f"columns={stats['columns']}; "
              f"missing={stats['missing_columns'] or '-'}"
              + (f"; reason={stats['reason']}" if "reason" in stats else ""))
    return {
        "schema": schema_status,
        "source_schema_reason": source_reason,
        "format": data_format,
        "table_type": table_type,
        "table_type_reason": table_type_reason,
        "required_properties": "matched",
        "statistics": stats,
    }


def _prepare_table(executor, target: str, optimize: bool) -> None:
    if optimize:
        print(f"OPTIMIZE {target} FULL ...")
        _run_sql(executor, "OPTIMIZE FULL", target, f"OPTIMIZE {target} FULL")
    print(f"ANALYZE {target} ...")
    _run_sql(executor, "ANALYZE TABLE", target,
             f"ANALYZE TABLE {target} COMPUTE STATISTICS FOR ALL COLUMNS")
    # Keep the marker if preparation fails so a later run refuses reuse until
    # coordinated recovery. Retrying automatically could race the original load.
    _run_sql(executor, "UNSET TBLPROPERTIES", target,
             f"ALTER TABLE {target} UNSET TBLPROPERTIES IF EXISTS ('{PREPARATION_PENDING}')")


def ensure_loaded(spark, kind: str, scale: Optional[str], catalog: str, schema: str,
                  force: bool = False) -> list[dict]:
    """Load through Spark; `force` requires no existing workload tables."""
    return _ensure_loaded(spark, kind, scale, catalog, schema, force)


def ensure_loaded_sql(connection, kind: str, scale: Optional[str], catalog: str, schema: str,
                      force: bool = False) -> list[dict]:
    """Load through a writable Serverless SQL warehouse Connector connection.

    The caller owns authentication, connection lifecycle, and the separate benchmark
    warehouse connection. The connection must have schema/table write privileges.
    """
    return _ensure_loaded(_ConnectorExecutor(connection), kind, scale, catalog, schema, force)


def _ensure_loaded(executor, kind: str, scale: Optional[str], catalog: str, schema: str,
                   force: bool) -> list[dict]:
    if kind != "tpch":
        raise ValueError(f"unknown workload kind: {kind!r}")
    if scale not in {"1", "10", "100", "1000"}:
        raise ValueError(f"unsupported TPC-H scale: {scale!r}")
    if not isinstance(catalog, str) or not catalog.strip():
        raise ValueError("Select a destination catalog explicitly")
    if not isinstance(schema, str) or not schema.strip():
        raise ValueError("Select a destination schema explicitly")
    dedicated_schema = f"benchmark_tpch_sf{scale}"
    if force and schema.casefold() != dedicated_schema:
        raise ValueError(
            f"force reload requires the dedicated schema {dedicated_schema!r}; got {schema!r}"
        )
    return _ensure_tpch(executor, scale, catalog, schema, force)


def _ensure_tpch(executor, scale: str, catalog: str, schema: str, force: bool) -> list[dict]:
    clustered = scale in TPCH_CLUSTERED_SCALES
    namespace = _qualified_name(catalog, schema)
    src_schema = _qualified_name(SOURCE_CATALOG, f"tpch_sf{scale}")
    print(f"tpch sf{scale}: {src_schema} -> {catalog}.{schema} (clustered={clustered})")
    catalog_name = _qualified_name(catalog)
    schemas = _run_sql(executor, "SHOW SCHEMAS", catalog_name,
                       f"SHOW SCHEMAS IN {catalog_name}", fetch=True)
    schema_exists = any(str(_field(row, "namespace", 0)).casefold() == schema.casefold()
                        for row in schemas)
    if not schema_exists:
        _run_sql(executor, "CREATE SCHEMA", namespace,
                 f"CREATE SCHEMA IF NOT EXISTS {namespace}")
    existing_tables = _list_tables(executor, catalog, schema)

    # The ownership marker cannot protect CREATE OR REPLACE from a concurrent
    # drop/recreate. Refuse every existing table before any table write.
    if force:
        present = sorted(set(TPCH_TABLES) & existing_tables)
        if present:
            raise ValueError(
                "force reload refused: existing workload tables cannot be replaced safely: "
                + ", ".join(present)
                + ". Use a new destination catalog with no workload tables in its dedicated schema, "
                "or coordinate removal outside this harness before retrying."
            )

    creation_id = uuid4().hex
    prepared = 0
    inspection = []
    for table in TPCH_TABLES:
        dst = _qualified_name(catalog, schema, table)
        src = _qualified_name(SOURCE_CATALOG, f"tpch_sf{scale}", table)
        cluster_clause = ""
        if clustered and table in TPCH_CLUSTER_KEY:
            cluster_clause = f"CLUSTER BY ({TPCH_CLUSTER_KEY[table]})"

        if table not in existing_tables:
            # IF NOT EXISTS closes the read/create race without replacing another
            # caller's table when two loads start together.
            create_clause = "CREATE TABLE IF NOT EXISTS"
        else:
            create_clause = None
        if create_clause:
            _run_sql(executor, create_clause, dst, f"""
                {create_clause} {dst}
                USING DELTA
                {cluster_clause}
                {_load_table_properties(creation_id)}
                AS SELECT * FROM {src}
            """)
        created_here = _table_property(executor, dst, CREATION_ID) == creation_id
        pending = _preparation_pending(executor, dst)
        if pending and _table_property(executor, dst, HARNESS_OWNER) != HARNESS_OWNER_VALUE:
            raise RuntimeError(
                f"preparation refused for unowned table {dst}: missing harness ownership marker"
            )
        if pending and not created_here:
            raise RuntimeError(
                f"preparation pending for {dst} from another or interrupted load; "
                "wait for that load to finish or coordinate recovery before rerunning"
            )
        if created_here and not pending:
            raise RuntimeError(f"preparation marker missing for newly created table {dst}")
        n = _field(_run_sql(executor, "COUNT ROWS", dst,
                            f"SELECT count(*) AS c FROM {dst}", fetch=True)[0], "c", 0)
        exp = _expected_rows(table, scale)
        _verify_row_count(dst, n, exp)
        print(f"  {table:9s} {n:>13,d} rows  {cluster_clause} OK")
        if pending:
            _prepare_table(executor, dst, optimize=clustered and table in TPCH_CLUSTER_KEY)
            prepared += 1
        metadata = _inspect_table(executor, dst, src, n)
        inspection.append({"table": table, "reused": not created_here, **metadata})

    _verify_tables(executor, catalog, schema, set(TPCH_TABLES))
    if prepared:
        print(f"  prepared {prepared} tables in {catalog}.{schema}")
    else:
        print(f"  all {len(TPCH_TABLES)} tpch tables already present — skipped load/optimize/analyze")
    return inspection


def _expected_rows(table: str, scale: str) -> int:
    if table == "lineitem":
        return TPCH_LINEITEM_ROWS[scale]
    if table in TPCH_FIXED_ROWS:
        return TPCH_FIXED_ROWS[table]
    return TPCH_ROWS_PER_SF[table] * int(scale)
