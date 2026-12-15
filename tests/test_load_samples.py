import json
import re

import pytest

import load_samples


class DataFrame:
    def __init__(self, rows):
        self.rows = rows

    def collect(self):
        return self.rows


class Spark:
    """Keep table/preparation state in memory without connecting to a Databricks workspace."""

    def __init__(self, tables, existing=False, fail_once_on=None, *,
                 catalog="catalog", schema="schema", race_on_create=None,
                 race_pending_on_create=False,
                 source_schema_available=True, target_columns=None,
                 detail_format="delta", stats_mode=None, versions=None,
                 table_types=None, detail_ids=None):
        self.tables = tables
        self.queries = []
        self.catalog_name = catalog
        self.schema_name = schema
        self.schema_exists = existing
        self.visible_tables = set(tables) if existing else set()
        self.properties = {
            load_samples._qualified_name(catalog, schema, table):
                {"delta.parquet.format.version": "2.12.0"}
            for table in self.visible_tables
        }
        self.optimized = set()
        self.analyzed = set()
        self.fail_once_on = fail_once_on
        self.race_on_create = race_on_create
        self.race_pending_on_create = race_pending_on_create
        self.source_schema_available = source_schema_available
        self.target_columns = target_columns or {}
        self.detail_format = detail_format
        self.detail_ids = detail_ids if detail_ids is not None else {
            table: f"delta-id-{table}" for table in tables
        }
        self.table_types = table_types or {}
        self.stats_mode = stats_mode or {}
        self.versions = versions if versions is not None else {table: 0 for table in tables}

    def sql(self, query):
        query = " ".join(query.split())
        self.queries.append(query)
        if self.fail_once_on and query.startswith(self.fail_once_on):
            self.fail_once_on = None
            raise RuntimeError("preparation interrupted")
        if query.startswith("SHOW SCHEMAS"):
            return DataFrame([{"namespace": self.schema_name}] if self.schema_exists else [])
        if query.startswith("CREATE SCHEMA"):
            self.schema_exists = True
            return DataFrame([])
        if query.startswith("SHOW TABLES"):
            return DataFrame([{"tableName": table} for table in sorted(self.visible_tables)])
        identifier = re.search(r"`(?:``|[^`])*`(?:\.`(?:``|[^`])*`)*", query)
        target = identifier.group() if identifier else None
        table = target.rsplit(".", 1)[-1].strip("`") if target else None
        if query.startswith("DESCRIBE HISTORY"):
            version = self.versions[table]
            return DataFrame([] if version is None else [{"version": version}])
        if query.startswith("DESCRIBE TABLE EXTENDED"):
            table_type = self.table_types.get(table, "MANAGED")
            rows = [
                {"col_name": "Type", "data_type": "string", "comment": None},
                {"col_name": "# Detailed Table Information", "data_type": "", "comment": None},
            ]
            if table_type is not None:
                rows.append({"col_name": "Type", "data_type": table_type, "comment": None})
            return DataFrame(rows)
        if query.startswith("DESCRIBE TABLE"):
            if target.startswith("`samples`") and not self.source_schema_available:
                raise RuntimeError("sample source unavailable")
            columns = (self.target_columns.get(table, [("id", "bigint"), ("value", "string")])
                       if not target.startswith("`samples`")
                       else [("id", "bigint"), ("value", "string")])
            return DataFrame([
                {"col_name": name, "data_type": data_type, "comment": None}
                for name, data_type in columns
            ])
        if query.startswith("DESCRIBE DETAIL"):
            return DataFrame([{"format": self.detail_format, "id": self.detail_ids.get(table)}])
        if query.startswith("SHOW STATISTICS"):
            mode = self.stats_mode.get(table, "present")
            if mode == "unavailable":
                raise RuntimeError("SHOW STATISTICS unsupported")
            columns = self.target_columns.get(table, [("id", "bigint"), ("value", "string")])
            stats = {
                "num_rows": (
                    None if mode == "missing" else
                    0 if mode == "stale" else self.tables[table]
                ),
                "column_statistics": (
                    {} if mode in {"missing", "missing_columns"} else
                    {name: {"distinct_count": 1, "num_nulls": 0} for name, _ in columns}
                ),
            }
            return DataFrame([{"json": json.dumps({"statistics": stats})}])
        if query.startswith(("CREATE TABLE IF NOT EXISTS", "CREATE OR REPLACE TABLE")):
            if query.startswith("CREATE TABLE IF NOT EXISTS") and table == self.race_on_create:
                # Another creator wins the race after SHOW TABLES; this statement is a no-op.
                self.visible_tables.add(table)
                self.properties[target] = {"delta.parquet.format.version": "2.12.0"}
                if self.race_pending_on_create:
                    self.properties[target].update({
                        load_samples.PREPARATION_PENDING: "true",
                        load_samples.HARNESS_OWNER: load_samples.HARNESS_OWNER_VALUE,
                        load_samples.CREATION_ID: "other-invocation",
                    })
                return DataFrame([])
            self.visible_tables.add(table)
            self.properties[target] = {"delta.parquet.format.version": "2.12.0"}
            if "'benchmark.preparation_pending' = 'true'" in query:
                self.properties[target]["benchmark.preparation_pending"] = "true"
            if "'benchmark.harness_owner' = 'lakehouse-rt-benchmark'" in query:
                self.properties[target]["benchmark.harness_owner"] = "lakehouse-rt-benchmark"
            creation_id = re.search(r"'benchmark.creation_id' = '([0-9a-f]{32})'", query)
            if creation_id:
                self.properties[target][load_samples.CREATION_ID] = creation_id.group(1)
        elif query.startswith("SHOW TBLPROPERTIES"):
            key = query.split("('", 1)[1].split("')", 1)[0]
            value = self.properties.get(target, {}).get(key, "Table does not have property")
            return DataFrame([{"key": key, "value": value}])
        elif query.startswith("OPTIMIZE"):
            self.optimized.add(target)
        elif query.startswith("ANALYZE TABLE"):
            self.analyzed.add(target)
        elif query.startswith("ALTER TABLE") and "UNSET TBLPROPERTIES" in query:
            self.properties[target].pop("benchmark.preparation_pending", None)
        if query.startswith("SELECT count(*)"):
            table = query.rsplit(".", 1)[-1].strip("`")
            return DataFrame([{"c": self.tables[table]}])
        return DataFrame([])


class SQLConnection:
    """Connector-shaped adapter with a cursor per statement."""

    def __init__(self, engine):
        self.engine = engine
        self.closed_cursors = 0

    def sql(self, query):
        raise AssertionError("SQL warehouse loading must use connector cursors")

    def cursor(self):
        connection = self

        class Cursor:
            def execute(self, query):
                spark_rows = connection.engine.sql(query).collect()
                self.description = (
                    [(key,) for key in spark_rows[0]]
                    if spark_rows else None
                )
                self.rows = [
                    tuple(row[key] for key in spark_rows[0])
                    for row in spark_rows
                ]

            def fetchall(self):
                return self.rows

            def close(self):
                connection.closed_cursors += 1

        return Cursor()


def test_show_tables_verifies_required_tables():
    spark = Spark({"orders"}, existing=True)
    load_samples._verify_tables(spark, "catalog", "schema", {"orders"})
    assert spark.queries == ["SHOW TABLES IN `catalog`.`schema`"]


def test_show_tables_reports_missing_tables():
    with pytest.raises(RuntimeError, match="missing.*lineitem"):
        load_samples._verify_tables(Spark({"orders"}), "catalog", "schema", {"orders", "lineitem"})


def test_row_count_validation_and_canonical_lineitem_counts():
    load_samples._verify_row_count("catalog.schema.orders", 1_500_000, 1_500_000)
    assert load_samples._expected_rows("lineitem", "1") == 6_001_215
    assert load_samples._expected_rows("lineitem", "1000") == 5_999_989_709
    with pytest.raises(RuntimeError, match="expected 10, found 9"):
        load_samples._verify_row_count("catalog.schema.table", 9, 10)


def test_spark_error_includes_operation_and_target():
    class FailingSpark:
        def sql(self, query):
            raise RuntimeError("parse error")

    with pytest.raises(RuntimeError, match="ANALYZE TABLE failed for catalog.schema.table"):
        load_samples._run_sql(FailingSpark(), "ANALYZE TABLE", "catalog.schema.table", "bad sql")


@pytest.mark.parametrize("catalog,schema,namespace", [
    ("analytics-prod", "benchmark data", "`analytics-prod`.`benchmark data`"),
    ("analytics`prod", "bench`mark", "`analytics``prod`.`bench``mark`"),
])
@pytest.mark.parametrize("existing", [False, True])
def test_ensure_loaded_quotes_names_for_loading_and_verification(
    catalog, schema, namespace, existing
):
    table_rows = {
        name: load_samples._expected_rows(name, "1000") for name in load_samples.TPCH_TABLES
    }
    spark = Spark(table_rows, existing=existing, catalog=catalog, schema=schema)

    load_samples.ensure_loaded(spark, "tpch", "1000", catalog, schema)

    targets = [f"{namespace}.`{table}`" for table in table_rows]
    assert spark.queries[0] == f"SHOW SCHEMAS IN `{catalog.replace('`', '``')}`"
    assert spark.queries.count(f"SHOW TABLES IN {namespace}") == 2
    assert all(f"SELECT count(*) AS c FROM {target}" in spark.queries for target in targets)
    if existing:
        assert not any(query.startswith(("CREATE SCHEMA", "CREATE TABLE", "CREATE OR REPLACE"))
                       for query in spark.queries)
        assert not spark.analyzed
        return

    assert f"CREATE SCHEMA IF NOT EXISTS {namespace}" in spark.queries
    for table, target in zip(table_rows, targets):
        create = next(query for query in spark.queries
                      if query.startswith(f"CREATE TABLE IF NOT EXISTS {target} USING DELTA "))
        assert create.endswith(f" AS SELECT * FROM `samples`.`tpch_sf1000`.`{table}`")
        assert "'benchmark.preparation_pending' = 'true'" in create
        assert "'benchmark.harness_owner' = 'lakehouse-rt-benchmark'" in create
        assert f"ANALYZE TABLE {target} COMPUTE STATISTICS FOR ALL COLUMNS" in spark.queries
        assert (
            f"ALTER TABLE {target} UNSET TBLPROPERTIES IF EXISTS ('benchmark.preparation_pending')"
        ) in spark.queries
        if table in {"customer", "orders", "lineitem"}:
            assert f"OPTIMIZE {target} FULL" in spark.queries
    assert not any(query.startswith("CREATE OR REPLACE TABLE") for query in spark.queries)


@pytest.mark.parametrize("existing", [False, True])
def test_ensure_loaded_rejects_wrong_row_count_with_quoted_names(existing):
    table_rows = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    table_rows["lineitem"] = 1
    spark = Spark(table_rows, existing=existing,
                  catalog="analytics-prod", schema="benchmark data")
    with pytest.raises(RuntimeError, match="expected 6001215, found 1"):
        load_samples.ensure_loaded(spark, "tpch", "1", "analytics-prod", "benchmark data")


@pytest.mark.parametrize("scale,table,failed_operation", [
    ("1", "customer", "ANALYZE TABLE"),
    ("1000", "customer", "OPTIMIZE"),
    ("1000", "customer", "ANALYZE TABLE"),
])
def test_interrupted_preparation_blocks_automatic_retry_until_recovery(
    scale, table, failed_operation,
):
    table_rows = {
        name: load_samples._expected_rows(name, scale) for name in load_samples.TPCH_TABLES
    }
    target = f"`catalog`.`schema`.`{table}`"
    spark = Spark(table_rows, fail_once_on=f"{failed_operation} {target}")

    with pytest.raises(RuntimeError, match="preparation interrupted"):
        load_samples.ensure_loaded(spark, "tpch", scale, "catalog", "schema")

    assert spark.properties[target]["benchmark.preparation_pending"] == "true"
    before_blocked_retry = len(spark.queries)
    with pytest.raises(RuntimeError, match="preparation pending"):
        load_samples.ensure_loaded(spark, "tpch", scale, "catalog", "schema")
    assert not any(query.startswith(("CREATE TABLE", "OPTIMIZE", "ANALYZE TABLE", "ALTER TABLE"))
                   for query in spark.queries[before_blocked_retry:])

    # A coordinated repair can finish the interrupted table. The next loader
    # then reuses it and creates only tables that were never reached.
    load_samples._prepare_table(spark, target,
                                optimize=scale == "1000" and table in load_samples.TPCH_CLUSTER_KEY)
    before_retry = len(spark.queries)
    load_samples.ensure_loaded(spark, "tpch", scale, "catalog", "schema")
    retry_queries = spark.queries[before_retry:]
    assert not any(query.startswith("CREATE OR REPLACE TABLE") for query in retry_queries)
    assert spark.analyzed == {f"`catalog`.`schema`.`{name}`" for name in table_rows}
    assert all("benchmark.preparation_pending" not in props for props in spark.properties.values())
    assert not any(query.startswith(f"ANALYZE TABLE {target} ") for query in retry_queries)
    required_optimized = {"customer", "lineitem", "orders"} if scale == "1000" else set()
    assert spark.optimized == {f"`catalog`.`schema`.`{name}`" for name in required_optimized}

    # A subsequent run reuses the now-complete tables without preparing them again.
    before_complete_run = len(spark.queries)
    load_samples.ensure_loaded(spark, "tpch", scale, "catalog", "schema")
    assert not any(query.startswith(("CREATE TABLE", "CREATE OR REPLACE", "OPTIMIZE", "ANALYZE", "ALTER"))
                   for query in spark.queries[before_complete_run:])


def test_force_reload_rejects_nondedicated_schema_before_any_sql():
    spark = Spark({})
    with pytest.raises(ValueError, match="dedicated schema"):
        load_samples.ensure_loaded(spark, "tpch", "1", "main", "shared", force=True)
    assert spark.queries == []


def test_force_reload_refuses_existing_tables_before_any_table_write():
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, existing=True, catalog="main", schema="benchmark_tpch_sf1")

    with pytest.raises(ValueError, match="existing workload tables cannot be replaced safely") as error:
        load_samples.ensure_loaded(
            spark, "tpch", "1", "main", "benchmark_tpch_sf1", force=True
        )
    assert "lineitem" in str(error.value)
    assert "new destination catalog" in str(error.value)
    assert not any(query.startswith(("CREATE", "OPTIMIZE", "ANALYZE", "ALTER"))
                   for query in spark.queries)


def test_force_reload_refuses_even_harness_owned_tables():
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, existing=True, catalog="main", schema="benchmark_tpch_sf1")
    for table in tables:
        target = f"`main`.`benchmark_tpch_sf1`.`{table}`"
        spark.properties[target][load_samples.HARNESS_OWNER] = load_samples.HARNESS_OWNER_VALUE

    with pytest.raises(ValueError, match="existing workload tables cannot be replaced safely"):
        load_samples.ensure_loaded(spark, "tpch", "1", "main", "benchmark_tpch_sf1", force=True)

    assert not any(q.startswith(("CREATE", "OPTIMIZE", "ANALYZE", "ALTER"))
                   for q in spark.queries)


def test_force_reload_creates_fresh_dedicated_schema_without_replace():
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, catalog="main", schema="benchmark_tpch_sf1")

    load_samples.ensure_loaded(spark, "tpch", "1", "main", "benchmark_tpch_sf1", force=True)

    assert sum(q.startswith("CREATE TABLE IF NOT EXISTS") for q in spark.queries) == 8
    assert not any(q.startswith("CREATE OR REPLACE TABLE") for q in spark.queries)


@pytest.mark.parametrize("force", [False, True])
def test_missing_table_race_does_not_replace_or_prepare_other_creators_table(force):
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, race_on_create="orders", schema="benchmark_tpch_sf1")

    load_samples.ensure_loaded(spark, "tpch", "1", "catalog", "benchmark_tpch_sf1",
                               force=force)

    orders = "`catalog`.`benchmark_tpch_sf1`.`orders`"
    assert any(q.startswith(f"CREATE TABLE IF NOT EXISTS {orders}") for q in spark.queries)
    assert not any(q.startswith(f"CREATE OR REPLACE TABLE {orders}") for q in spark.queries)
    assert orders not in spark.analyzed
    assert spark.properties[orders] == {"delta.parquet.format.version": "2.12.0"}


def test_missing_table_race_refuses_winners_pending_preparation():
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, race_on_create="orders", race_pending_on_create=True,
                  schema="benchmark_tpch_sf1")

    with pytest.raises(RuntimeError, match="preparation pending.*orders"):
        load_samples.ensure_loaded(spark, "tpch", "1", "catalog", "benchmark_tpch_sf1")

    orders = "`catalog`.`benchmark_tpch_sf1`.`orders`"
    assert orders not in spark.analyzed
    assert not any(q.startswith(f"ANALYZE TABLE {orders} ") for q in spark.queries)


def test_sql_connector_path_uses_cursors_and_reuses_existing_schema():
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    engine = Spark(tables, existing=True, catalog="main", schema="benchmark_tpch_sf1")
    connection = SQLConnection(engine)

    inspection = load_samples.ensure_loaded_sql(
        connection, "tpch", "1", "main", "benchmark_tpch_sf1"
    )

    assert all(row["table_type"] == "MANAGED" for row in inspection)
    assert connection.closed_cursors == len(engine.queries)
    assert not any(q.startswith(("CREATE", "OPTIMIZE", "ANALYZE", "ALTER"))
                   for q in engine.queries)
    assert len([q for q in engine.queries if q.startswith("SELECT count(*)")]) == 8


def test_sql_connector_path_creates_missing_tables_without_replace():
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    engine = Spark(tables, schema="benchmark_tpch_sf1")
    connection = SQLConnection(engine)

    load_samples.ensure_loaded_sql(
        connection, "tpch", "1", "main", "benchmark_tpch_sf1"
    )

    assert connection.closed_cursors == len(engine.queries)
    assert sum(q.startswith("CREATE TABLE IF NOT EXISTS") for q in engine.queries) == 8
    assert not any(q.startswith("CREATE OR REPLACE TABLE") for q in engine.queries)
    assert len(engine.analyzed) == 8


@pytest.mark.parametrize("columns", [
    [("different_name", "bigint"), ("value", "string")],
    [("id", "bigint"), ("value", "integer")],
])
def test_existing_table_rejects_column_name_or_type_mismatch(columns):
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, existing=True, target_columns={"region": columns})

    with pytest.raises(RuntimeError, match="schema mismatch.*region"):
        load_samples.ensure_loaded(spark, "tpch", "1", "catalog", "schema")

    assert not any(q.startswith(("CREATE", "OPTIMIZE", "ANALYZE", "ALTER"))
                   for q in spark.queries)


def test_existing_table_rejects_non_delta_format():
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, existing=True, detail_format="parquet")

    with pytest.raises(RuntimeError, match="must be Delta; found format 'parquet'"):
        load_samples.ensure_loaded(spark, "tpch", "1", "catalog", "schema")


def test_existing_table_rejects_missing_required_delta_property():
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, existing=True)
    spark.properties["`catalog`.`schema`.`region`"].pop("delta.parquet.format.version")

    with pytest.raises(RuntimeError, match="requires delta.parquet.format.version=2.12.0"):
        load_samples.ensure_loaded(spark, "tpch", "1", "catalog", "schema")


@pytest.mark.parametrize("table_type,expected", [
    ("EXTERNAL", "EXTERNAL"),
    (None, "unverified"),
])
def test_reused_table_preserves_external_or_unverified_type(table_type, expected):
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, existing=True, table_types={"region": table_type})

    inspection = load_samples.ensure_loaded(spark, "tpch", "1", "catalog", "schema")

    region = next(row for row in inspection if row["table"] == "region")
    assert region["table_type"] == expected
    assert all(row["table_type"] == "MANAGED" for row in inspection if row["table"] != "region")
    assert not any(q.startswith(("CREATE", "OPTIMIZE", "ANALYZE", "ALTER"))
                   for q in spark.queries)


def test_existing_tables_report_unavailable_source_schema_without_reloading():
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, existing=True, source_schema_available=False)

    inspection = load_samples.ensure_loaded(spark, "tpch", "1", "catalog", "schema")

    assert len(inspection) == 8
    assert {row["schema"] for row in inspection} == {"source_unavailable"}
    assert all("sample source unavailable" in row["source_schema_reason"]
               for row in inspection)
    assert not any(q.startswith(("CREATE", "OPTIMIZE", "ANALYZE", "ALTER"))
                   for q in spark.queries)


@pytest.mark.parametrize("mode,table_status,column_status", [
    ("missing", "missing", "missing"),
    ("missing_columns", "present", "missing"),
    ("stale", "stale", "present"),
    ("unavailable", "unavailable", "unavailable"),
])
def test_existing_tables_report_statistics_gaps(mode, table_status, column_status):
    tables = {name: load_samples._expected_rows(name, "1") for name in load_samples.TPCH_TABLES}
    spark = Spark(tables, existing=True, stats_mode={"region": mode})

    inspection = load_samples.ensure_loaded(spark, "tpch", "1", "catalog", "schema")

    region = next(row for row in inspection if row["table"] == "region")
    assert region["statistics"]["table"] == table_status
    assert region["statistics"]["columns"] == column_status
    assert all(row["statistics"]["table"] == "present"
               for row in inspection if row["table"] != "region")


def test_snapshot_id_and_versions_match_across_spark_and_sql_connector():
    versions = {table: index for index, table in enumerate(load_samples.TPCH_TABLES)}
    spark = Spark(versions, versions=versions)
    connector_engine = Spark(versions, versions=versions)
    connection = SQLConnection(connector_engine)

    before = load_samples.capture_table_versions(spark, "analytics-prod", "benchmark data")
    after = load_samples.capture_table_versions(connection, "analytics-prod", "benchmark data")
    load_samples.assert_table_versions_unchanged(before, after)

    assert before == after == {
        table: {"table_id": f"delta-id-{table}", "version": version}
        for table, version in versions.items()
    }
    assert spark.queries == connector_engine.queries == [
        statement
        for table in load_samples.TPCH_TABLES
        for statement in (
            f"DESCRIBE DETAIL `analytics-prod`.`benchmark data`.`{table}`",
            f"DESCRIBE HISTORY `analytics-prod`.`benchmark data`.`{table}` LIMIT 1",
            f"DESCRIBE DETAIL `analytics-prod`.`benchmark data`.`{table}`",
        )
    ]
    assert connection.closed_cursors == 3 * len(load_samples.TPCH_TABLES)


@pytest.mark.parametrize("bad_version", [None, -1, "7", True])
def test_snapshot_refuses_missing_or_invalid_history(bad_version):
    versions = {table: 3 for table in load_samples.TPCH_TABLES}
    versions["lineitem"] = bad_version

    with pytest.raises(RuntimeError, match="Delta identity/version unverified.*lineitem"):
        load_samples.capture_table_versions(Spark(versions, versions=versions),
                                            "main", "benchmark_tpch_sf1")


@pytest.mark.parametrize("missing_id", [None, "", "  "])
def test_snapshot_refuses_missing_delta_identity(missing_id):
    versions = {table: 3 for table in load_samples.TPCH_TABLES}
    spark = Spark(versions, detail_ids={"region": missing_id})

    with pytest.raises(RuntimeError, match="Delta identity/version unverified.*region"):
        load_samples.capture_table_versions(spark, "main", "benchmark_tpch_sf1")


def test_snapshot_refuses_table_recreation_during_capture():
    versions = {table: 3 for table in load_samples.TPCH_TABLES}

    class RecreatedSpark(Spark):
        def __init__(self):
            super().__init__(versions)
            self.region_detail_reads = 0

        def sql(self, query):
            if query.startswith("DESCRIBE DETAIL") and query.endswith(".`region`"):
                self.region_detail_reads += 1
                return DataFrame([{"format": "delta", "id": f"region-{self.region_detail_reads}"}])
            return super().sql(query)

    with pytest.raises(RuntimeError, match="Delta identity/version unverified.*region"):
        load_samples.capture_table_versions(RecreatedSpark(), "main", "benchmark_tpch_sf1")


def test_snapshot_comparison_rejects_concurrent_write_and_partial_snapshot():
    before = {table: {"table_id": f"id-{table}", "version": 5}
              for table in load_samples.TPCH_TABLES}
    after = {**before, "lineitem": {"table_id": "id-lineitem", "version": 6}}

    with pytest.raises(RuntimeError, match=r"lineitem \(version 5 -> 6\)"):
        load_samples.assert_table_versions_unchanged(before, after)
    with pytest.raises(RuntimeError, match="unverified.*all 8 benchmark tables"):
        load_samples.assert_table_versions_unchanged(before, {"lineitem": before["lineitem"]})


def test_snapshot_comparison_rejects_recreation_even_at_same_version():
    before = {table: {"table_id": f"old-{table}", "version": 5}
              for table in load_samples.TPCH_TABLES}
    after = {**before, "lineitem": {"table_id": "new-lineitem", "version": 5}}

    with pytest.raises(RuntimeError, match=r"lineitem \(table identity changed\)"):
        load_samples.assert_table_versions_unchanged(before, after)
