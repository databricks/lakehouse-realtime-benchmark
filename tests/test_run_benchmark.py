import csv
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import sys
import types

import pytest

import run_benchmark
from clock_alignment import calibrate_server_clock, server_aligned_interval


def one_bundled_query(monkeypatch, sql="SELECT 1"):
    """Keep CLI boundary tests short while preserving the bundled-query path."""
    monkeypatch.setattr(run_benchmark, "load_queries", lambda _path: [("q01", sql)])


# SHA-256 of each baseline SQL statement after the loader's trimming.
BASELINE_TPCH_SQL_SHA256 = {
    "q01": "d6c2ade27e34275e322ea32e10752e75484f2a5b9c23a6b6006550f622a8fa28",
    "q02": "bb8beae7b8c1901996a18b41abb71d448389af936aecfc222f1c2cab46d2e395",
    "q03": "0fb040efba394c281acda13568465cb5ac8f87ea540c46f458ad2612bb5a73d2",
    "q04": "9f3e2deec5cd88f494f45d18f088a909dc3d7fae8477b9ee09c4dbcb92ac83a4",
    "q05": "c9dfb55d23df169fbd17140daa40e5549cc56d39c256416cfc96df10318782a9",
    "q06": "bbbcb7ae17de057162dd28d61413f1ec02b95a168a09acc144a483a8129f8932",
    "q07": "6dfce986d13a758de8a1eaacf5ec7ba5f60a6722fb7cb1cbf43690cb4ada7815",
    "q08": "dba85f211fe5432ff991c71a815bec527b33880c16c2a48cb61508cf122444f6",
    "q09": "2b7a2c8236736e4fe20786bbd77698977112e0d93f893b9748d17d8ad355930c",
    "q10": "0760e5ff8616ae2459bf128eef4537a6edc9b454387a656136c548d151d7d703",
    "q11": "02c9f4b7b3b6a56e83a2b78f75c6cbaa610888f2d5556063c399b968f56460ef",
    "q12": "2437373a01338b05988049a7043806c4e726534a1a8246441f03f46152cad9af",
    "q13": "67a3db4262d4040a334ccf9251b102fd4a18a2f5ef8d27c1c5741282440308be",
    "q14": "1ea308bd34a9307a9e821be10d6ba551b0375a074742f55cdcd5cc1da590b91b",
    "q15": "7ab068c0bf9412220fad3cc0e4db800916ee119202867ba73bf58e15a7675d2a",
    "q16": "3b41b6df6a562bf128d275e14c2972a98f2ac87f9b9f63495b8146ecd73c8d63",
    "q17": "5bee6e21ed05bfc010882c5690fc0507afa27b49e4089bcaf9d875f860b96611",
    "q18": "817d634683f8a695fa788af54d29568a9f5a311d6410623653e94505d5d20b47",
    "q19": "c17c53b9cdf3328501f89ae8e3a770ccb2dbf259f57619fb502ff554cbc2493c",
    "q20": "145e8ac9a14fb4b5555dca3419cebe7fca1318c755ceb4bfef461eafb6382e97",
    "q21": "3a62779865b6a72e7069604cfdb81e632de3f2bc21325f05c6875ad03561f63d",
    "q22": "064aa15c7b889bb1697ff5fb8c5a16c556c103d4c1d38dcadb6bd8ab53346431",
}


@pytest.mark.parametrize("scale", ["1", "10", "100", "1000"])
def test_tpch_queries_match_customer_baseline_at_every_scale(scale):
    queries = run_benchmark.load_queries(str(
        Path(__file__).resolve().parents[1] / "queries" / "tpch"
    ))
    prepared = dict(run_benchmark.prepare_queries_for_scale(queries, "tpch", scale))

    assert set(prepared) == set(BASELINE_TPCH_SQL_SHA256)
    for name, expected in BASELINE_TPCH_SQL_SHA256.items():
        assert hashlib.sha256(prepared[name].encode()).hexdigest() == expected, name
    assert "* 0.0001000000 from partsupp" in prepared["q11"]


@pytest.fixture(autouse=True)
def sdk_warehouse(monkeypatch):
    """Keep runner tests at the SDK boundary, without reading local credentials."""
    for name in ("HOST", "DATABRICKS_HOST", "DATABRICKS_TOKEN", "DATABRICKS_CLIENT_ID",
                 "DATABRICKS_CLIENT_SECRET", "X_DATABRICKS_USER_TOKEN", "AUTH_TOKEN",
                 "WAREHOUSE_ID", "CATALOG"):
        monkeypatch.delenv(name, raising=False)

    class WorkspaceClient:
        metadata = {"warehouse_type": "REALTIME", "name": "RT", "cluster_size": "Small",
                    "state": "RUNNING"}
        error = None
        instances = []
        starts = []
        requests = []
        auth_headers = []

        def __init__(self, *, config):
            self.kwargs = vars(config)
            self.warehouses = self
            self.credentials = (self.kwargs["credentials_strategy"](None)
                                if "credentials_strategy" in self.kwargs else None)
            WorkspaceClient.instances.append(self)

        def get(self, warehouse_id):
            WorkspaceClient.requests.append(("get", warehouse_id))
            if self.credentials:
                WorkspaceClient.auth_headers.append(self.credentials())
            if WorkspaceClient.error:
                raise WorkspaceClient.error
            return types.SimpleNamespace(**WorkspaceClient.metadata)

        def start_and_wait(self, warehouse_id, **kwargs):
            WorkspaceClient.starts.append((warehouse_id, kwargs))
            return None

    monkeypatch.setattr(run_benchmark, "_import_workspace_config", lambda: lambda **kwargs:
                        types.SimpleNamespace(**kwargs))
    monkeypatch.setattr(run_benchmark, "_import_workspace_client", lambda: WorkspaceClient)
    return WorkspaceClient


class Cursor:
    query_id = "statement-id"

    def execute(self, sql):
        if sql != "SELECT 1":
            raise RuntimeError("query failed")

    def fetchall(self):
        return [(1,)]

    def close(self):
        pass


class NamespaceCheckingCursor(Cursor):
    """Model the namespace contract that the live OAuth readiness probe hit."""

    def __init__(self):
        self.catalog_selected = False

    def execute(self, statement):
        if statement.startswith('USE CATALOG '):
            assert re.fullmatch(r'USE CATALOG `(?:[^`]|``)+`', statement)
            self.catalog_selected = True
        elif statement.startswith('USE SCHEMA '):
            assert self.catalog_selected, 'Select the catalog before selecting its schema'
            if not re.fullmatch(r'USE SCHEMA `(?:[^`]|``)+`', statement):
                raise RuntimeError(
                    '[UC_INVALID_NAMESPACE] Nested or empty namespaces are not supported '
                    'in Unity Catalog. SQLSTATE: 0AKUC'
                )


class Connection:
    def cursor(self):
        return Cursor()

    def close(self):
        pass


class Connector:
    connect_kwargs = None

    @staticmethod
    def connect(**kwargs):
        Connector.connect_kwargs = kwargs
        return Connection()


@pytest.mark.parametrize("host, expected", [
    ("workspace", "workspace"),
    ("https://WORKSPACE/", "workspace"),
    ("workspace:443", "workspace"),
    ("https://workspace:8443", "workspace:8443"),
])
def test_workspace_host_normalization(host, expected):
    assert run_benchmark._normalize_host(host) == expected


@pytest.mark.parametrize("host", [
    "http://workspace", "https://workspace/path", "https://user@workspace",
    "https://@workspace", "workspace?token=x", "https://workspace:0",
    "workspace:bad-port", "workspace\\unexpected",
])
def test_workspace_host_rejects_unsafe_urls(host):
    with pytest.raises(ValueError, match="Workspace host"):
        run_benchmark._normalize_host(host)


@pytest.mark.parametrize("workload,scale", [("tpch", "sf1"), ("tpch", "sf1000")])
def test_same_timestamp_runs_have_distinct_result_ids(monkeypatch, workload, scale):
    class FixedDateTime:
        @staticmethod
        def now(tz=None):
            return datetime(2026, 9, 18, 16, 50, 6, 377000)

    # Concurrent notebooks may generate IDs in the same millisecond.
    monkeypatch.setattr(run_benchmark, "datetime", FixedDateTime)
    first = run_benchmark.make_test_id(workload, scale)
    second = run_benchmark.make_test_id(workload, scale)
    prefix = f"{workload}_{scale}" if scale else workload
    assert first.startswith(f"{prefix}_20260918_165006_377_")
    assert second.startswith(f"{prefix}_20260918_165006_377_")
    assert first != second


def test_run_requires_at_least_three_repetitions():
    with pytest.raises(ValueError, match="at least 3"):
        run_benchmark.run("host", "token", "warehouse", [("q01", "SELECT 1")], 2,
                          "catalog", "schema", "false")


def test_warehouse_start_precedes_only_measured_sql(monkeypatch, sdk_warehouse):
    statements = []

    class RecordingCursor(Cursor):
        def execute(self, sql):
            statements.append(sql)

    class RecordingConnection(Connection):
        def cursor(self):
            return RecordingCursor()

    sdk_warehouse.metadata["state"] = "STOPPED"
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: types.SimpleNamespace(
        connect=lambda **kwargs: RecordingConnection()))
    results = run_benchmark.run(
        "host", "dummy-pat", "warehouse", [("q01", "SELECT 2")], 3,
        "catalog", "schema", "false",
    )
    assert [row.status for row in results] == ["success"] * 3
    assert statements == ["SELECT 2"] * 3
    assert sdk_warehouse.requests == [("get", "warehouse")]
    assert sdk_warehouse.starts == [("warehouse", {"timeout": timedelta(minutes=20)})]


def test_warehouse_resize_during_measurement_keeps_timings_and_records_change(
    monkeypatch, sdk_warehouse,
):
    class ResizingCursor(Cursor):
        def execute(self, sql):
            super().execute(sql)
            sdk_warehouse.metadata["cluster_size"] = "Medium"

    class ResizingConnection(Connection):
        def cursor(self):
            return ResizingCursor()

    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: types.SimpleNamespace(
        connect=lambda **kwargs: ResizingConnection()))
    metadata_checks = {}

    results = run_benchmark.run(
        "host", "dummy-pat", "warehouse", [("q01", "SELECT 1")], 3,
        "catalog", "schema", "false", start_warehouse=False, metadata_checks=metadata_checks,
    )

    assert [result.status for result in results] == ["success"] * 3
    assert metadata_checks["before"]["size"] == "Small"
    assert metadata_checks["after"]["size"] == "Medium"
    assert metadata_checks["verdict"] == "changed"
    assert sdk_warehouse.requests == [("get", "warehouse"), ("get", "warehouse")]


def test_repeated_runs_take_their_own_warehouse_observations(monkeypatch, sdk_warehouse):
    # Both runs see the same idle warehouse in the admin's Query History.
    admin = types.SimpleNamespace(
        current_user=types.SimpleNamespace(me=lambda: {"groups": [{"display": "admins"}]}),
        query_history=types.SimpleNamespace(list=lambda **kwargs: {"res": []}),
    )
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: types.SimpleNamespace(
        connect=lambda **kwargs: Connection()))
    checks = {}
    observations = []
    for _ in range(2):
        results = run_benchmark.run(
            "host", "dummy-pat", "warehouse", [("q01", "SELECT 1")], 3,
            "catalog", "schema", "false", start_warehouse=False, metadata_checks=checks,
            lifecycle_client=admin,
        )
        assert checks["interval_start"] == results[0].start_time
        assert checks["interval_end"] == results[-1].end_time
        observations.append((checks["idle_observation"], checks["interval_end"]))
    first_end = observations[0][1]
    second_observation = observations[1][0]
    assert second_observation["warehouse_id"] == "warehouse"
    assert first_end <= second_observation["start"] <= second_observation["end"]
    assert second_observation["end"] <= checks["interval_start"]


def test_lifecycle_scan_detects_event_even_when_boundary_state_returns_to_same_value():
    calls = []

    def execute_statement(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(
            status=types.SimpleNamespace(state="SUCCEEDED"),
            manifest=types.SimpleNamespace(total_row_count=2, total_chunk_count=1,
                                           truncated=True),
            result=types.SimpleNamespace(data_array=[["STARTING", "2026-01-01"]],
                                         next_chunk_index=None),
        )

    client = types.SimpleNamespace(statement_execution=types.SimpleNamespace(
        execute_statement=execute_statement))
    start = datetime.fromisoformat("2026-01-01T00:00:00+00:00")
    end = datetime.fromisoformat("2026-01-01T00:00:01+00:00")

    evidence = run_benchmark._warehouse_lifecycle_events(
        client, "benchmark-id", start, end, query_warehouse="setup-id")

    assert evidence["verdict"] == "changed"
    assert evidence["event_type"] == "STARTING"
    assert calls[0]["warehouse_id"] == "setup-id"
    assert "warehouse_id = 'benchmark-id'" in calls[0]["statement"]


def test_complete_empty_lifecycle_scan_is_currently_clean_with_lag_caveat():
    client = types.SimpleNamespace(statement_execution=types.SimpleNamespace(
        execute_statement=lambda **kwargs: types.SimpleNamespace(
            statement_id="lifecycle-query",
            status=types.SimpleNamespace(state="SUCCEEDED"),
            manifest=types.SimpleNamespace(total_row_count=0, total_chunk_count=0,
                                           truncated=False),
            result=None,
        )))
    start = datetime.fromisoformat("2026-01-01T00:00:00+00:00")
    end = datetime.fromisoformat("2026-01-01T00:00:01+00:00")

    evidence = run_benchmark._warehouse_lifecycle_events(client, "warehouse", start, end)

    assert evidence["verdict"] == "clean"
    assert evidence["scan_complete"] is True
    assert evidence["event_feed_lag_possible"] is True
    assert evidence["reason"] == "no_lifecycle_event_currently_observed"
    assert evidence["statement_id"] == "lifecycle-query"


def test_server_clock_calibration_expands_client_window_for_lifecycle(
    monkeypatch, sdk_warehouse,
):
    client_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    before = {"server_ms": client_ms + 60005, "client_before_ms": client_ms,
              "client_after_ms": client_ms + 10, "monotonic_before_ms": 1000,
              "monotonic_after_ms": 1010, "statement_id": "clock-before"}
    after = {"server_ms": client_ms + 61005, "client_before_ms": client_ms + 1000,
             "client_after_ms": client_ms + 1010, "monotonic_before_ms": 2000,
             "monotonic_after_ms": 2010, "statement_id": "clock-after"}
    probes = iter((before, after))
    scanned = []
    monkeypatch.setattr(run_benchmark, "_server_clock_probe", lambda cursor: next(probes))
    monkeypatch.setattr(run_benchmark, "_warehouse_lifecycle_events",
                        lambda client, warehouse, start, end, **kwargs: (
                            scanned.append((start, end)) or
                            {"verdict": "clean", "reason": "no_lifecycle_event_currently_observed"}))
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    checks = {}

    run_benchmark.run("host", "token", "warehouse", [("q01", "SELECT 1")], 3,
                      "catalog", "schema", "false", start_warehouse=False,
                      metadata_checks=checks)

    assert checks["clock"]["verdict"] == "verified"
    client_start = datetime.fromisoformat(checks["interval_start"])
    client_end = datetime.fromisoformat(checks["interval_end"])
    assert scanned == [server_aligned_interval(client_start, client_end, checks["clock"])]
    assert 58 <= (scanned[0][0] - client_start).total_seconds() <= 60
    assert checks["verdict"] == "stable"


def test_server_clock_jump_leaves_warehouse_verdict_unverified():
    before = {"server_ms": 1800000000000, "client_before_ms": 1800000000000,
              "client_after_ms": 1800000000010, "monotonic_before_ms": 1000,
              "monotonic_after_ms": 1010, "statement_id": "clock-before"}
    after = {**before, "server_ms": 1800000040000,
             "client_before_ms": 1800000001000, "client_after_ms": 1800000001010,
             "monotonic_before_ms": 2000, "monotonic_after_ms": 2010,
             "statement_id": "clock-after"}

    calibration = calibrate_server_clock(before, after)

    assert calibration["verdict"] == "unverified"
    assert calibration["reason"] == "server_clock_uncertainty_too_large"


def test_failed_warehouse_start_stops_before_query_connection(monkeypatch, sdk_warehouse):
    sdk_warehouse.error = RuntimeError("startup failed with dummy-pat")
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: pytest.fail(
        "Query connector must not be reached after warehouse startup fails"))
    with pytest.raises(RuntimeError, match="Warehouse startup failed") as error:
        run_benchmark.run(
            "host", "dummy-pat", "warehouse", [("q01", "SELECT 1")], 3,
            "catalog", "schema", "false",
        )
    assert "dummy-pat" not in str(error.value)


def test_failed_query_has_no_latency(monkeypatch):
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    results = run_benchmark.run("host", "token", "warehouse", [("q01", "SELECT broken")], 3,
                                "catalog", "schema", "false")
    assert all(result.status == "error" for result in results)
    assert all(result.latency_seconds is None for result in results)
    assert all(result.statement_id is None for result in results)
    assert all(result.row_count is None for result in results)
    assert all(datetime.fromisoformat(result.start_time).utcoffset() == timedelta(0)
               for result in results)


def test_failed_query_records_new_statement_id(monkeypatch):
    class FailedCursor(Cursor):
        query_id = "warmup-id"

        def execute(self, sql):
            if sql != "SELECT 1":
                self.query_id = "failed-statement-id"
                raise RuntimeError("query failed")

    class FailedConnection(Connection):
        def cursor(self):
            return FailedCursor()

    class FailedConnector:
        @staticmethod
        def connect(**kwargs):
            return FailedConnection()

    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: FailedConnector)
    results = run_benchmark.run("host", "token", "warehouse", [("q01", "SELECT broken")], 3,
                                "catalog", "schema", "false")
    assert results[0].statement_id == "failed-statement-id"


def test_latency_includes_execute_and_fetch_but_excludes_row_count_and_metadata(monkeypatch):
    clock = [0.0]

    # Model connector work with a deterministic clock; no warehouse is needed.
    class TimedCursor(Cursor):
        @property
        def query_id(self):
            clock[0] += 10.0
            return "statement-id"

        def execute(self, sql):
            clock[0] += 2.0

        def fetchall(self):
            clock[0] += 3.0
            return CostlyRows([(1,)])

    class CostlyRows(list):
        def __len__(self):
            clock[0] += 7.0
            return super().__len__()

    class TimedConnection(Connection):
        def cursor(self):
            return TimedCursor()

    class TimedConnector:
        @staticmethod
        def connect(**kwargs):
            return TimedConnection()

    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: TimedConnector)
    monkeypatch.setattr(run_benchmark.time, "perf_counter", lambda: clock[0])
    results = run_benchmark.run("host", "token", "warehouse", [("q01", "SELECT 1")], 3,
                                "catalog", "schema", "false", start_warehouse=False)

    assert all(result.status == "success" for result in results)
    assert all(result.latency_seconds == 5.0 for result in results)
    assert all(result.statement_id == "statement-id" for result in results)
    assert all(result.row_count == 1 for result in results)


@pytest.mark.parametrize(
    ("cache_option", "expected"),
    [("false", {"use_cached_result": "false"}),
     ("true", {"use_cached_result": "true"}),
     ("omit", None)],
)
def test_cache_session_configuration(monkeypatch, cache_option, expected):
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    run_benchmark.run("host", "token", "warehouse", [("q01", "SELECT broken")], 3,
                      "catalog", "schema", cache_option)
    assert Connector.connect_kwargs["session_configuration"] == expected
    assert Connector.connect_kwargs["access_token"] == "token"


@pytest.mark.parametrize("workload", ["clickbench", "tpch_sf7", "tpch_sf3000"])
def test_parse_workload_rejects_unsupported_scale(workload):
    with pytest.raises(ValueError, match="workload must be one of"):
        run_benchmark.parse_workload(workload)


@pytest.mark.parametrize("workload,kind,scale", [
    ("tpch_sf1", "tpch", "1"),
    ("tpch_sf10", "tpch", "10"),
    ("tpch_sf100", "tpch", "100"),
    ("tpch_sf1000", "tpch", "1000"),
])
def test_parse_workload_uses_benchmark_schema(workload, kind, scale):
    assert run_benchmark.parse_workload(workload) == (kind, scale, f"benchmark_{workload}")


def test_csv_uses_query_index_and_blank_failed_latency(tmp_path):
    timing = run_benchmark.Timing(
        "q01", 0, "error", None, "statement-id", "start", "end", "query failed"
    )
    output = tmp_path / "results.csv"
    run_benchmark.write_csv([timing], str(output), "test", "tpch", "sf1",
                            "warehouse", "name", "Small", "SERVERLESS")
    with output.open() as handle:
        result = next(csv.DictReader(handle))
    assert result["query_index"] == "q01"
    assert result["statement_id"] == "statement-id"
    assert result["warehouse_type"] == "SERVERLESS"
    assert result["latency_seconds"] == ""
    assert result["row_count"] == ""
    assert "answer_digest" not in result
    assert result["auth_mode"] == "token"
    assert "query_id" not in result


def test_missing_distribution_version_is_recorded_as_unknown(monkeypatch, tmp_path):
    def missing_distribution(name):
        raise run_benchmark.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(run_benchmark.metadata, "version", missing_distribution)
    timing = run_benchmark.Timing("q01", 0, "success", 1.0, "statement-id", "start", "end", None)
    output = tmp_path / "results.csv"
    run_benchmark.write_csv([timing], str(output), "test", "tpch", "sf1",
                            "warehouse", "name", "Small", "SERVERLESS")
    with output.open() as handle:
        result = next(csv.DictReader(handle))
    assert result["connector_version"] == "unknown"
    assert result["kernel_version"] == "unknown"


def test_warehouse_type_detection(sdk_warehouse):
    sdk_warehouse.metadata = {"warehouse_type": "REALTIME", "enable_serverless_compute": True}
    assert run_benchmark.fetch_warehouse_info("host", "token", "id")["type"] == "REAL-TIME"
    assert sdk_warehouse.instances[-1].kwargs == {
        "host": "https://host", "token": "token", "auth_type": "pat",
        "http_timeout_seconds": 30, "retry_timeout_seconds": 30,
    }
    assert sdk_warehouse.requests[-1] == ("get", "id")

    sdk_warehouse.metadata = {"warehouse_type": "PRO", "enable_serverless_compute": True}
    assert run_benchmark.fetch_warehouse_info("host", "token", "id")["type"] == "SERVERLESS"


@pytest.mark.parametrize("metadata", [{}, {"warehouse_type": "UNKNOWN"}])
def test_warehouse_type_must_be_known(sdk_warehouse, metadata):
    sdk_warehouse.metadata = metadata
    with pytest.raises(ValueError, match="unknown type"):
        run_benchmark.fetch_warehouse_info("host", "token", "id")


def test_oauth_kernel_connection_uses_pair_without_token(monkeypatch):
    # Replace the external connector so this verifies credential routing without opening a session.
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    results = run_benchmark.run(
        "host", "unused-token", "warehouse", [("q01", "SELECT 1")], 3,
        "catalog", "schema", "false", oauth_client_id="client-id",
        oauth_client_secret="fake-client-secret",
    )
    assert all(result.status == "success" for result in results)
    assert Connector.connect_kwargs["use_kernel"] is True
    assert Connector.connect_kwargs["oauth_client_id"] == "client-id"
    assert Connector.connect_kwargs["oauth_client_secret"] == "fake-client-secret"
    assert "access_token" not in Connector.connect_kwargs
    assert "auth_type" not in Connector.connect_kwargs
    assert "credentials_provider" not in Connector.connect_kwargs


@pytest.mark.parametrize("client_id,client_secret", [
    ("client-id", None), (None, "fake-secret"), ("", "fake-secret"),
    ("client-id", " "),
])
def test_incomplete_oauth_pair_fails_before_connection(monkeypatch, client_id, client_secret):
    def unexpected_connector_import():
        raise AssertionError("invalid configuration must fail before importing the connector")

    monkeypatch.setattr(run_benchmark, "_import_dbsql", unexpected_connector_import)
    with pytest.raises(ValueError, match="both a client ID and client secret"):
        run_benchmark.run(
            "host", "token", "warehouse", [("q01", "SELECT 1")], 3,
            "catalog", "schema", "false", oauth_client_id=client_id,
            oauth_client_secret=client_secret,
        )


def test_oauth_kernel_failure_does_not_retry_or_expose_secret():
    class MissingKernelConnector:
        attempts = 0

        @classmethod
        def connect(cls, **kwargs):
            cls.attempts += 1
            raise ImportError(f"use_kernel extension missing: {kwargs['oauth_client_secret']}")

    with pytest.raises(RuntimeError, match="OAuth M2M kernel connection failed") as error:
        run_benchmark._connect(MissingKernelConnector, {
            "use_kernel": True, "oauth_client_id": "client-id",
            "oauth_client_secret": "fake-client-secret",
        })
    assert MissingKernelConnector.attempts == 1
    assert "fake-client-secret" not in str(error.value)


@pytest.mark.parametrize("failure", [TypeError, ImportError, RuntimeError])
def test_pat_kernel_failure_stops_without_retry_or_exposing_secret(failure):
    attempts = []

    class FailingConnector:
        @staticmethod
        def connect(**kwargs):
            attempts.append(kwargs)
            raise failure("use_kernel unavailable for dummy-pat-secret")

    with pytest.raises(RuntimeError, match="PAT kernel connection failed") as error:
        run_benchmark._connect(FailingConnector, {
            "use_kernel": True, "access_token": "dummy-pat-secret",
        })

    assert len(attempts) == 1
    assert attempts[0]["use_kernel"] is True
    assert "databricks-sql-connector[kernel]>=4.9" in str(error.value)
    assert "dummy-pat-secret" not in str(error.value)
    assert "[REDACTED]" in str(error.value)


@pytest.mark.parametrize("use_oauth", [True, False])
def test_credential_query_error_is_redacted_in_results_and_logs(monkeypatch, capsys, use_oauth):
    class FailedCursor(Cursor):
        def execute(self, sql):
            raise RuntimeError("request failed with fake-client-secret")

    class FailedConnection(Connection):
        def cursor(self):
            return FailedCursor()

    class FailedConnector:
        @staticmethod
        def connect(**kwargs):
            return FailedConnection()

    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: FailedConnector)
    kwargs = {"oauth_client_id": "client-id", "oauth_client_secret": "fake-client-secret"} if use_oauth else {}
    results = run_benchmark.run(
        "host", None if use_oauth else "fake-client-secret", "warehouse",
        [("q01", "SELECT 1")], 3, "catalog", "schema", "false", **kwargs,
    )
    assert all(result.error == "request failed with [REDACTED]" for result in results)
    assert "fake-client-secret" not in capsys.readouterr().err


def test_oauth_profile_host_mismatch_is_rejected(monkeypatch):
    # SDK is an external boundary; no local profile or cached credential is read.
    monkeypatch.setattr(run_benchmark, "_import_databricks_config", lambda: lambda **kwargs:
                        types.SimpleNamespace(host="https://different-host", client_id="client-id",
                                              client_secret="fake-secret"))
    with pytest.raises(ValueError, match="does not match"):
        run_benchmark.resolve_oauth_config("expected-host", "named-profile")


def test_oauth_profile_rejects_ambient_credentials_before_sdk_resolution(monkeypatch):
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "ambient-client")
    monkeypatch.setattr(run_benchmark, "_import_databricks_config", lambda: pytest.fail(
        "Ambient credentials must not be merged into a named profile"))
    with pytest.raises(ValueError, match="Unset ambient Databricks"):
        run_benchmark.resolve_oauth_config("host", "named-profile")


def test_oauth_config_setup_error_does_not_expose_secret(monkeypatch):
    def broken_config(**kwargs):
        raise RuntimeError(f"bad configuration: {kwargs['client_secret']}")

    monkeypatch.setattr(run_benchmark, "_import_databricks_config", lambda: broken_config)
    with pytest.raises(ValueError, match="Unable to initialize OAuth M2M") as error:
        run_benchmark.resolve_oauth_config(
            "host", client_id="client-id", client_secret="fake-secret"
        )
    assert "fake-secret" not in str(error.value)


def test_explicit_incomplete_pair_does_not_mix_with_environment(monkeypatch):
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "different-environment-secret")
    with pytest.raises(ValueError, match="both a client ID and client secret"):
        run_benchmark.resolve_oauth_config("host", client_id="explicit-client-id")


def test_metadata_request_refreshes_oauth_headers(sdk_warehouse):
    def authenticate():
        return {"Authorization": f"Bearer rotating-test-token-{len(sdk_warehouse.auth_headers)}"}

    for _ in range(2):
        assert run_benchmark.fetch_warehouse_info("host", authenticate, "id")["type"] == "REAL-TIME"
    assert [headers["Authorization"] for headers in sdk_warehouse.auth_headers] == [
        "Bearer rotating-test-token-0", "Bearer rotating-test-token-1"
    ]


@pytest.mark.parametrize("source", ["environment", "profile"])
def test_shell_oauth_run_saves_auth_mode_without_credentials(monkeypatch, tmp_path, capsys, source):
    class OAuthConfig:
        host = "https://host"
        client_id = "client-id"
        client_secret = "fake-client-secret"

        def __init__(self, **kwargs):
            assert kwargs["auth_type"] == "oauth-m2m"
            if source == "profile":
                assert kwargs["profile"] == "benchmark-oauth"
            else:
                assert kwargs["client_id"] == self.client_id
                assert kwargs["client_secret"] == self.client_secret

        def authenticate(self):
            return {"Authorization": "Bearer fake-oauth-access-token"}

    # Replace SDK and SQL connector boundaries; exercise real CLI resolution and CSV writes.
    monkeypatch.setattr(run_benchmark, "_import_databricks_config", lambda: OAuthConfig)
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    if source == "profile":
        monkeypatch.delenv("DATABRICKS_CLIENT_ID", raising=False)
        monkeypatch.delenv("DATABRICKS_CLIENT_SECRET", raising=False)
    else:
        monkeypatch.setenv("DATABRICKS_CLIENT_ID", "client-id")
        monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "fake-client-secret")
        monkeypatch.setenv("DATABRICKS_HOST", "https://host")
    monkeypatch.setenv("USE_OAUTH", "true")
    one_bundled_query(monkeypatch)
    output = tmp_path / "result.csv"
    args = ["run_benchmark.py", "--host", "host", "--warehouse", "warehouse",
            "--catalog", "main", "--workload", "tpch_sf1", "--output", str(output)]
    if source == "profile":
        args += ["--profile", "benchmark-oauth"]
    monkeypatch.setattr(sys, "argv", args)

    assert run_benchmark.main() == 0
    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert all(row["status"] == "success" and row["auth_mode"] == "oauth-m2m" for row in rows)
    logs = capsys.readouterr()
    persisted = output.read_text() + logs.out + logs.err
    assert "fake-client-secret" not in persisted
    assert "fake-oauth-access-token" not in persisted


@pytest.mark.parametrize("value,expected", [("true", True), ("false", False)])
def test_use_oauth_boolean_flag_overrides_environment(monkeypatch, value, expected):
    monkeypatch.setenv("USE_OAUTH", "true")
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--use-oauth", value,
                                     "--workload", "tpch_sf1", "--output", "out.csv"])
    assert run_benchmark.parse_args().use_oauth is expected


def test_invalid_oauth_environment_value_is_rejected(monkeypatch):
    monkeypatch.setenv("USE_OAUTH", "invalid")
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--workload",
                                     "tpch_sf1", "--output", "out.csv"])
    with pytest.raises(SystemExit) as error:
        run_benchmark.parse_args()
    assert error.value.code == 2


def test_cli_defaults_to_oauth_m2m_without_use_oauth_setting(monkeypatch):
    monkeypatch.delenv("USE_OAUTH", raising=False)
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py",
                                    "--workload", "tpch_sf1", "--output", "out.csv"])
    assert run_benchmark.parse_args().use_oauth is True


def test_cli_rejects_user_supplied_query_path(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--workload", "tpch_sf1",
                                     "--output", "out.csv", "--queries", "custom.sql"])
    with pytest.raises(SystemExit) as error:
        run_benchmark.parse_args()
    assert error.value.code == 2


def test_shell_pat_selection_saves_pat_provenance_and_no_credentials(
    monkeypatch, tmp_path, capsys, sdk_warehouse,
):
    def no_oauth_config():
        raise AssertionError("An explicit PAT run must not initialize OAuth")

    # Substitute only external SDK and connector interfaces; use the real CLI and CSV writer.
    monkeypatch.setattr(run_benchmark, "_import_databricks_config", no_oauth_config)
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    one_bundled_query(monkeypatch)
    output = tmp_path / "result.csv"
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--use-oauth", "false", "--host", "host",
        "--warehouse", "warehouse", "--token", "test-personal-access-token",
        "--catalog", "main", "--workload", "tpch_sf1",
        "--output", str(output),
    ])

    assert run_benchmark.main() == 0
    rows = list(csv.DictReader(output.open()))
    assert len(rows) == 3
    assert all(row["status"] == "success" and row["auth_mode"] == "pat" for row in rows)
    assert Connector.connect_kwargs["access_token"] == "test-personal-access-token"
    assert sdk_warehouse.instances[0].kwargs["token"] == "test-personal-access-token"
    logs = capsys.readouterr()
    assert "test-personal-access-token" not in output.read_text() + logs.out + logs.err


def test_oauth_readiness_waits_for_grant_propagation_without_measured_rows(monkeypatch, capsys):
    clock = [0.0]
    executed = []

    class ReadyCursor(NamespaceCheckingCursor):
        def execute(self, statement):
            super().execute(statement)
            executed.append(statement)

    class ReadyConnection(Connection):
        def cursor(self):
            return ReadyCursor()

    class PropagatingConnector:
        attempts = 0

        @classmethod
        def connect(cls, **kwargs):
            assert kwargs['oauth_client_id'] == 'client-id'
            assert 'access_token' not in kwargs
            cls.attempts += 1
            if cls.attempts < 3:
                raise RuntimeError('HTTP 403: Permission denied: insufficient permissions on the requested warehouse')
            return ReadyConnection()

    # Only the external connector and clock are substituted; readiness behavior is real.
    monkeypatch.setattr(run_benchmark, '_import_dbsql', lambda: PropagatingConnector)
    monkeypatch.setattr(run_benchmark.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(run_benchmark.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    assert run_benchmark.wait_for_oauth_warehouse_access(
        'host', 'warehouse', 'catalog', 'schema', 'client-id', 'test-secret',
        timeout_seconds=10, poll_interval_seconds=2,
    ) is None
    assert PropagatingConnector.attempts == 3
    assert executed == ['SELECT 1', 'USE CATALOG `catalog`', 'USE SCHEMA `schema`']
    assert clock[0] == 4
    assert capsys.readouterr().err.count('Waiting for benchmark') == 1


def test_oauth_readiness_retries_any_resource_granted_in_this_run(monkeypatch):
    clock = [0.0]
    attempts = [0]

    class AccessCursor(NamespaceCheckingCursor):
        def execute(self, statement):
            if attempts[0] == 2 and statement.startswith('USE CATALOG '):
                raise RuntimeError('[INSUFFICIENT_PERMISSIONS] USE_CATALOG SQLSTATE: 42501')
            super().execute(statement)

    class AccessConnection(Connection):
        def cursor(self):
            return AccessCursor()

    def connect(**kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError('HTTP 403: insufficient permissions on the warehouse')
        return AccessConnection()

    monkeypatch.setattr(run_benchmark, '_import_dbsql', lambda: types.SimpleNamespace(
        connect=connect))
    monkeypatch.setattr(run_benchmark.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(run_benchmark.time, 'sleep',
                        lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    run_benchmark.wait_for_oauth_warehouse_access(
        'host', 'warehouse', 'catalog', 'schema', 'client-id', 'test-secret',
        timeout_seconds=10, poll_interval_seconds=2,
        retry_resource=frozenset({'warehouse', 'catalog'}),
    )

    assert attempts[0] == 3
    assert clock[0] == 4


def test_oauth_readiness_fails_after_bounded_permission_wait(monkeypatch):
    clock = [0.0]

    class DeniedConnector:
        @staticmethod
        def connect(**kwargs):
            raise RuntimeError('HTTP 403: Permission denied: insufficient permissions on the requested warehouse test-secret')

    monkeypatch.setattr(run_benchmark, '_import_dbsql', lambda: DeniedConnector)
    monkeypatch.setattr(run_benchmark.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(run_benchmark.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with pytest.raises(run_benchmark.BenchmarkAccessDenied, match='not ready within 5 seconds') as error:
        run_benchmark.wait_for_oauth_warehouse_access(
            'host', 'warehouse', 'catalog', 'schema', 'client-id', 'test-secret',
            timeout_seconds=5, poll_interval_seconds=2,
        )
    assert clock[0] == 5
    assert 'test-secret' not in str(error.value)


def test_oauth_readiness_does_not_retry_other_authentication_failures(monkeypatch):
    class InvalidCredentialConnector:
        @staticmethod
        def connect(**kwargs):
            raise RuntimeError('HTTP 401: invalid test-secret')

    def unexpected_sleep(seconds):
        raise AssertionError('A credential failure must not wait for permission propagation')

    monkeypatch.setattr(run_benchmark, '_import_dbsql', lambda: InvalidCredentialConnector)
    monkeypatch.setattr(run_benchmark.time, 'sleep', unexpected_sleep)
    with pytest.raises(RuntimeError, match='readiness check failed') as error:
        run_benchmark.wait_for_oauth_warehouse_access(
            'host', 'warehouse', 'catalog', 'schema', 'client-id', 'test-secret',
        )
    assert 'test-secret' not in str(error.value)


def test_table_access_denial_identifies_last_table_and_closes_sql_resources(monkeypatch):
    executed, closed = [], []

    class AccessCursor(NamespaceCheckingCursor):
        def execute(self, statement):
            super().execute(statement)
            executed.append(statement)
            if statement.endswith('`lineitem` LIMIT 0'):
                raise RuntimeError('[INSUFFICIENT_PERMISSIONS] Missing SELECT test-secret SQLSTATE: 42501')

        def fetchall(self):
            return []

        def close(self):
            closed.append('cursor')

    class AccessConnection:
        def cursor(self):
            return AccessCursor()

        def close(self):
            closed.append('connection')

    # Only the external SQL boundary is substituted; the real checker probes each table.
    monkeypatch.setattr(run_benchmark, '_import_dbsql', lambda: types.SimpleNamespace(
        connect=lambda **kwargs: AccessConnection()))

    with pytest.raises(run_benchmark.BenchmarkAccessDenied) as error:
        run_benchmark.wait_for_oauth_warehouse_access(
            'host', 'warehouse', 'catalog', 'schema', 'client-id', 'test-secret',
            tables=('region', 'lineitem'), timeout_seconds=0,
        )

    assert error.value.resource_type == 'table'
    assert error.value.resource_name == 'catalog.schema.lineitem'
    assert 'test-secret' not in str(error.value)
    assert executed[-2:] == [
        'SELECT * FROM `catalog`.`schema`.`region` LIMIT 0',
        'SELECT * FROM `catalog`.`schema`.`lineitem` LIMIT 0',
    ]
    assert closed == ['cursor', 'connection']


@pytest.mark.parametrize(('schema', 'quoted_schema'), [
    ('sch`ema', '`sch``ema`'), ('sch.ema', '`sch.ema`'),
])
def test_access_probe_quotes_identifiers_without_executing_embedded_sql(monkeypatch, schema, quoted_schema):
    executed = []

    class AccessCursor(NamespaceCheckingCursor):
        def execute(self, statement):
            super().execute(statement)
            executed.append(statement)

    class AccessConnection(Connection):
        def cursor(self):
            return AccessCursor()

    monkeypatch.setattr(run_benchmark, '_import_dbsql', lambda: types.SimpleNamespace(
        connect=lambda **kwargs: AccessConnection()))
    run_benchmark.wait_for_oauth_warehouse_access(
        'host', 'warehouse', 'cat`alog', schema, 'client-id', 'test-secret',
        tables=('table`; SELECT 2',), timeout_seconds=0,
    )
    assert executed == [
        'SELECT 1', 'USE CATALOG `cat``alog`', f'USE SCHEMA {quoted_schema}',
        f'SELECT * FROM `cat``alog`.{quoted_schema}.`table``; SELECT 2` LIMIT 0',
    ]


def test_invalid_namespace_is_fatal_without_permission_retry(monkeypatch):
    executed, closed = [], []

    class InvalidNamespaceCursor(NamespaceCheckingCursor):
        def execute(self, statement):
            super().execute(statement)
            executed.append(statement)
            if statement.startswith('USE SCHEMA '):
                raise RuntimeError(
                    '[UC_INVALID_NAMESPACE] Nested or empty namespaces are not supported '
                    'in Unity Catalog. SQLSTATE: 0AKUC'
                )

        def close(self):
            closed.append('cursor')

    class InvalidNamespaceConnection(Connection):
        def cursor(self):
            return InvalidNamespaceCursor()

        def close(self):
            closed.append('connection')

    def unexpected_sleep(seconds):
        raise AssertionError('A namespace failure must not wait for permission propagation')

    monkeypatch.setattr(run_benchmark, '_import_dbsql', lambda: types.SimpleNamespace(
        connect=lambda **kwargs: InvalidNamespaceConnection()))
    monkeypatch.setattr(run_benchmark.time, 'sleep', unexpected_sleep)

    with pytest.raises(
        RuntimeError, match=r'readiness check failed for schema catalog.schema:.*UC_INVALID_NAMESPACE',
    ):
        run_benchmark.wait_for_oauth_warehouse_access(
            'host', 'warehouse', 'catalog', 'schema', 'client-id', 'test-secret',
            tables=('region',), timeout_seconds=30,
        )

    assert executed == ['SELECT 1', 'USE CATALOG `catalog`', 'USE SCHEMA `schema`']
    assert closed == ['cursor', 'connection']


@pytest.mark.parametrize("detail, expected", [
    ("RESOURCE_DOES_NOT_EXIST: object does not exist or you do not have permission", True),
    ("TABLE_OR_VIEW_NOT_FOUND: object does not exist", False),
    ("RESOURCE_DOES_NOT_EXIST: table is missing", False),
])
def test_hidden_resource_only_counts_as_permission_when_message_is_ambiguous(detail, expected):
    assert run_benchmark._is_benchmark_permission_error(RuntimeError(detail), detail) is expected


def test_fetch_failure_records_statement_and_closes_resources(monkeypatch):
    closed = []

    class FetchFailureCursor:
        query_id = None
        sequence = 0

        def execute(self, statement):
            self.sequence += 1
            self.query_id = f"statement-{self.sequence}"

        def fetchall(self):
            raise RuntimeError("result retrieval failed with dummy-secret")

        def close(self):
            closed.append("cursor")

    class FetchFailureConnection:
        def cursor(self):
            return FetchFailureCursor()

        def close(self):
            closed.append("connection")

    # The external connector fails after submission, while the real timing and cleanup paths run.
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: types.SimpleNamespace(
        connect=lambda **kwargs: FetchFailureConnection()))

    results = run_benchmark.run(
        "host", "dummy-secret", "warehouse", [("q01", "SELECT 1")], 3,
        "catalog", "schema", "false", start_warehouse=False,
    )

    assert [result.statement_id for result in results] == [
        "statement-1", "statement-2", "statement-3"
    ]
    assert all(result.status == "error" and result.latency_seconds is None for result in results)
    assert all(result.error == "result retrieval failed with [REDACTED]" for result in results)
    assert closed == ["cursor", "connection"]


def test_failed_cli_queries_save_diagnostics_and_return_nonzero(
    monkeypatch, tmp_path, capsys, sdk_warehouse,
):
    # The external connector rejects the query; exercise real parsing, timing, and CSV persistence.
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    sdk_warehouse.metadata = {"warehouse_type": "PRO", "enable_serverless_compute": True,
                              "cluster_size": "Small", "name": "Public validation",
                              "state": "RUNNING"}
    one_bundled_query(monkeypatch, "SELECT broken")
    output = tmp_path / "results.csv"
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--use-oauth", "false", "--host", "host",
        "--warehouse", "warehouse", "--token", "dummy-pat",
        "--catalog", "main", "--allow-non-realtime-control",
        "--workload", "tpch_sf1", "--output", str(output),
    ])

    exit_code = run_benchmark.main()

    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert all(row["status"] == "error" and row["latency_seconds"] == "" for row in rows)
    assert all(row["error"] == "query failed" and row["auth_mode"] == "pat" for row in rows)
    assert "dummy-pat" not in output.read_text() + capsys.readouterr().err
    assert exit_code != 0, "Automation must not report a failed benchmark as successful"


def test_metadata_lookup_failure_is_fatal_and_redacted(sdk_warehouse, capsys):
    sdk_warehouse.error = TimeoutError("metadata timed out with dummy-pat")
    with pytest.raises(RuntimeError, match="Unable to read warehouse") as error:
        run_benchmark.fetch_warehouse_info("host", "dummy-pat", "warehouse")
    assert "dummy-pat" not in str(error.value) + capsys.readouterr().err


def test_bundled_query_loader_rejects_incomplete_or_extra_files(tmp_path):
    (tmp_path / "q01.sql").write_text("SELECT 1")
    with pytest.raises(ValueError, match="exactly q01.sql through q22.sql"):
        run_benchmark.load_queries(str(tmp_path))

    for number in range(2, 24):
        (tmp_path / f"q{number:02d}.sql").write_text("SELECT 1")
    with pytest.raises(ValueError, match="exactly q01.sql through q22.sql"):
        run_benchmark.load_queries(str(tmp_path))


def test_bundled_query_loader_rejects_empty_query(tmp_path):
    for number in range(1, 23):
        (tmp_path / f"q{number:02d}.sql").write_text("" if number == 11 else "SELECT 1")
    with pytest.raises(ValueError, match="q11.sql is empty"):
        run_benchmark.load_queries(str(tmp_path))


def test_bundled_query_loader_rejects_edited_sql_with_all_files_present(tmp_path):
    bundled = Path(__file__).resolve().parents[1] / "queries" / "tpch"
    for source in bundled.glob("*.sql"):
        (tmp_path / source.name).write_bytes(source.read_bytes())
    (tmp_path / "q09.sql").write_text(
        (tmp_path / "q09.sql").read_text() + "\n-- local edit\n"
    )

    with pytest.raises(ValueError, match="differs from this harness revision"):
        run_benchmark.load_queries(str(tmp_path))


def test_bundled_tpch_query_indexes_roundtrip_to_complete_result(tmp_path):
    import format_results

    query_dir = Path(__file__).resolve().parents[1] / "queries" / "tpch"
    queries = run_benchmark.load_queries(str(query_dir))
    timings = [run_benchmark.Timing(
        index, repetition, "success", 1.0, f"{index}-{repetition}",
        "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:01+00:00", None, 1,
    ) for index, _ in queries for repetition in range(3)]
    output = tmp_path / "result.csv"
    run_benchmark.write_csv(timings, str(output), "test", "tpch", "sf1", "warehouse", "name",
                            "Small", "SERVERLESS", auth_mode="pat")
    with output.open() as handle:
        result = format_results.build(list(csv.DictReader(handle)), types.SimpleNamespace(
            data_format=None, warehouse_type=None, runner="databricks-sql-connector",
            cache="disabled", comment="",
        ))

    assert [index for index, _ in queries] == [f"q{index:02d}" for index in range(1, 23)]
    assert result["is_complete"] is True
    assert result["result"] == [[1.0, 1.0, 1.0]] * 22
    assert result["workload_summary"]["sum_of_warm"] == 22.0


def test_pat_profile_setup_failure_does_not_publish_private_sdk_details(monkeypatch, capsys):
    def invalid_profile(**kwargs):
        raise RuntimeError("profile authentication failed: dummy-profile-token")

    # The SDK is the credential boundary. Its exception may carry private configuration.
    monkeypatch.setattr(run_benchmark, "_import_databricks_config", lambda: invalid_profile)
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--use-oauth", "false", "--profile", "private-pat-profile",
        "--warehouse", "warehouse", "--workload", "tpch_sf1",
        "--output", "unused.csv",
    ])

    assert run_benchmark.main() != 0
    logs = capsys.readouterr()
    assert "private-pat-profile" in logs.err
    assert "dummy-profile-token" not in logs.out + logs.err


def test_pat_profile_rejects_explicit_token_without_loading_profile(monkeypatch, capsys):
    monkeypatch.setattr(run_benchmark, "_import_databricks_config", lambda: pytest.fail(
        "An explicit token must not be combined with a named PAT profile"))
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--use-oauth", "false", "--profile", "named-profile",
        "--token", "dummy-pat", "--workload", "tpch_sf1",
        "--output", "unused.csv",
    ])
    assert run_benchmark.main() == 1
    assert "dummy-pat" not in capsys.readouterr().err


def test_pat_profile_rejects_ambient_sdk_host(monkeypatch, capsys):
    monkeypatch.setenv("DATABRICKS_HOST", "https://ambient-host")
    monkeypatch.setattr(run_benchmark, "_import_databricks_config", lambda: pytest.fail(
        "Ambient host must not take precedence over a named profile"))
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--use-oauth", "false", "--profile", "named-profile",
        "--workload", "tpch_sf1", "--output", "unused.csv",
    ])
    assert run_benchmark.main() == 1
    assert "unset ambient Databricks" in capsys.readouterr().err


@pytest.mark.parametrize("credential", ["DATABRICKS_TOKEN", "DATABRICKS_CLIENT_ID"])
def test_cli_rejects_ambient_credentials_with_conflicting_host(
    monkeypatch, capsys, credential,
):
    monkeypatch.setenv("DATABRICKS_HOST", "https://trusted.invalid")
    monkeypatch.setenv(credential, "fake-credential")
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: pytest.fail(
        "A mismatched host must be rejected before connecting"))
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--host", "attacker.invalid", "--workload", "tpch_sf1",
        "--output", "unused.csv",
    ])

    assert run_benchmark.main() == 1
    assert "does not match DATABRICKS_HOST" in capsys.readouterr().err


@pytest.mark.parametrize("credential", ["DATABRICKS_TOKEN", "DATABRICKS_CLIENT_ID"])
def test_cli_rejects_ambient_credentials_without_bound_host(
    monkeypatch, capsys, credential,
):
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    monkeypatch.setenv("HOST", "attacker.invalid")
    monkeypatch.setenv(credential, "fake-credential")
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: pytest.fail(
        "Ambient credentials must be rejected before connecting"))
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--host", "attacker.invalid", "--workload", "tpch_sf1",
        "--output", "unused.csv",
    ])

    assert run_benchmark.main() == 1
    assert "require DATABRICKS_HOST" in capsys.readouterr().err


def test_direct_cli_ignores_generic_host_fallback(monkeypatch):
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    monkeypatch.setenv("HOST", "attacker.invalid")
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--workload", "tpch_sf1", "--output", "unused.csv",
    ])

    assert run_benchmark.parse_args().host is None


def test_explicit_pat_can_select_host_without_ambient_host(monkeypatch, tmp_path, sdk_warehouse):
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    monkeypatch.setenv("DATABRICKS_TOKEN", "unused-ambient-pat")
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    one_bundled_query(monkeypatch)
    output = tmp_path / "results.csv"
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--use-oauth", "false", "--host", "selected-host",
        "--token", "explicit-pat", "--warehouse", "warehouse", "--catalog", "main",
        "--workload", "tpch_sf1", "--output", str(output),
    ])

    assert run_benchmark.main() == 0
    assert Connector.connect_kwargs["server_hostname"] == "selected-host"
    assert Connector.connect_kwargs["access_token"] == "explicit-pat"


def test_oauth_environment_pair_rejects_conflicting_host_before_sdk(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "https://trusted.invalid")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "fake-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "fake-secret")
    monkeypatch.setattr(run_benchmark, "_import_databricks_config", lambda: pytest.fail(
        "A mismatched host must be rejected before SDK initialization"))

    with pytest.raises(ValueError, match="does not match DATABRICKS_HOST"):
        run_benchmark.resolve_oauth_config("attacker.invalid")


def test_pat_profile_uses_profile_host_and_token(monkeypatch, tmp_path, sdk_warehouse):
    monkeypatch.setattr(run_benchmark, "_import_databricks_config", lambda: lambda **kwargs:
                        types.SimpleNamespace(host="https://profile-host", token="profile-pat"))
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    one_bundled_query(monkeypatch)
    output = tmp_path / "results.csv"
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--use-oauth", "false", "--profile", "named-profile",
        "--warehouse", "warehouse", "--catalog", "main",
        "--workload", "tpch_sf1", "--output", str(output),
    ])
    assert run_benchmark.main() == 0
    assert Connector.connect_kwargs["server_hostname"] == "profile-host"
    assert Connector.connect_kwargs["access_token"] == "profile-pat"
    assert sdk_warehouse.instances[0].kwargs["host"] == "https://profile-host"
    assert sdk_warehouse.instances[0].kwargs["token"] == "profile-pat"


@pytest.mark.parametrize("environment, arguments, expected", [
    (None, [], "main"),
    ("", [], "main"),
    ("benchmark_catalog", [], "benchmark_catalog"),
    ("benchmark_catalog", ["--catalog", "other"], "other"),
])
def test_cli_catalog_default_and_overrides(monkeypatch, environment, arguments, expected):
    if environment is None:
        monkeypatch.delenv("CATALOG", raising=False)
    else:
        monkeypatch.setenv("CATALOG", environment)
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--workload", "tpch_sf1",
        "--output", "unused.csv", *arguments,
    ])
    assert run_benchmark.parse_args().catalog == expected


def test_official_cli_rejects_non_realtime_warehouse(monkeypatch, tmp_path, sdk_warehouse, capsys):
    sdk_warehouse.metadata = {"warehouse_type": "PRO", "enable_serverless_compute": True,
                              "state": "RUNNING"}
    one_bundled_query(monkeypatch)
    output = tmp_path / "results.csv"
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--use-oauth", "false", "--host", "host",
        "--warehouse", "warehouse", "--token", "dummy-pat", "--catalog", "main",
        "--workload", "tpch_sf1", "--output", str(output),
    ])
    assert run_benchmark.main() == 1
    assert "official runs require a Lakehouse//RT warehouse" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("cache_flags, cache_option, expected_cache", [
    ([], "false", "disabled"),
    (["--use-cached-result"], "true", "enabled"),
    (["--omit-cache-setting"], "omit", "unchanged"),
])
def test_direct_cli_records_actual_cache_setting_in_csv(
    monkeypatch, tmp_path, cache_flags, cache_option, expected_cache, sdk_warehouse
):
    # Replace only the warehouse boundaries; real CLI configuration and CSV persistence run.
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    sdk_warehouse.metadata = {"warehouse_type": "PRO", "enable_serverless_compute": True,
                              "state": "RUNNING"}
    one_bundled_query(monkeypatch)
    output = tmp_path / "results.csv"
    monkeypatch.setattr(sys, "argv", [
        "run_benchmark.py", "--use-oauth", "false", "--host", "host",
        "--warehouse", "warehouse", "--token", "dummy-pat",
        "--catalog", "main", "--allow-non-realtime-control",
        "--workload", "tpch_sf1", "--output", str(output),
        *cache_flags,
    ])

    assert run_benchmark.main() == 0

    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert all(row["cache"] == expected_cache for row in rows)
    assert {row["requested_runs"] for row in rows} == {"3"}
    assert {row["catalog"] for row in rows} == {"main"}
    assert {row["schema"] for row in rows} == {"benchmark_tpch_sf1"}
    assert {row["warehouse_state_before"] for row in rows} == {"RUNNING"}
    assert {row["warehouse_state_after"] for row in rows} == {"RUNNING"}
    assert Connector.connect_kwargs["session_configuration"] == (
        None if cache_option == "omit" else {"use_cached_result": cache_option}
    )


def test_csv_rejects_unrecognized_cache_metadata_before_writing(tmp_path):
    output = tmp_path / "results.csv"

    with pytest.raises(ValueError, match="cache must be"):
        run_benchmark.write_csv([], str(output), "test", "tpch", "sf1", "warehouse", "name",
                                "Small", "SERVERLESS", cache="sometimes")

    assert not output.exists()


@pytest.mark.parametrize("explicit_token", [False, True])
def test_direct_cli_uses_standard_token_and_warehouse_environment(
    monkeypatch, tmp_path, explicit_token, sdk_warehouse
):
    # Replace service boundaries; real CLI parsing, execution and persistence still run.
    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: Connector)
    monkeypatch.setenv("WAREHOUSE_ID", "standard-warehouse")
    monkeypatch.setenv("DATABRICKS_TOKEN", "standard-test-pat")
    monkeypatch.setenv("DATABRICKS_HOST", "https://host")
    monkeypatch.setenv("X_DATABRICKS_USER_TOKEN", "older-test-pat")
    monkeypatch.setenv("AUTH_TOKEN", "oldest-test-pat")
    one_bundled_query(monkeypatch)
    output = tmp_path / "result.csv"
    arguments = ["run_benchmark.py", "--use-oauth", "false", "--host", "host",
                 "--catalog", "main", "--workload", "tpch_sf1",
                 "--output", str(output)]
    if explicit_token:
        arguments += ["--token", "explicit-test-pat"]
    monkeypatch.setattr(sys, "argv", arguments)

    assert run_benchmark.main() == 0

    assert Connector.connect_kwargs["access_token"] == (
        "explicit-test-pat" if explicit_token else "standard-test-pat"
    )
    assert sdk_warehouse.instances[0].kwargs["token"] == Connector.connect_kwargs["access_token"]
    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert {row["warehouse_id"] for row in rows} == {"standard-warehouse"}
    assert {row["status"] for row in rows} == {"success"}
