#!/usr/bin/env python3
"""
Run a benchmark on a Lakehouse//RT warehouse and record per-query timings.

Primary metric is **client wall-clock latency**: time from submitting the query on the
databricks-sql-connector cursor until `fetchall()` returns, measured on the client. The
connector's statement identifier is captured for every execution when available (so a run can be
traced back to the server later).
Returned row counts are recorded after the timed interval for consistency checks
across repetitions.

Queries run one at a time, with at least three `--runs` repetitions each.
The harness does not reset warehouse or data-cache state between queries or repetitions.
Results are written as CSV.

Queries come from the bundled TPC-H workload directory. The CLI does not accept
user-supplied SQL files or directories.

Workload (--workload): one combined value; the default schema is benchmark_<workload> —
  tpch_sf1 | tpch_sf10 | tpch_sf100 | tpch_sf1000.

Connector: the databricks-sql-connector with the kernel client (`use_kernel=True`, the path that
supports Lakehouse//RT — install `databricks-sql-connector[kernel]`).

Cache: result reuse is disabled by default. --use-cached-result enables it;
--omit-cache-setting sends no cache setting for a diagnostic run.

Auth: OAuth machine-to-machine (M2M) is the default. Shell runs reuse a service principal
client ID/OAuth secret pair from a named profile or the standard client credential environment
variables. The kernel acquires and refreshes OAuth tokens. Use `--use-oauth false` for a
personal access token (PAT), supplied with `--token` or a named PAT-based profile.
The notebook can create and save a benchmark service principal or reuse existing credentials.

Environment variables (flag fallbacks):
  HOST / DATABRICKS_HOST                     workspace host
  DATABRICKS_TOKEN                          personal access token (PAT runs)
  X_DATABRICKS_USER_TOKEN / AUTH_TOKEN      older PAT variable names
  USE_OAUTH                                 true or false (default: true)
  DATABRICKS_CLIENT_ID / DATABRICKS_CLIENT_SECRET  OAuth M2M credentials
  WAREHOUSE_ID                              Lakehouse//RT warehouse id
  CATALOG                                   catalog containing benchmark tables

Example:
  ./run_benchmark.py --workload tpch_sf100 \\
      --warehouse <id> --catalog <catalog> --runs 3 --output results/tpch_sf100.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from importlib import metadata
from typing import Callable, List, NamedTuple, Optional, Tuple, Union
from urllib.parse import urlsplit
from uuid import uuid4

if __package__:
    from .clock_alignment import calibrate_server_clock, server_aligned_interval
else:
    from clock_alignment import calibrate_server_clock, server_aligned_interval


class Timing(NamedTuple):
    query_index: str
    repetition: int
    status: str                    # "success" | "error"
    latency_seconds: Optional[float]  # client wall-clock; None when execution fails
    statement_id: Optional[str]
    start_time: str
    end_time: str
    error: Optional[str]
    row_count: Optional[int] = None


def _normalize_host(host: Optional[str]) -> str:
    """Return a bare HTTPS workspace host without accepting a URL path or user info."""
    value = (host or "").strip()
    if not value:
        return ""
    try:
        parsed = urlsplit(value if "://" in value else f"https://{value}")
        port = parsed.port
    except ValueError:
        raise ValueError("Workspace host must be a valid HTTPS hostname") from None
    if port == 0:
        raise ValueError("Workspace host must use a valid HTTPS port")
    if (parsed.scheme != "https" or not parsed.hostname or "@" in parsed.netloc
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment
            or any(character.isspace() for character in value)):
        raise ValueError("Workspace host must be a bare hostname or HTTPS URL without a path")
    hostname = parsed.hostname.lower()
    if not re.fullmatch(r"[a-z0-9.:-]+", hostname):
        raise ValueError("Workspace host must be a valid HTTPS hostname")
    if ":" in hostname:
        hostname = f"[{hostname}]"
    return f"{hostname}:{port}" if port and port != 443 else hostname


def _import_databricks_config():
    from databricks.sdk.core import Config
    return Config


def _import_workspace_client():
    from databricks.sdk import WorkspaceClient
    return WorkspaceClient


def _import_workspace_config():
    return _import_databricks_config()


def _workspace_client(host: str, auth: Union[str, Callable[[], dict], None], *,
                      oauth_client_id: Optional[str] = None,
                      oauth_client_secret: Optional[str] = None):
    """Use the selected benchmark identity for warehouse control and metadata."""
    normalized_host = _normalize_host(host)
    if not normalized_host:
        raise ValueError("A workspace host is required")
    kwargs = {"host": f"https://{normalized_host}"}
    if oauth_client_id is not None or oauth_client_secret is not None:
        _validate_oauth_pair(oauth_client_id, oauth_client_secret)
        kwargs.update(client_id=oauth_client_id, client_secret=oauth_client_secret,
                      auth_type="oauth-m2m")
    elif isinstance(auth, str) and auth:
        kwargs.update(token=auth, auth_type="pat")
    elif callable(auth):
        # The notebook passes Config.authenticate. Preserve its token refresh while letting
        # the SDK handle HTTP, retries, and error translation. No ambient identity is selected.
        def selected_credentials(_config):
            return auth

        selected_credentials.auth_type = lambda: "benchmark-selected"
        kwargs.update(credentials_strategy=selected_credentials, auth_type="benchmark-selected")
    else:
        raise ValueError("A token or OAuth M2M credential pair is required")
    # Recent SDKs discover host metadata when Config is initialized. Bound both that
    # probe and the later warehouse API calls when a workspace host is unavailable.
    config = _import_workspace_config()(**kwargs, http_timeout_seconds=30,
                                        retry_timeout_seconds=30)
    return _import_workspace_client()(config=config)


def _profile_environment_conflicts() -> List[str]:
    """These SDK inputs would take precedence over values in a named profile."""
    names = ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "DATABRICKS_CLIENT_ID",
             "DATABRICKS_CLIENT_SECRET")
    return [name for name in names if os.getenv(name)]


def _ambient_credentials_present() -> bool:
    return any(os.getenv(name) for name in (
        "DATABRICKS_TOKEN", "X_DATABRICKS_USER_TOKEN", "AUTH_TOKEN",
        "DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET",
    ))


def _check_ambient_host(host: Optional[str], *, explicit_credentials: bool = False) -> None:
    """Keep ambient credentials bound to their selected workspace host."""
    if explicit_credentials or not _ambient_credentials_present():
        return
    configured_host = os.getenv("DATABRICKS_HOST")
    if not configured_host:
        raise ValueError("Ambient Databricks credentials require DATABRICKS_HOST")
    if _normalize_host(host) != _normalize_host(configured_host):
        raise ValueError("Workspace host does not match DATABRICKS_HOST for ambient credentials")


def _validate_oauth_pair(client_id: Optional[str], client_secret: Optional[str]) -> None:
    if not isinstance(client_id, str) or not client_id.strip():
        raise ValueError("OAuth M2M requires both a client ID and client secret")
    if not isinstance(client_secret, str) or not client_secret.strip():
        raise ValueError("OAuth M2M requires both a client ID and client secret")


def resolve_oauth_config(host: Optional[str] = None, profile: Optional[str] = None, *,
                         client_id: Optional[str] = None,
                         client_secret: Optional[str] = None):
    """Resolve native M2M credentials and refreshable REST authentication without a default profile.

    Notebook callers supply a pair loaded from Databricks secrets. Shell callers select an
    explicit M2M profile or supply DATABRICKS_CLIENT_ID and DATABRICKS_CLIENT_SECRET.
    """
    normalized_host = _normalize_host(host)
    if profile and (client_id is not None or client_secret is not None):
        raise ValueError("Select either an OAuth M2M profile or an explicit client credential pair")
    if profile and _profile_environment_conflicts():
        raise ValueError("Unset ambient Databricks host and credentials before selecting an OAuth M2M profile")
    if not profile and client_id is None and client_secret is None:
        _check_ambient_host(host)
    config_kwargs = {"auth_type": "oauth-m2m"}
    if profile:
        config_kwargs["profile"] = profile
    else:
        if client_id is None and client_secret is None:
            client_id = os.getenv("DATABRICKS_CLIENT_ID")
            client_secret = os.getenv("DATABRICKS_CLIENT_SECRET")
        _validate_oauth_pair(client_id, client_secret)
        if not normalized_host:
            raise ValueError("OAuth M2M requires a workspace host")
        config_kwargs.update(host=f"https://{normalized_host}", client_id=client_id,
                             client_secret=client_secret)
    try:
        config = _import_databricks_config()(**config_kwargs)
    except Exception:
        # SDK setup errors can include configuration values. Keep credentials out of notebook logs.
        raise ValueError(
            "Unable to initialize OAuth M2M; check the host and credential configuration"
        ) from None
    _validate_oauth_pair(config.client_id, config.client_secret)
    config_host = _normalize_host(config.host)
    if not config_host:
        raise ValueError("OAuth M2M configuration requires a workspace host")
    if normalized_host and normalized_host != config_host:
        raise ValueError("Workspace host does not match the selected OAuth M2M profile")
    return config


def _redact_secret(message: str, secret: Optional[str]) -> str:
    return message.replace(secret, "[REDACTED]") if secret else message


def _distribution_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def parse_workload(value: str) -> Tuple[str, Optional[str], str]:
    """Split the combined workload value into (kind, scale, default_schema).

    'tpch_sf<N>'  -> ('tpch',       '<N>', 'benchmark_tpch_sf<N>')  (N in 1/10/100/1000)
    The benchmark_ prefix separates benchmark tables from other workload schemas."""
    v = (value or "").strip()
    m = re.fullmatch(r"tpch_sf(1|10|100|1000)", v)
    if m:
        return "tpch", m.group(1), f"benchmark_{v}"
    raise ValueError(
        f"workload must be one of tpch_sf1|tpch_sf10|tpch_sf100|tpch_sf1000 (got {value!r})"
    )


def make_test_id(workload: str, scale: Optional[str]) -> str:
    """Timestamped ID with a UUID suffix to keep concurrent runs' result files distinct."""
    now = datetime.now(timezone.utc)
    ts = now.strftime("%Y%m%d_%H%M%S_") + f"{now.microsecond // 1000:03d}"
    prefix = f"{workload}_{scale}" if scale else workload
    return f"{prefix}_{ts}_{uuid4().hex}"


CANONICAL_TPCH_SQL_SHA256 = (
    "3ca941cf2e4eb29a04dbf43c094a311076bfd6c459e6e6b00ed2e5531f6a630c"
)


def load_queries(path: str) -> List[tuple]:
    """Load the unchanged 22-query TPC-H bundle shipped with this revision."""
    if not os.path.isdir(path):
        raise ValueError("The TPC-H workload must be a directory of bundled SQL files")
    expected = tuple(f"q{i:02d}.sql" for i in range(1, 23))
    actual = tuple(sorted(name for name in os.listdir(path) if name.endswith(".sql")))
    if actual != expected:
        raise ValueError("The bundled TPC-H workload requires exactly q01.sql through q22.sql")
    queries = []
    for filename in expected:
        with open(os.path.join(path, filename), encoding="utf-8") as source:
            sql = source.read().strip().rstrip(";").strip()
        if not sql:
            raise ValueError(f"The bundled TPC-H query {filename} is empty")
        queries.append((filename[:-4], sql))
    digest = hashlib.sha256(
        "\0".join(f"{name}\0{sql}" for name, sql in queries).encode("utf-8")
    ).hexdigest()
    if digest != CANONICAL_TPCH_SQL_SHA256:
        raise ValueError("Bundled TPC-H SQL differs from this harness revision")
    return queries


def prepare_queries_for_scale(queries: List[tuple], kind: str,
                              scale: Optional[str]) -> List[tuple]:
    """Validate the workload scale without changing the bundled SQL."""
    if kind != "tpch" or scale not in ("1", "10", "100", "1000"):
        raise ValueError("A supported TPC-H scale is required to prepare queries")
    return list(queries)


def _warehouse_snapshot(info, warehouse_id: str) -> dict:
    """Normalize the fields needed to verify the measured warehouse configuration."""
    raw_type_value = getattr(info, "warehouse_type", None)
    raw_type = str(getattr(raw_type_value, "value", raw_type_value) or "").upper()
    if raw_type == "REALTIME":
        detected_type = "REAL-TIME"
    elif raw_type in ("PRO", "CLASSIC"):
        detected_type = ("SERVERLESS" if getattr(info, "enable_serverless_compute", None) is True
                         else raw_type)
    else:
        raise ValueError(f"Warehouse {warehouse_id} has an unknown type; benchmark metadata is required")
    state_value = getattr(info, "state", None)
    state = str(getattr(state_value, "value", state_value) or "").upper()
    return {"name": getattr(info, "name", None) or "",
            "size": getattr(info, "cluster_size", None) or "",
            "type": detected_type, "state": state}


def fetch_warehouse_info(host: str, token: Union[str, Callable[[], dict]], warehouse_id: str) -> dict:
    """Read verified warehouse metadata through the SDK with the selected identity."""
    try:
        client = _workspace_client(host, token)
        info = client.warehouses.get(warehouse_id)
    except Exception:
        # SDK exceptions may contain bearer tokens or client configuration.
        raise RuntimeError(
            f"Unable to read warehouse {warehouse_id}; check the selected credentials and access"
        ) from None
    return _warehouse_snapshot(info, warehouse_id)


def _record_warehouse_snapshot(checks: dict, boundary: str, client, warehouse: str) -> None:
    """Keep an SDK read failure diagnostic without discarding measured query rows."""
    try:
        checks[boundary] = _warehouse_snapshot(client.warehouses.get(warehouse), warehouse)
    except Exception:
        checks[boundary] = {"name": "", "size": "", "type": "", "state": ""}


def _server_clock_probe(cursor) -> Optional[dict]:
    """Sample server time outside timed queries and bound client clock offset."""
    client_before_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    monotonic_before_ms = int(time.monotonic() * 1000)
    try:
        cursor.execute("SELECT unix_millis(current_timestamp())")
        rows = cursor.fetchall()
        client_after_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        monotonic_after_ms = int(time.monotonic() * 1000)
        if not rows or len(rows) != 1 or len(rows[0]) != 1:
            return None
        server_ms = int(rows[0][0])
        statement_id = getattr(cursor, "query_id", None)
        if not isinstance(statement_id, str) or not statement_id:
            return None
        return {"server_ms": server_ms, "client_before_ms": client_before_ms,
                "client_after_ms": client_after_ms,
                "monotonic_before_ms": monotonic_before_ms,
                "monotonic_after_ms": monotonic_after_ms,
                "statement_id": statement_id}
    except Exception:
        # A failed probe invalidates stability evidence; measured rows remain available.
        return None


def _warehouse_lifecycle_events(client, warehouse: str, start: datetime,
                                end: datetime, *, query_warehouse: Optional[str] = None) -> dict:
    """Look for lifecycle changes in the measured interval, outside timed SQL.

    A complete empty scan is useful current evidence, though event publication
    can lag. Preserve that limitation with the result.
    """
    query_warehouse = query_warehouse or warehouse
    evidence = {"source": "system.compute.warehouse_events", "warehouse_id": warehouse,
                "query_warehouse_id": query_warehouse,
                "start_time": start.isoformat(), "end_time": end.isoformat(),
                "scan_complete": False, "event_feed_lag_possible": True,
                "verdict": "unverified", "reason": "warehouse_event_history_unavailable"}
    if (not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", warehouse)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", query_warehouse)
            or start.tzinfo is None or end.tzinfo is None or end < start):
        evidence["reason"] = "warehouse_event_interval_invalid"
        return evidence
    start_ms = int(start.astimezone(timezone.utc).timestamp() * 1000)
    end_ms = int(end.astimezone(timezone.utc).timestamp() * 1000)
    statement = (
        "SELECT event_type, event_time FROM system.compute.warehouse_events "
        f"WHERE warehouse_id = '{warehouse}' "
        f"AND event_time >= timestamp_millis({start_ms}) "
        f"AND event_time < timestamp_millis({end_ms + 1}) "
        "ORDER BY event_time LIMIT 1"
    )
    try:
        response = client.statement_execution.execute_statement(
            statement=statement, warehouse_id=query_warehouse, row_limit=1,
            wait_timeout="50s",
        )
        statement_id = getattr(response, "statement_id", None)
        if isinstance(statement_id, str) and statement_id:
            evidence["statement_id"] = statement_id
        state_value = getattr(getattr(response, "status", None), "state", None)
        state = str(getattr(state_value, "value", state_value) or "").upper()
        if state in ("PENDING", "RUNNING") and getattr(response, "statement_id", None):
            try:
                client.statement_execution.cancel_execution(response.statement_id)
            except Exception:
                pass
        result = getattr(response, "result", None)
        manifest = getattr(response, "manifest", None)
        rows = getattr(result, "data_array", None)
        total_rows = getattr(manifest, "total_row_count", None)
        if state != "SUCCEEDED" or manifest is None:
            evidence["reason"] = "warehouse_event_history_incomplete"
            return evidence
    except Exception:
        # SDK errors may contain credentials or statement details. Save no exception text.
        return evidence
    evidence["checked_at"] = datetime.now(timezone.utc).isoformat()
    if rows and rows[0]:
        evidence.update(verdict="changed", reason="warehouse_lifecycle_event_observed",
                        event_type=str(rows[0][0]))
    elif (total_rows == 0 and rows in (None, [])
          and getattr(manifest, "truncated", None) is not True
          and getattr(result, "next_chunk_index", None) is None):
        evidence.update(verdict="clean", scan_complete=True,
                        reason="no_lifecycle_event_currently_observed")
    else:
        evidence["reason"] = "warehouse_event_history_incomplete"
    return evidence


def _finish_warehouse_checks(checks: dict) -> None:
    before, after = checks.get("before") or {}, checks.get("after") or {}
    fields = ("state", "type", "size")
    if any(not before.get(field) or not after.get(field) for field in fields):
        checks.update(verdict="unverified", reason="warehouse_boundary_metadata_unavailable")
    elif any(before[field] != after[field] for field in fields):
        checks.update(verdict="changed", reason="warehouse_state_type_or_size_changed")
    elif before["state"] != "RUNNING":
        checks.update(verdict="changed", reason="warehouse_not_running_at_measurement_boundary")
    elif (checks.get("lifecycle") or {}).get("verdict") == "changed":
        checks.update(verdict="changed", reason="warehouse_lifecycle_event_observed")
    elif (checks.get("lifecycle") or {}).get("verdict") != "clean":
        checks.update(verdict="unverified", reason="warehouse_lifecycle_interval_unverified")
    else:
        checks.update(verdict="stable", reason="warehouse_boundaries_and_lifecycle_stable")


def _import_dbsql():
    """Find the installed SQL connector even when a notebook preloads the parent package."""
    import importlib.util
    from pathlib import Path
    import site

    roots = [Path(path).resolve() for path in site.getsitepackages()]
    if site.ENABLE_USER_SITE:
        roots.append(Path(site.getusersitepackages()).resolve())
    distribution = metadata.distribution("databricks-sql-connector")
    root = Path(distribution.locate_file("")).resolve()
    origin = (root / "databricks/sql/__init__.py").resolve()
    if root not in roots or not origin.is_relative_to(root) or not origin.is_file():
        raise ImportError("The SQL connector must be installed in a Python site-packages directory")

    import databricks
    namespace = str(origin.parent.parent)
    databricks.__path__ = [namespace, *(p for p in databricks.__path__ if p != namespace)]
    spec = importlib.util.find_spec("databricks.sql")
    if spec is None or not spec.origin or Path(spec.origin).resolve() != origin:
        raise ImportError("The loaded SQL module does not match the installed connector")
    return importlib.import_module("databricks.sql")


def connect_setup_warehouse(dbsql, host, warehouse_id, workspace_client, **options):
    """Use the notebook identity for writable setup, outside the measured kernel path."""
    def credentials_provider():
        return workspace_client.config.authenticate

    return dbsql.connect(
        server_hostname=_normalize_host(host),
        http_path=f"/sql/1.0/warehouses/{warehouse_id}",
        credentials_provider=credentials_provider,
        use_kernel=False,
        **options,
    )


def _connect(dbsql, connect_kwargs: dict):
    """Connect through the kernel required by Lakehouse//RT for either authentication method."""
    kwargs = dict(connect_kwargs)
    oauth_secret = kwargs.get("oauth_client_secret")
    secret = oauth_secret if oauth_secret is not None else kwargs.get("access_token")
    auth_label = "OAuth M2M" if oauth_secret is not None else "PAT"
    try:
        return dbsql.connect(**kwargs)
    except Exception as error:
        detail = _redact_secret(str(error), secret)
        raise RuntimeError(
            f"{auth_label} kernel connection failed; install databricks-sql-connector[kernel]>=4.9 "
            f"and check credentials and access: {detail}"
        ) from None


class BenchmarkAccessDenied(PermissionError):
    """Identify the resource whose effective SQL permissions are missing."""

    def __init__(self, resource_type: str, resource_name: str, detail: str):
        self.resource_type = resource_type
        self.resource_name = resource_name
        super().__init__(f"Benchmark OAuth access denied on {resource_type} {resource_name}: {detail}")


def _is_benchmark_permission_error(error: Exception, detail: str) -> bool:
    lowered = detail.lower()
    # Invalid credentials must fail without attempting resource permission changes.
    if re.search(r"\b401\b", detail) or "invalid_client" in lowered or "unauthenticated" in lowered:
        return False
    # Some SQL endpoints hide a resource from principals that lack access. Treat only
    # explicitly ambiguous wording as a grant candidate; a plain NOT_FOUND is a typo
    # or missing table until proven otherwise.
    hidden_resource = any(phrase in lowered for phrase in (
        "does not exist or you do not have permission",
        "does not exist or you do not have permissions",
        "not found or you do not have permission",
        "not found or you do not have permissions",
        "cannot be found or you do not have permission",
        "cannot be found or you do not have permissions",
    ))
    return (
        getattr(error, "sqlstate", None) == "42501"
        or getattr(error, "error_code", None) in {
            "PERMISSION_DENIED", "INSUFFICIENT_PERMISSIONS", "INSUFFICIENT_PRIVILEGES",
        }
        or bool(re.search(r"\b(?:403|42501)\b", detail))
        or any(marker in lowered for marker in (
            "permission_denied", "insufficient_permissions", "insufficient_privileges",
            "permission denied", "insufficient permissions", "insufficient privileges",
        ))
        or hidden_resource
    )


def wait_for_oauth_warehouse_access(
    host: str, warehouse: str, catalog: Optional[str], schema: Optional[str],
    oauth_client_id: str, oauth_client_secret: str, *,
    timeout_seconds: float = 300, poll_interval_seconds: float = 15,
    tables: Tuple[str, ...] = (),
    retry_resource: Optional[Union[str, frozenset[str]]] = None,
) -> None:
    """Verify effective warehouse and data access as the selected OAuth principal.

    A zero timeout performs one check before any grants. Table probes authorize
    reads without scanning data. All checks stay outside measured latency.
    """
    _validate_oauth_pair(oauth_client_id, oauth_client_secret)
    if timeout_seconds < 0 or poll_interval_seconds <= 0:
        raise ValueError("OAuth access timeout must be nonnegative and poll interval positive")
    valid_resources = {"warehouse", "catalog", "schema"}
    if retry_resource is None:
        retry_resources = None
    elif isinstance(retry_resource, str):
        retry_resources = {retry_resource}
    elif isinstance(retry_resource, frozenset):
        retry_resources = set(retry_resource)
    else:
        raise ValueError("Unsupported resource for OAuth permission propagation")
    if retry_resources is not None and not retry_resources <= valid_resources:
        raise ValueError("Unsupported resource for OAuth permission propagation")
    if tables and not schema:
        raise ValueError("A schema is required to check benchmark table access")
    if any(not isinstance(table, str) or not table.strip() for table in tables):
        raise ValueError("Benchmark table names must be nonempty strings")

    def quote(name: str) -> str:
        return "`" + name.replace("`", "``") + "`"

    dbsql = _import_dbsql()
    deadline = time.monotonic() + timeout_seconds
    announced = False
    while True:
        resource_type, resource_name = "warehouse", warehouse
        try:
            connection = _connect(dbsql, {
                "server_hostname": host, "http_path": f"/sql/1.0/warehouses/{warehouse}",
                "use_kernel": True,
                "session_configuration": {"use_cached_result": "false"},
                "oauth_client_id": oauth_client_id, "oauth_client_secret": oauth_client_secret,
            })
            try:
                cursor = connection.cursor()
                try:
                    cursor.execute("SELECT 1")
                    cursor.fetchall()
                    if catalog:
                        resource_type, resource_name = "catalog", catalog
                        cursor.execute(f"USE CATALOG {quote(catalog)}")
                    namespace = ".".join(quote(part) for part in (catalog, schema) if part)
                    if schema:
                        resource_type = "schema"
                        resource_name = ".".join(part for part in (catalog, schema) if part)
                        # Lakehouse//RT requires one schema identifier within the selected catalog.
                        cursor.execute(f"USE SCHEMA {quote(schema)}")
                    for table in tables:
                        resource_type = "table"
                        resource_name = ".".join(part for part in (catalog, schema, table) if part)
                        cursor.execute(f"SELECT * FROM {namespace}.{quote(table)} LIMIT 0")
                        cursor.fetchall()
                finally:
                    cursor.close()
            finally:
                connection.close()
            return
        except Exception as error:
            detail = _redact_secret(str(error), oauth_client_secret)
            if not _is_benchmark_permission_error(error, detail):
                raise RuntimeError(
                    f"OAuth readiness check failed for {resource_type} {resource_name}: {detail}"
                ) from None
            remaining = deadline - time.monotonic()
            grant_resource = "schema" if resource_type == "table" else resource_type
            if remaining <= 0 or (retry_resources is not None
                                  and grant_resource not in retry_resources):
                permission = {
                    "warehouse": "CAN_USE", "catalog": "USE_CATALOG",
                    "schema": "USE_SCHEMA", "table": "SELECT",
                }[resource_type]
                waited = (f"Access was not ready within {timeout_seconds:g} seconds. "
                          if timeout_seconds > 0 and remaining <= 0 else "")
                raise BenchmarkAccessDenied(
                    resource_type, resource_name,
                    f"{waited}The selected principal needs {permission}: {detail}",
                ) from None
            if not announced:
                print("Waiting for benchmark service-principal permissions to become available...",
                      file=sys.stderr)
                announced = True
            time.sleep(min(poll_interval_seconds, remaining))


def run(
    host: str, token: Optional[str], warehouse: str, queries: List[tuple],
    runs: int, catalog: Optional[str], schema: Optional[str],
    use_cached_result: str, start_warehouse: bool = True, *,
    oauth_client_id: Optional[str] = None, oauth_client_secret: Optional[str] = None,
    metadata_checks: Optional[dict] = None,
    lifecycle_client=None, lifecycle_query_warehouse: Optional[str] = None,
) -> List[Timing]:
    """Execute the workload via the databricks-sql-connector."""
    if runs < 3:
        raise ValueError(f"at least 3 repetitions are required (got {runs})")
    use_oauth = oauth_client_id is not None or oauth_client_secret is not None
    if use_oauth:
        _validate_oauth_pair(oauth_client_id, oauth_client_secret)
    elif not token:
        raise ValueError("A token or OAuth M2M client credential pair is required")
    credential_secret = oauth_client_secret if use_oauth else token
    metadata_client = None
    if start_warehouse:
        try:
            metadata_client = _workspace_client(
                host, token, oauth_client_id=oauth_client_id,
                oauth_client_secret=oauth_client_secret,
            )
            warehouse_info = metadata_client.warehouses.get(warehouse)
            state_value = getattr(warehouse_info, "state", None)
            state = getattr(state_value, "value", state_value)
            if state != "RUNNING":
                metadata_client.warehouses.start_and_wait(warehouse, timeout=timedelta(minutes=20))
            print("  warehouse start: ready", file=sys.stderr)
        except Exception as error:
            # SDK exceptions can contain credential configuration; the error class is enough
            # to distinguish a failed start from a failed measured query.
            raise RuntimeError(
                f"Warehouse startup failed for {warehouse} ({type(error).__name__}); "
                "check warehouse state and selected principal access"
            ) from None
    if metadata_checks is not None:
        metadata_checks.clear()
        metadata_checks["warehouse_id"] = warehouse
        metadata_checks["interval_start"] = datetime.now(timezone.utc).isoformat()
        if metadata_client is None:
            try:
                metadata_client = _workspace_client(
                    host, token, oauth_client_id=oauth_client_id,
                    oauth_client_secret=oauth_client_secret,
                )
            except Exception:
                # Preserve the timed diagnostic even if the optional metadata read fails.
                pass
        _record_warehouse_snapshot(metadata_checks, "before", metadata_client, warehouse)
        try:
            if __package__:
                from .validation.warehouse_activity import observe_idle_warehouse
            else:
                from validation.warehouse_activity import observe_idle_warehouse
            metadata_checks["idle_observation"] = observe_idle_warehouse(
                lifecycle_client or metadata_client, warehouse)
        except ImportError:
            metadata_checks["idle_observation"] = None

    dbsql = _import_dbsql()

    session_config = (
        {"use_cached_result": use_cached_result}
        if use_cached_result in ("false", "true")
        else None
    )
    connect_kwargs = dict(
        server_hostname=host,
        http_path=f"/sql/1.0/warehouses/{warehouse}",
        use_kernel=True,                       # kernel client for Lakehouse//RT
        catalog=catalog or None,
        schema=schema or None,
        session_configuration=session_config,
    )
    if use_oauth:
        connect_kwargs.update(oauth_client_id=oauth_client_id, oauth_client_secret=oauth_client_secret)
    else:
        connect_kwargs["access_token"] = token
    results: List[Timing] = []
    conn = None
    clock_before = clock_after = None
    try:
        conn = _connect(dbsql, connect_kwargs)
        cur = conn.cursor()
        try:
            if metadata_checks is not None:
                clock_before = _server_clock_probe(cur)
            for query_index, sql in queries:
                for rep in range(runs):
                    status, stmt_id, err = "success", None, None
                    latency, row_count = None, None
                    end_dt = None
                    previous_stmt_id = getattr(cur, "query_id", None)
                    start_dt = datetime.now(timezone.utc)
                    try:
                        t0 = time.perf_counter()
                        cur.execute(sql)
                        fetched_rows = cur.fetchall()
                        latency = time.perf_counter() - t0
                        end_dt = datetime.now(timezone.utc)
                        stmt_id = getattr(cur, "query_id", None)
                        # Result checks run after the client latency interval ends.
                        row_count = len(fetched_rows)
                    except Exception as e:
                        status, err = "error", _redact_secret(str(e), credential_secret)[:500]
                        latency = None
                        failed_stmt_id = getattr(cur, "query_id", None)
                        # A failed statement may have a valid id, but some connector versions leave
                        # the previous statement's id on the cursor when submission fails early.
                        stmt_id = failed_stmt_id if failed_stmt_id != previous_stmt_id else None
                        end_dt = end_dt or datetime.now(timezone.utc)
                    results.append(Timing(query_index, rep, status, latency, stmt_id,
                                          start_dt.isoformat(), end_dt.isoformat(), err,
                                          row_count))
                    flag = "" if status == "success" else f"  ERROR: {err}"
                    latency_text = f"{latency:8.3f}s" if latency is not None else "       -"
                    print(f"  {query_index:>3} run {rep + 1}/{runs}: {status} {latency_text}  "
                          f"stmt={stmt_id or '-'}{flag}", file=sys.stderr)
        finally:
            if metadata_checks is not None:
                clock_after = _server_clock_probe(cur)
            cur.close()
    finally:
        try:
            if conn is not None:
                conn.close()
        finally:
            if metadata_checks is not None:
                _record_warehouse_snapshot(metadata_checks, "after", metadata_client, warehouse)
                interval_start = (min(datetime.fromisoformat(item.start_time) for item in results)
                                  if results else
                                  datetime.fromisoformat(metadata_checks["interval_start"]))
                interval_end = (max(datetime.fromisoformat(item.end_time) for item in results)
                                if results else datetime.now(timezone.utc))
                metadata_checks["interval_start"] = interval_start.isoformat()
                metadata_checks["interval_end"] = interval_end.isoformat()
                metadata_checks["clock"] = calibrate_server_clock(clock_before, clock_after)
                try:
                    server_start, server_end = server_aligned_interval(
                        interval_start, interval_end, metadata_checks["clock"])
                except ValueError:
                    metadata_checks["lifecycle"] = {
                        "verdict": "unverified", "reason": "server_clock_unverified",
                        "scan_complete": False}
                else:
                    metadata_checks["server_interval_start"] = server_start.isoformat()
                    metadata_checks["server_interval_end"] = server_end.isoformat()
                    metadata_checks["lifecycle"] = _warehouse_lifecycle_events(
                        lifecycle_client or metadata_client, warehouse,
                        server_start, server_end,
                        query_warehouse=lifecycle_query_warehouse,
                    )
                _finish_warehouse_checks(metadata_checks)
    return results


def write_csv(results: List[Timing], path: str, test_id: str, workload: str,
              scale: Optional[str], warehouse_id: str, wh_name: str, wh_size: str,
              wh_type: str, *, auth_mode: str = "token", cache: Optional[str] = None,
              query_source: str = "bundled", requested_runs: Optional[int] = None,
              catalog: Optional[str] = None, schema: Optional[str] = None,
              warehouse_check: Optional[dict] = None) -> None:
    if auth_mode not in ("token", "pat", "oauth-m2m"):
        raise ValueError("auth_mode must be token, pat, or oauth-m2m")
    if cache not in (None, "disabled", "enabled", "unchanged"):
        raise ValueError("cache must be disabled, enabled, unchanged, or None")
    if query_source not in ("bundled", "custom"):
        raise ValueError("query_source must be bundled or custom")
    if requested_runs is not None and requested_runs < 3:
        raise ValueError("requested_runs must be at least 3")
    warehouse_check = warehouse_check or {}
    before = warehouse_check.get("before") or {}
    after = warehouse_check.get("after") or {}
    connector_version = _distribution_version("databricks-sql-connector")
    kernel_version = _distribution_version("databricks-sql-kernel")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
        w.writerow(["test_id", "workload", "scale", "warehouse_id", "warehouse_name",
                    "warehouse_size", "warehouse_type", "query_index", "repetition", "status",
                    "latency_seconds", "statement_id", "start_time", "end_time", "error", "auth_mode",
                    "connector_version", "kernel_version", "cache", "row_count",
                    "query_source", "requested_runs", "catalog", "schema",
                    "warehouse_state_before", "warehouse_type_before", "warehouse_size_before",
                    "warehouse_state_after", "warehouse_type_after", "warehouse_size_after"])
        for t in results:
            w.writerow([test_id, workload, scale or "", warehouse_id, wh_name, wh_size, wh_type,
                        t.query_index, t.repetition, t.status,
                        (f"{t.latency_seconds:.6f}" if t.latency_seconds is not None else ""),
                        t.statement_id or "",
                        t.start_time, t.end_time, t.error or "", auth_mode,
                        connector_version, kernel_version, cache or "",
                        t.row_count if t.row_count is not None else "",
                        query_source, requested_runs if requested_runs is not None else "",
                        catalog or "", schema or "",
                        before.get("state") or "", before.get("type") or "",
                        before.get("size") or "", after.get("state") or "",
                        after.get("type") or "", after.get("size") or ""])
    print(f"Wrote {len(results)} rows to {path}", file=sys.stderr)


def _parse_use_oauth(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in ("true", "false"):
        raise argparse.ArgumentTypeError("use-oauth must be true or false")
    return normalized == "true"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=os.getenv("DATABRICKS_HOST"),
                   help="Workspace host (default: DATABRICKS_HOST)")
    p.add_argument("--token", default=None,
                   help="PAT (default: DATABRICKS_TOKEN, then X_DATABRICKS_USER_TOKEN or AUTH_TOKEN)")
    p.add_argument("--profile", default=None,
                   help="Named Databricks CLI profile (OAuth M2M by default; PAT with --use-oauth false)")
    p.add_argument("--use-oauth", type=_parse_use_oauth, nargs="?", const=True,
                   default=os.getenv("USE_OAUTH", "true"), metavar="{true,false}",
                   help="Use OAuth M2M credentials instead of a token (default: USE_OAUTH or true)")
    p.add_argument("--warehouse", default=os.getenv("WAREHOUSE_ID"),
                   help="Lakehouse//RT warehouse id (default: WAREHOUSE_ID)")
    p.add_argument("--workload", required=True,
                   help="tpch_sf1 | tpch_sf10 | tpch_sf100 | tpch_sf1000")
    p.add_argument("--test-id", default=None,
                   help="Test id (default: generated from the workload, timestamp, and UUID)")
    p.add_argument("--catalog", default=os.getenv("CATALOG") or "main",
                   help="Catalog containing the benchmark tables (default: CATALOG or main)")
    p.add_argument("--schema", default=None,
                   help="Default schema (default: benchmark_<workload>, e.g. benchmark_tpch_sf100)")
    p.add_argument("--runs", type=int, default=3,
                   help="Repetitions per query, minimum 3 (default: 3)")
    cache = p.add_mutually_exclusive_group()
    cache.add_argument("--use-cached-result", action="store_true",
                       help="Enable result reuse (disabled by default)")
    cache.add_argument("--omit-cache-setting", action="store_true",
                       help="Diagnostic: send no result-cache setting")
    p.add_argument("--skip-warehouse-start", action="store_true",
                   help="Skip the warehouse start/readiness check")
    p.add_argument("--allow-non-realtime-control", action="store_true",
                   help="Allow a verified non-RT warehouse for a diagnostic control run")
    p.add_argument("--output", "-o", required=True, help="Output CSV path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    explicit_token = args.token is not None
    if not explicit_token:
        args.token = (os.getenv("DATABRICKS_TOKEN") or
                      os.getenv("X_DATABRICKS_USER_TOKEN") or os.getenv("AUTH_TOKEN"))
    try:
        _check_ambient_host(args.host, explicit_credentials=bool(args.profile) or
                            (explicit_token and not args.use_oauth))
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    cache_mode = ("omit" if args.omit_cache_setting else
                  "true" if args.use_cached_result else "false")
    if args.runs < 3:
        print(f"Error: --runs must be at least 3 (got {args.runs})", file=sys.stderr)
        return 1
    if args.profile and args.token:
        print("Error: --profile cannot be combined with --token or a PAT environment fallback",
              file=sys.stderr)
        return 1
    oauth_kwargs = {}
    metadata_auth = args.token
    if args.use_oauth:
        try:
            oauth_config = resolve_oauth_config(args.host, args.profile)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        args.host = oauth_config.host
        args.token = None
        metadata_auth = oauth_config.authenticate
        oauth_kwargs = {
            "oauth_client_id": oauth_config.client_id,
            "oauth_client_secret": oauth_config.client_secret,
        }
    elif args.profile:
        if _profile_environment_conflicts():
            print("Error: unset ambient Databricks host and credentials before selecting a PAT profile",
                  file=sys.stderr)
            return 1
        try:
            profile_config = _import_databricks_config()(profile=args.profile, auth_type="pat")
            profile_host = _normalize_host(profile_config.host)
            if not profile_host or not profile_config.token:
                raise ValueError("PAT profile is missing host or token")
            if args.host and _normalize_host(args.host) != profile_host:
                print("Error: workspace host does not match the selected PAT profile", file=sys.stderr)
                return 1
            args.host = profile_config.host
            args.token = profile_config.token
            metadata_auth = args.token
        except Exception:
            # SDK/profile errors may contain credential configuration. The profile
            # name is enough to identify which private settings need attention.
            print(f"Error: unable to load Databricks PAT profile {args.profile!r}; "
                  "check the profile's host, PAT, and local configuration", file=sys.stderr)
            return 1
    # DATABRICKS_HOST is usually a full URL — normalize to a bare host.
    try:
        if args.host:
            args.host = _normalize_host(args.host)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for name, val in [("--host", args.host), ("--warehouse", args.warehouse)]:
        if not val:
            print(f"Error: {name} is required (or set the matching env var)", file=sys.stderr)
            return 1
    if not args.catalog or not args.catalog.strip():
        print("Error: --catalog is required (or set CATALOG)", file=sys.stderr)
        return 1
    args.catalog = args.catalog.strip()
    token = args.token
    if not token and not args.use_oauth:
        print("Error: auth required — pass --token (or set DATABRICKS_TOKEN / "
              "X_DATABRICKS_USER_TOKEN / AUTH_TOKEN)",
              file=sys.stderr)
        return 1

    try:
        kind, scale, default_schema = parse_workload(args.workload)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    schema = args.schema or default_schema

    query_path = os.path.join(os.path.dirname(__file__), "queries", kind)
    try:
        queries = prepare_queries_for_scale(load_queries(query_path), kind, scale)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"Error: unable to load TPC-H queries: {error}", file=sys.stderr)
        return 1
    if not queries:
        print(f"Error: no queries found in {query_path}", file=sys.stderr)
        return 1
    test_id = args.test_id or make_test_id(kind, f"sf{scale}" if scale else None)
    print(f"test_id {test_id}: {len(queries)} queries; {args.runs} runs each; warehouse "
          f"{args.warehouse}; catalog {args.catalog} schema {schema}; "
          f"profile {args.profile or '-'}; auth_mode {'oauth-m2m' if args.use_oauth else 'pat'}",
          file=sys.stderr)

    try:
        wh = fetch_warehouse_info(args.host, metadata_auth, args.warehouse)
    except (RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if wh["type"] != "REAL-TIME" and not args.allow_non_realtime_control:
        print("Error: official runs require a Lakehouse//RT warehouse; "
              "use --allow-non-realtime-control only for a diagnostic control run",
              file=sys.stderr)
        return 1
    if args.allow_non_realtime_control and wh["type"] != "REAL-TIME":
        print("WARNING: non-RT diagnostic control; results are not comparable to Lakehouse//RT",
              file=sys.stderr)
    print(f"warehouse {args.warehouse}: {wh['name'] or '?'} / {wh['size'] or '?'} / "
          f"{wh['type']}", file=sys.stderr)

    warehouse_check = {}
    try:
        results = run(
            args.host, token, args.warehouse, queries, args.runs,
            args.catalog, schema, cache_mode,
            start_warehouse=not args.skip_warehouse_start,
            metadata_checks=warehouse_check, **oauth_kwargs,
        )
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    measured_warehouse = warehouse_check.get("before") or {}
    write_csv(results, args.output, test_id, kind, f"sf{scale}" if scale else "",
              args.warehouse, measured_warehouse.get("name") or wh["name"],
              measured_warehouse.get("size") or wh["size"],
              measured_warehouse.get("type") or wh["type"],
              auth_mode="oauth-m2m" if args.use_oauth else "pat",
              query_source="bundled",
              requested_runs=args.runs, catalog=args.catalog, schema=schema,
              warehouse_check=warehouse_check,
              cache={"false": "disabled", "true": "enabled", "omit": "unchanged"}[
                  cache_mode])
    print(f"warehouse boundary check: {warehouse_check['verdict']} "
          f"({warehouse_check['reason']})", file=sys.stderr)
    try:
        with open(args.output + ".warehouse.json", "w", encoding="utf-8") as check_file:
            json.dump(warehouse_check, check_file, indent=2)
            check_file.write("\n")
    except OSError:
        print("WARNING: unable to save warehouse lifecycle check", file=sys.stderr)
    try:
        if __package__:
            from .validation import warehouse_activity as wa
        else:
            from validation import warehouse_activity as wa
        activity_client = _workspace_client(args.host, metadata_auth)
        activity = wa.check_run_activity(activity_client, args.warehouse, results,
                                         warehouse_check)
    except Exception:
        activity = {"verdict": "unverified", "reason": "query_history_check_failed",
                    "unexpected_query_count": 0}
    try:
        with open(args.output + ".activity.json", "w", encoding="utf-8") as activity_file:
            json.dump(activity, activity_file, indent=2)
            activity_file.write("\n")
    except OSError:
        print("WARNING: unable to save warehouse activity check", file=sys.stderr)
    print(f"warehouse activity: {activity['verdict']} ({activity['reason']})",
          file=sys.stderr)
    ok = sum(1 for t in results if t.status == "success")
    print(f"Done: {ok}/{len(results)} successful executions", file=sys.stderr)
    if ok != len(results):
        print("WARNING: benchmark contains failed executions; review the reported errors before comparing",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
