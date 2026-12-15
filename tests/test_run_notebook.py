import ast
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import types

import pytest

import format_results
import run_benchmark


NOTEBOOK = Path(__file__).resolve().parents[1] / "run_notebook.py"


def notebook_statements(overrides):
    """Read executable notebook code without installing packages or accessing a workspace."""
    statements = ast.parse(NOTEBOOK.read_text()).body
    config = next(node for node in statements if isinstance(node, ast.Assign)
                  and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id == "ADVANCED_CONFIG")
    config.value = ast.parse(repr({**ast.literal_eval(config.value), **overrides}), mode="eval").body
    return statements, config


def configuration_statements(overrides):
    statements, config = notebook_statements(overrides)
    assignments = {node.targets[0].id: node for node in statements
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    restart = next(node for node in statements if isinstance(node, ast.Expr)
                   and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Attribute)
                   and node.value.func.attr == "restartPython")
    validation_start = next(i for i, node in enumerate(statements) if isinstance(node, ast.If)
                            and any(isinstance(child, ast.Name) and child.id == "ADVANCED_CONFIG"
                                    for child in ast.walk(node.test)))
    selected = [config, restart, *statements[validation_start:statements.index(assignments["comment"])],
                assignments["fmt_args"]]
    return sorted(selected, key=lambda node: node.lineno)


def execute_configuration(overrides, *, warehouse_id="warehouse", catalog="main",
                          job_parameters=None):
    class PythonRestart(Exception):
        pass

    def restart_python():
        raise PythonRestart

    # Restart clears Python state; the configuration cell must restore its defaults afterward.
    def fresh_namespace():
        return {
            "dbutils": types.SimpleNamespace(library=types.SimpleNamespace(restartPython=restart_python)),
            "default_schema": run_benchmark.parse_workload("tpch_sf1")[2],
            "warehouse_id": warehouse_id,
            "catalog": catalog,
            "job_parameters": dict(job_parameters or {}),
            "types": types,
            "comment": "",
            "activity": {"verdict": "unverified", "reason": "not_checked"},
            "data_validation": {"verdict": "unverified", "reason": "not_checked"},
            "data_issues": [],
            "warehouse_check": {},
        }

    namespace = fresh_namespace()
    restarts = 0
    for statement in configuration_statements(overrides):
        module = ast.fix_missing_locations(ast.Module(body=[statement], type_ignores=[]))
        try:
            exec(compile(module, str(NOTEBOOK), "exec"), namespace)
        except PythonRestart:
            restarts += 1
            namespace = fresh_namespace()
    assert restarts == 1
    return namespace


@pytest.mark.parametrize("context_has_fields", [False, True])
def test_notebook_location_survives_serverless_job_context_gaps(context_has_fields):
    statements, _ = notebook_statements({})
    start = next(i for i, node in enumerate(statements) if isinstance(node, ast.Try)
                 and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                         and child.func.id == "get_context" for child in ast.walk(node)))
    end = next(i for i, node in enumerate(statements) if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "repo_fs"
                       for target in node.targets))
    path = "/Users/user@example.com/benchmark/run_notebook"
    host = "workspace.example"

    def fallback(value):
        if context_has_fields:
            raise AssertionError("The runtime context value should take precedence")
        return value

    notebook_context = types.SimpleNamespace(
        notebookPath=lambda: types.SimpleNamespace(get=lambda: fallback(path)))
    dbutils = types.SimpleNamespace(notebook=types.SimpleNamespace(entry_point=
        types.SimpleNamespace(getDbutils=lambda: types.SimpleNamespace(notebook=lambda:
        types.SimpleNamespace(getContext=lambda: notebook_context)))))
    namespace = {
        "get_context": lambda: types.SimpleNamespace(
            notebookPath=path if context_has_fields else None,
            workspaceUrl=host if context_has_fields else None),
        "dbutils": dbutils,
        "spark": types.SimpleNamespace(conf=types.SimpleNamespace(get=lambda _: fallback(host))),
        "os": __import__("os"),
    }
    module = ast.fix_missing_locations(ast.Module(body=statements[start:end + 1],
                                                type_ignores=[]))
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    assert namespace["notebook_path"] == path
    assert namespace["workspace_url"] == host
    assert namespace["repo_fs"] == "/Workspace/Users/user@example.com/benchmark"


def test_csv_uses_warehouse_metadata_at_measurement_boundary():
    statements, _ = notebook_statements({})
    measured_metadata = next(node for node in statements if isinstance(node, ast.Assign)
                             and any(isinstance(target, ast.Name)
                                     and target.id == "measured_warehouse"
                                     for target in node.targets))
    csv_write = next(node for node in statements if isinstance(node, ast.Expr)
                     and isinstance(node.value, ast.Call)
                     and isinstance(node.value.func, ast.Attribute)
                     and node.value.func.attr == "write_csv")
    captured = {}

    def write_csv(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    namespace = {
        "warehouse_check": {"before": {"name": "measured", "size": "Medium",
                                       "type": "REAL-TIME"}},
        "wh": {"name": "earlier", "size": "Small", "type": "REAL-TIME"},
        "rb": types.SimpleNamespace(write_csv=write_csv),
        "results": [], "csv_path": "/tmp/result.csv", "test_id": "test",
        "kind": "tpch", "scale": 1, "warehouse_id": "warehouse",
        "auth_mode": "pat", "use_cached_result": "false", "runs": 3,
        "catalog": "main", "schema": "benchmark_tpch_sf1",
    }
    module = ast.fix_missing_locations(ast.Module(body=[measured_metadata, csv_write],
                                                type_ignores=[]))
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)

    assert captured["args"][6:9] == ("measured", "Medium", "REAL-TIME")
    assert captured["kwargs"]["warehouse_check"] == namespace["warehouse_check"]


@pytest.mark.parametrize(
    ("overrides", "expected_schema", "expected_runs", "expected_force", "expected_cache"),
    [({}, "benchmark_tpch_sf1", 3, False, "disabled"),
     ({"schema": "custom", "repetitions": 5, "force_reload": True,
       "use_cached_result": "true"}, "custom", 5, True, "enabled"),
     ({"use_cached_result": "omit"}, "benchmark_tpch_sf1", 3, False, "unchanged"),
     ({"repetitions": 6}, "benchmark_tpch_sf1", 6, False, "disabled")],
)
def test_configuration_survives_restart_and_labels_cache(
    overrides, expected_schema, expected_runs, expected_force, expected_cache
):
    namespace = execute_configuration(overrides)
    assert namespace["schema"] == expected_schema
    assert namespace["runs"] == expected_runs
    assert namespace["force_reload"] is expected_force
    assert namespace["fmt_args"].cache == expected_cache
    assert namespace["ADVANCED_CONFIG"]["oauth_secret_scope"] == "public-benchmark-oauth"
    assert namespace["ADVANCED_CONFIG"]["oauth_client_id"] == ""


@pytest.mark.parametrize("parameter, expected", [("4", 4), ("6", 6), (" ", 5)])
def test_repetitions_job_parameter_overrides_advanced_setting(parameter, expected):
    namespace = execute_configuration({"repetitions": 5}, job_parameters={"07_repetitions": parameter})
    assert namespace["runs"] == expected


@pytest.mark.parametrize("overrides, message", [
    ({"unexpected_setting": "value"}, "unknown ADVANCED_CONFIG"),
    ({"schema": 123}, "schema.*string or None"),
    ({"repetitions": True}, "repetitions.*integer"),
    ({"repetitions": 2}, "repetitions.*at least 3"),
    ({"use_cached_result": "sometimes"}, "use_cached_result"),
    ({"force_reload": 1}, "force_reload.*True or False"),
])
def test_invalid_measurement_configuration_fails_before_authentication(overrides, message):
    with pytest.raises(ValueError, match=message):
        execute_configuration(overrides)


@pytest.mark.parametrize("value, message", [
    ("four", "07_repetitions must be an integer"),
    ("2", "repetitions must be at least 3"),
])
def test_invalid_repetitions_job_parameter_fails_before_authentication(value, message):
    with pytest.raises(ValueError, match=message):
        execute_configuration({}, job_parameters={"07_repetitions": value})


def test_missing_warehouse_fails_before_authentication():
    with pytest.raises(ValueError, match="02_warehouse_id"):
        execute_configuration({}, warehouse_id="")


class Widgets:
    def __init__(self, values=None):
        self.values = dict(values or {})
        self.choices = {}

    def dropdown(self, name, default, choices):
        self.values.setdefault(name, default)
        self.choices[name] = choices

    def text(self, name, default):
        self.values.setdefault(name, default)

    def get(self, name):
        return self.values[name]

    def getAll(self):
        return self.values.copy()

    def remove(self, name):
        del self.values[name]


def test_customer_widgets_default_to_oauth():
    import notebook_auth as na

    statements, _ = notebook_statements({})
    widgets = Widgets()
    namespace = {"dbutils": types.SimpleNamespace(widgets=widgets)}
    for node in statements:
        is_widget_call = (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                          and isinstance(node.value.func, ast.Attribute)
                          and isinstance(node.value.func.value, ast.Attribute)
                          and isinstance(node.value.func.value.value, ast.Name)
                          and node.value.func.value.value.id == "dbutils"
                          and node.value.func.value.attr == "widgets")
        if is_widget_call:
            module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
            exec(compile(module, str(NOTEBOOK), "exec"), namespace)

    assert list(widgets.values) == [
        "01_workload", "02_warehouse_id", "03_catalog", "04_authentication",
    ]
    assert widgets.get("03_catalog") == "main"
    assert widgets.get("04_authentication") == na.DEFAULT_AUTH_METHOD
    assert widgets.choices["04_authentication"] == list(na.AUTH_METHODS)


OAUTH_REFERENCES = {
    "oauth_secret_scope": "benchmark-auth",
    "oauth_client_id_key": "client-id",
    "oauth_client_secret_key": "client-secret",
}


def execute_setup(monkeypatch, auth_method, overrides=None, secret_values=None, *,
                  warehouse_id="warehouse", warehouse_info=None, runtime_lookup_denied=False,
                  job_parameters=None):
    import notebook_auth as na

    statements, config = notebook_statements(overrides or {})
    setup_start = next(i for i, node in enumerate(statements) if isinstance(node, ast.Assign)
                       and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id == "workload_value")
    setup_end = next(i for i, node in enumerate(statements[setup_start:], start=setup_start)
                     if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                     and isinstance(node.value.func, ast.Name) and node.value.func.id == "print")
    pick = next(node for node in statements if isinstance(node, ast.FunctionDef) and node.name == "pick")

    def get_secret(*, scope, key):
        # Secrets are the external boundary; production configuration and auth resolution run unchanged.
        return (secret_values or {})[(scope, key)]

    def notebook_token():
        raise AssertionError("Selected authentication must not read the notebook runtime token")

    class Config:
        # Only the SDK's remote authentication boundary is substituted.
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def authenticate(self):
            return {"Authorization": "Bearer test-oauth-token"}

    monkeypatch.setitem(sys.modules, "databricks.sdk.core", types.SimpleNamespace(Config=Config))
    widget_values = {"01_workload": "tpch_sf1", "02_warehouse_id": warehouse_id,
                     "03_catalog": "main", "04_authentication": auth_method}
    widget_values.update(job_parameters or {})
    warehouse_info = warehouse_info or types.SimpleNamespace(
        warehouse_type="REALTIME", cluster_size="Small", state="RUNNING")
    runtime_lookups, selected_lookups = [], []

    def runtime_warehouse_get(wid):
        runtime_lookups.append(wid)
        if runtime_lookup_denied:
            raise na.PermissionDenied("not visible to notebook identity")
        return warehouse_info

    def selected_warehouse_get(host, credentials, wid):
        selected_lookups.append((host, credentials, wid))
        return run_benchmark._warehouse_snapshot(warehouse_info, wid)

    monkeypatch.setattr(run_benchmark, "fetch_warehouse_info", selected_warehouse_get)
    namespace = {
        "dbutils": types.SimpleNamespace(widgets=Widgets(widget_values),
                                          secrets=types.SimpleNamespace(get=get_secret)),
        "spark": types.SimpleNamespace(conf=types.SimpleNamespace(get=lambda key: "workspace")),
        "ctx": types.SimpleNamespace(apiToken=notebook_token, workspaceUrl="workspace"),
        "workspace_url": "workspace",
        "repo_fs": "/Workspace/Users/test/benchmark", "rb": run_benchmark, "na": na,
        "WorkspaceClient": lambda **kwargs: types.SimpleNamespace(warehouses=
            types.SimpleNamespace(get=runtime_warehouse_get)),
        "runtime_lookups": runtime_lookups, "selected_lookups": selected_lookups,
    }
    module = ast.fix_missing_locations(ast.Module(body=[config, pick, *statements[setup_start:setup_end]],
                                                type_ignores=[]))
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    metadata = next(node for node in statements if isinstance(node, ast.If)
                    and any(isinstance(child, ast.Assign)
                            and any(isinstance(target, ast.Name) and target.id == "metadata_auth"
                                    for target in child.targets)
                            for child in ast.walk(node)))
    module = ast.fix_missing_locations(ast.Module(body=[metadata], type_ignores=[]))
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("value, expected", [("", "main"), ("   ", "main"), ("sales", "sales")])
def test_catalog_fallback_and_override(monkeypatch, value, expected):
    namespace = execute_setup(
        monkeypatch, "PAT", {"pat_secret_scope": "benchmark", "pat_token_key": "token"},
        {("benchmark", "token"): "test-pat"}, job_parameters={"03_catalog": value},
    )
    assert namespace["catalog"] == expected


def test_validation_job_can_supply_setup_and_control_parameters(monkeypatch):
    namespace = execute_setup(
        monkeypatch, "PAT", {"pat_secret_scope": "benchmark", "pat_token_key": "token"},
        {("benchmark", "token"): "test-pat"},
        warehouse_info=types.SimpleNamespace(warehouse_type="PRO", cluster_size="Small", state="RUNNING"),
        job_parameters={"05_setup_warehouse_id": "setup", "06_allow_non_realtime_control": "true"},
    )
    assert namespace["setup_warehouse_id"] == "setup"
    assert namespace["allow_non_realtime_control"] is True


@pytest.mark.parametrize("warehouse_type,cluster_size", [
    ("PRO", "Small"), ("REALTIME", None),
])
def test_unsuitable_target_fails_before_authentication(
    monkeypatch, warehouse_type, cluster_size,
):
    warehouse_info = types.SimpleNamespace(
        warehouse_type=warehouse_type, cluster_size=cluster_size, state="RUNNING")
    with pytest.raises(ValueError, match="verified Lakehouse//RT warehouse type and size"):
        execute_setup(monkeypatch, "Create OAuth", OAUTH_REFERENCES,
                      warehouse_info=warehouse_info)


def test_create_oauth_uses_selected_identity_when_runtime_cannot_read_target(monkeypatch):
    import notebook_auth as na

    monkeypatch.setattr(na, "resolve_notebook_auth", lambda *args: {
        "auth_mode": "oauth-m2m", "token": None,
        "oauth_client_id": "selected-client", "oauth_client_secret": "selected-secret",
    })
    namespace = execute_setup(monkeypatch, "Create OAuth", runtime_lookup_denied=True)
    assert namespace["runtime_lookups"] == ["warehouse"]
    assert len(namespace["selected_lookups"]) == 1
    host, credentials, warehouse_id = namespace["selected_lookups"][0]
    assert (host, warehouse_id) == ("workspace", "warehouse")
    assert credentials() == {"Authorization": "Bearer test-oauth-token"}


def test_pat_rejects_unsuitable_target_using_selected_identity(monkeypatch):
    warehouse_info = types.SimpleNamespace(
        warehouse_type="PRO", cluster_size="Small", state="RUNNING")
    with pytest.raises(ValueError, match="verified Lakehouse//RT warehouse type and size"):
        execute_setup(
            monkeypatch, "PAT",
            {"pat_secret_scope": "benchmark-pat", "pat_token_key": "token"},
            {("benchmark-pat", "token"): "test-pat"},
            warehouse_info=warehouse_info, runtime_lookup_denied=True,
        )


@pytest.mark.parametrize("direct_client_id", ["", "existing-client-id"])
@pytest.mark.parametrize("auth_method", [
    "Existing OAuth",
])
def test_existing_oauth_uses_advanced_configuration_for_sql_and_metadata(
    monkeypatch, direct_client_id, auth_method,
):
    secrets = {("benchmark-auth", "client-secret"): "existing-client-secret"}
    if not direct_client_id:
        secrets[("benchmark-auth", "client-id")] = "stored-client-id"
    namespace = execute_setup(
        monkeypatch, auth_method,
        {**OAUTH_REFERENCES, "oauth_client_id": direct_client_id,
         "oauth_client_id_key": "" if direct_client_id else "client-id"}, secrets,
    )
    assert namespace["auth_mode"] == "oauth-m2m"
    assert namespace["token"] is None
    assert namespace["oauth_client_id"] == (direct_client_id or "stored-client-id")
    assert namespace["oauth_client_secret"] == "existing-client-secret"
    assert namespace["oauth_config"].auth_type == "oauth-m2m"
    assert namespace["metadata_auth"]() == {"Authorization": "Bearer test-oauth-token"}
    assert namespace["oauth_config"].client_id == namespace["oauth_client_id"]
    assert namespace["oauth_config"].client_secret == namespace["oauth_client_secret"]
    assert namespace["runtime_lookups"] == []
    assert len(namespace["selected_lookups"]) == 1


@pytest.mark.parametrize("auth_method", ["PAT"])
def test_pat_uses_configured_secret_for_sql_and_metadata_without_oauth(monkeypatch, auth_method):
    namespace = execute_setup(monkeypatch, auth_method,
                              {"pat_secret_scope": "benchmark-pat", "pat_token_key": "token"},
                              {("benchmark-pat", "token"): "test-pat"})
    assert namespace["auth_mode"] == "pat"
    assert namespace["metadata_auth"] == namespace["token"] == "test-pat"
    assert namespace["oauth_client_id"] is None
    assert namespace["oauth_client_secret"] is None
    assert namespace["use_oauth"] is False
    assert namespace["runtime_lookups"] == []
    assert namespace["selected_lookups"] == [("workspace", "test-pat", "warehouse")]


@pytest.mark.parametrize("old_selection", [
    "Create a benchmark service principal (OAuth M2M)",
    "Use an existing service principal (OAuth M2M)",
    "Use a personal access token (PAT)",
])
def test_notebook_rejects_old_widget_values_before_reading_credentials(monkeypatch, old_selection):
    with pytest.raises(ValueError, match="04_authentication must be one of"):
        execute_setup(monkeypatch, old_selection)


@pytest.mark.parametrize("setting", OAUTH_REFERENCES)
@pytest.mark.parametrize("invalid_value", ["", "  ", None, 123])
def test_oauth_configuration_rejects_invalid_references_before_reading_secrets(
    monkeypatch, setting, invalid_value
):
    import notebook_auth as na

    with pytest.raises(ValueError, match=setting):
        execute_setup(monkeypatch, na.EXISTING_AUTH_METHOD,
                      {**OAUTH_REFERENCES, setting: invalid_value})


@pytest.mark.parametrize("empty_key", ["client-id", "client-secret"])
def test_existing_oauth_rejects_empty_credentials(monkeypatch, empty_key):
    import notebook_auth as na

    secrets = {("benchmark-auth", "client-id"): "test-client-id",
               ("benchmark-auth", "client-secret"): "test-client-secret"}
    secrets[("benchmark-auth", empty_key)] = ""
    with pytest.raises(ValueError):
        execute_setup(monkeypatch, na.EXISTING_AUTH_METHOD, OAUTH_REFERENCES, secrets)


@pytest.mark.parametrize("selection", ["yes", "no", "OAuth"])
def test_unknown_authentication_selection_fails_before_reading_credentials(monkeypatch, selection):
    with pytest.raises(ValueError):
        execute_setup(monkeypatch, selection)


def execute_access_preparation(monkeypatch, *, owned, oauth, readiness_error=False):
    statements, _ = notebook_statements({})
    start = next(i for i, node in enumerate(statements) if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Name)
                 and node.test.id == "setup_warehouse_id")
    end = next(i for i, node in enumerate(statements) if isinstance(node, ast.Assign)
               and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "wh")
    platform = {"loaded": False, "checked": False, "ready": not oauth}

    def load_tables(*args, **kwargs):
        platform["loaded"] = True

    def ensure_access(*args, check_access):
        if not platform["loaded"]:
            raise AssertionError("Schema must exist before its permissions can be granted")
        check_access(None)
        return {"access": "verified by SQL"}

    def wait_for_access(*args, tables, timeout_seconds, retry_resource):
        if not platform["loaded"]:
            raise AssertionError("Tables must be prepared before checking SELECT access")
        assert tables == ("region", "lineitem")
        assert timeout_seconds == 0
        assert retry_resource is None
        platform["checked"] = True
        if readiness_error:
            raise PermissionError("SQL access is still propagating")
        platform["ready"] = True

    class Config:
        # The remote SDK boundary rejects credentials before the simulated access grant is ready.
        def __init__(self, **kwargs):
            if not platform["ready"]:
                raise AssertionError("Metadata authentication started before SQL access became ready")
            self.__dict__.update(kwargs)

        def authenticate(self):
            return {"Authorization": "Bearer ready-oauth"}

    monkeypatch.setitem(sys.modules, "databricks.sdk.core", types.SimpleNamespace(Config=Config))
    namespace = {
        "ls": types.SimpleNamespace(ensure_loaded=load_tables,
                                    capture_table_versions=lambda *args: {},
                                    TPCH_TABLES=["region", "lineitem"]),
        "na": types.SimpleNamespace(ensure_benchmark_access=ensure_access),
        "rb": types.SimpleNamespace(wait_for_oauth_warehouse_access=wait_for_access,
                                    resolve_oauth_config=run_benchmark.resolve_oauth_config),
        "spark": object(), "kind": "tpch", "scale": 1, "catalog": "main", "schema": "benchmark_tpch_sf1",
        "force_reload": False, "warehouse_id": "warehouse", "host": "workspace",
        "setup_warehouse_id": "",
        "datetime": datetime, "timezone": timezone,
        "auth": {"principal_id": "benchmark-owned" if owned else None},
        "use_oauth": oauth, "oauth_client_id": "client-id" if oauth else None,
        "oauth_client_secret": "client-secret" if oauth else None, "token": None if oauth else "test-pat",
    }
    module = ast.fix_missing_locations(ast.Module(body=statements[start:end], type_ignores=[]))
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    return namespace, platform


@pytest.mark.parametrize("owned, oauth", [(True, True), (False, True), (False, False)])
def test_access_is_ready_before_metadata_authentication(monkeypatch, owned, oauth):
    namespace, platform = execute_access_preparation(monkeypatch, owned=owned, oauth=oauth)
    assert platform["loaded"] and platform["ready"]
    assert platform["checked"] is oauth
    if oauth:
        assert namespace["metadata_auth"]() == {"Authorization": "Bearer ready-oauth"}
    else:
        assert namespace["metadata_auth"] == "test-pat"


def test_failed_access_readiness_prevents_metadata_authentication(monkeypatch):
    with pytest.raises(PermissionError, match="still propagating"):
        execute_access_preparation(monkeypatch, owned=True, oauth=True, readiness_error=True)


def test_serverless_sql_setup_uses_notebook_identity_and_writable_warehouse(monkeypatch):
    statements, _ = notebook_statements({})
    setup = next(node for node in statements if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Name)
                 and node.test.id == "setup_warehouse_id")
    events = []

    class Connection:
        def close(self):
            events.append("closed")

    connection = Connection()
    config = types.SimpleNamespace(authenticate=lambda: {"Authorization": "test"})

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["host"] == "https://workspace"
            assert kwargs["auth_type"] == "runtime"
            self.config = config
            self.warehouses = self

        def get(self, warehouse_id):
            assert warehouse_id == "writable-warehouse"
            return types.SimpleNamespace(warehouse_type="PRO", enable_serverless_compute=True,
                                         state="RUNNING")

    def connect(**kwargs):
        assert kwargs["http_path"].endswith("/writable-warehouse")
        header_factory = kwargs["credentials_provider"]()
        assert header_factory is config.authenticate
        assert header_factory() == {"Authorization": "test"}
        assert kwargs["use_kernel"] is False
        events.append("connected")
        return connection

    def ensure_loaded_sql(actual_connection, *args, **kwargs):
        assert actual_connection is connection
        assert args == ("tpch", "1", "main", "benchmark_tpch_sf1")
        events.append("loaded")
        return []

    def capture_versions(actual_connection, *args):
        assert actual_connection is connection
        events.append("snapshotted")
        return {}

    monkeypatch.setattr(run_benchmark, "_import_dbsql", lambda: types.SimpleNamespace(connect=connect))
    namespace = {
        "setup_warehouse_id": "writable-warehouse", "host": "workspace",
        "WorkspaceClient": Client, "rb": run_benchmark,
        "ls": types.SimpleNamespace(ensure_loaded_sql=ensure_loaded_sql,
                                    capture_table_versions=capture_versions,
                                    ensure_loaded=lambda *args, **kwargs: pytest.fail("Spark used")),
        "kind": "tpch", "scale": "1", "catalog": "main", "schema": "benchmark_tpch_sf1",
        "force_reload": False,
    }
    module = ast.fix_missing_locations(ast.Module(body=[setup], type_ignores=[]))
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)

    assert events == ["connected", "loaded", "snapshotted", "closed"]


@pytest.mark.parametrize("table_type,expected_verdict,expected_issue", [
    ("MANAGED", "pass", None),
    ("EXTERNAL", "fail", "table_not_managed"),
    ("unverified", "unverified", "table_type_unverified"),
])
def test_notebook_certifies_managed_delta_only_with_verified_table_type(
    table_type, expected_verdict, expected_issue
):
    statements, _ = notebook_statements({})
    assignments = {}
    for i, node in enumerate(statements):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            assignments.setdefault(node.targets[0].id, i)
    validation = statements[assignments["data_issues"]:assignments["data_validation"] + 1]
    fmt_args = statements[assignments["fmt_args"]]
    inspection = [
        {"table": f"table-{index}", "schema": "matched", "format": "delta",
         "table_type": table_type if index == 0 else "MANAGED",
         "required_properties": "matched",
         "statistics": {"table": "present", "columns": "present"}}
        for index in range(8)
    ]
    namespace = {
        "load_inspection": inspection,
        "ls": types.SimpleNamespace(TPCH_TABLES=range(8),
                                    assert_table_versions_unchanged=lambda *args: None),
        "versions_before": {}, "versions_after": {},
        "versions_before_captured_at": "2026-01-01T00:00:00+00:00",
        "versions_after_captured_at": "2026-01-01T00:00:02+00:00",
        "test_id": "test", "kind": "tpch", "scale": "1",
        "warehouse_id": "warehouse", "catalog": "main", "schema": "benchmark_tpch_sf1",
        "types": types, "use_cached_result": "false", "comment": "",
        "activity": {}, "warehouse_check": {},
    }
    module = ast.fix_missing_locations(ast.Module(body=[*validation, fmt_args], type_ignores=[]))
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)

    assert namespace["data_validation"]["verdict"] == expected_verdict
    if expected_issue is not None:
        assert expected_issue in namespace["data_issues"]
    assert (namespace["fmt_args"].data_format is not None) is (table_type == "MANAGED")


@pytest.mark.parametrize("complete,eligible", [
    (True, True), (True, False), (False, False),
])
@pytest.mark.parametrize("task_values_available", [True, False])
@pytest.mark.parametrize("job_run", [False, True])
@pytest.mark.parametrize("context_available", [True, False])
@pytest.mark.parametrize("storage_available", [True, False])
@pytest.mark.parametrize("display_available,summary_available,large_evidence", [
    (True, True, False), (False, True, False),
    (True, False, False), (True, True, True),
])
def test_final_cell_shows_compact_result_and_preserves_diagnostics(
    monkeypatch, tmp_path, capsys, complete, eligible, task_values_available, job_run,
    context_available,
    storage_available,
    display_available, summary_available, large_evidence,
):
    # Spark display and Jobs task values are platform boundaries. Execute the real final cell,
    # including its file writes and terminal status, without a Databricks workspace.
    class Frame:
        def __init__(self, rows):
            self.rows = rows

        def orderBy(self, *args):
            return self

        def drop(self, *args):
            return self

    def set_task_value(**kwargs):
        if not task_values_available:
            raise RuntimeError("not running as a Job")
        task_values.update(kwargs)

    sql_types = types.ModuleType("pyspark.sql.types")
    for name in ("BooleanType", "DoubleType", "IntegerType", "StringType", "StructField", "StructType"):
        setattr(sql_types, name, lambda *args: args)
    monkeypatch.setitem(sys.modules, "pyspark.sql.types", sql_types)
    output = tmp_path / "results"

    def make_output(*args, **kwargs):
        if not storage_available:
            raise PermissionError("workspace files are read-only")
        output.mkdir(parents=True, exist_ok=True)

    csv_path = tmp_path / "raw.csv"
    csv_path.write_text("query_index,repetition,status\nq01,0,error\n")
    result = {
        "test_id": "public-test", "workload": "tpch", "scale": "sf1",
        "warehouse_type": "REAL-TIME" if eligible else "SERVERLESS",
        "warehouse_size": "Small", "runs": 3,
        "is_complete": complete, "result": [[1.0, 0.5, 0.4] for _ in range(22)],
        "query_warm_summary": {
            f"q{query:02d}": {"best_seconds": 0.4, "mean_seconds": 0.45}
            for query in range(1, 23)
        },
        "failed_executions": 0,
        "comparison_eligible": eligible,
        "comparison_issues": [] if eligible else ["diagnostic control"],
        "official_warm_summary": {"sum_of_warm": 8.8 if eligible else None,
                                  "geomean_of_warm": 0.4 if eligible else None},
        "workload_summary": {
            "succeeded_queries": 22 if complete else 0, "expected_queries": 22,
            "sum_of_warm": 8.8 if complete else None,
            "geomean_of_warm": 0.4 if complete else None,
            "start_time": "2026-11-10T00:00:00+00:00", "end_time": "2026-11-10T00:01:00+00:00",
        },
    }
    if not summary_available:
        del result["query_warm_summary"]["q01"]
    if large_evidence:
        result["diagnostic_payload"] = "x" * 50000
    result_str = json.dumps(result)
    task_values, displayed = {}, []

    class Tags:
        def get(self, name):
            return types.SimpleNamespace(isDefined=lambda: job_run and name == "jobId")

    def notebook_context():
        if not context_available:
            raise RuntimeError("Job context unavailable after Python restart")
        return types.SimpleNamespace(tags=lambda: Tags())

    def show(value):
        if not display_available:
            raise RuntimeError("display backend unavailable")
        displayed.append(value)

    namespace = {
        "os": types.SimpleNamespace(makedirs=make_output),
        "json": json,
        "ctx": (types.SimpleNamespace(jobId="123" if job_run else None,
                                      currentRunId=None) if context_available else None),
        "output_dir": str(output), "test_id": "public-test",
        "result_json": result, "result_str": result_str, "csv_path": str(csv_path),
        "workload_value": "tpch_sf1", "display": show,
        "spark": types.SimpleNamespace(createDataFrame=lambda rows, schema: Frame(rows)),
        "dbutils": types.SimpleNamespace(
            jobs=types.SimpleNamespace(taskValues=types.SimpleNamespace(set=set_task_value)),
            notebook=types.SimpleNamespace(entry_point=types.SimpleNamespace(
                getDbutils=lambda: types.SimpleNamespace(notebook=lambda:
                    types.SimpleNamespace(getContext=notebook_context))))),
        "fr": format_results,
    }
    marker = "# DBTITLE 1,⑥ Save and show results — workload and queries\n"
    final_cell = NOTEBOOK.read_text().split(marker, 1)[1]
    if not complete or ((job_run or not context_available) and not task_values_available):
        expected = ("Benchmark is incomplete" if not complete else
                    "Job task value was not published")
        with pytest.raises(RuntimeError, match=expected):
            exec(compile(final_cell, str(NOTEBOOK), "exec"), namespace)
    else:
        exec(compile(final_cell, str(NOTEBOOK), "exec"), namespace)

    if storage_available:
        assert json.loads((output / "public-test.evidence.json").read_text()) == result
        assert json.loads((output / "public-test.json").read_text()) == format_results.compact_result(
            result, "public-test.evidence.json")
        assert (output / "public-test.csv").read_text() == csv_path.read_text()
    else:
        assert not output.exists()
    if display_available:
        assert len(displayed) == 2
        assert displayed[1].rows[0]["warm_best_seconds"] == (0.4 if summary_available else None)
        assert displayed[1].rows[0]["warm_mean_seconds"] == (0.45 if summary_available else None)
    else:
        assert not displayed
    captured = capsys.readouterr().out
    visible, _ = json.JSONDecoder().raw_decode(captured.split("Result\n", 1)[1].lstrip())
    assert visible == format_results.compact_result(
        result, "public-test.evidence.json" if storage_available else None)
    if storage_available:
        assert result_str not in captured
    else:
        assert result_str in captured
    if not storage_available:
        assert "WARNING: could not write to output_dir=" in captured
    if not display_available:
        assert "WARNING: could not display result tables" in captured
    if task_values_available:
        expected_value = (format_results.dumps(format_results.compact_result(
            result, "public-test.evidence.json" if storage_available else None))
            if large_evidence else result_str)
        assert task_values == {"key": "result_json", "value": expected_value}
    else:
        assert "WARNING: could not set Job task value" in captured
