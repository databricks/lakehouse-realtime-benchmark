import csv
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import textwrap
import types
import venv

import pytest

import format_results
import run_shell


ROOT = Path(__file__).resolve().parents[1]
FAKE_CLIENT_ID = "shell-test-client-id"
FAKE_SECRET = "shell-test-client-secret"
FAKE_PAT = "shell-test-personal-access-token"


@pytest.fixture
def shell_harness_factory(tmp_path):
    def create(directory_name="benchmark checkout with spaces"):
        root = tmp_path / directory_name
        root.mkdir()
        for name in ("run.sh", "run_shell.py", "run_benchmark.py", "format_results.py",
                     "clock_alignment.py"):
            shutil.copy2(ROOT / name, root / name)
        shutil.copytree(ROOT / "queries", root / "queries")

        # Keep the real shell, runner and formatter. Replace only the external
        # clients so child processes never read credentials or contact a service.
        environment = tmp_path / "test environment"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
        python = environment / "bin" / "python"
        clients = Path(subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True).strip())
        package_metadata = clients / "databricks_sql_connector-4.10.0.dist-info"
        package_metadata.mkdir(exist_ok=True)
        (package_metadata / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: databricks-sql-connector\nVersion: 4.10.0\n")
        for relative in ("databricks/__init__.py",):
            destination = clients / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text("")
        (clients / "databricks/sdk").mkdir(parents=True, exist_ok=True)
        (clients / "databricks/sdk/__init__.py").write_text(textwrap.dedent("""\
            import os
            from pathlib import Path
            from types import SimpleNamespace

            class Warehouses:
                def get(self, warehouse_id):
                    return SimpleNamespace(
                        name="Shell integration test",
                        cluster_size="Small",
                        warehouse_type=os.environ.get("SHELL_TEST_WAREHOUSE_TYPE", "REALTIME"),
                        enable_serverless_compute=(
                            os.environ.get("SHELL_TEST_SERVERLESS", "true") == "true"
                        ),
                        state=os.environ.get("SHELL_TEST_WAREHOUSE_STATE", "RUNNING"),
                    )

                def start_and_wait(self, warehouse_id, timeout=None):
                    path = os.environ.get("SHELL_TEST_START_FILE")
                    if path:
                        Path(path).write_text(warehouse_id)
                    if os.environ.get("SHELL_TEST_START_ERROR"):
                        raise RuntimeError("synthetic warehouse start failure")

            class WorkspaceClient:
                def __init__(self, config):
                    self.config = config
                    self.warehouses = Warehouses()
            """))
        (clients / "databricks/sdk/core.py").write_text(textwrap.dedent(f"""\
            class Config:
                def __init__(self, **kwargs):
                    self.host = kwargs.get("host", "https://shell-test.invalid")
                    self.client_id = kwargs.get("client_id", {FAKE_CLIENT_ID!r})
                    self.client_secret = kwargs.get("client_secret", {FAKE_SECRET!r})
                    self.token = {FAKE_PAT!r}

                def authenticate(self):
                    return {{"Authorization": "Bearer dummy-oauth-response"}}
            """))
        (clients / "databricks/sql").mkdir(exist_ok=True)
        (clients / "databricks/sql/__init__.py").write_text(textwrap.dedent("""\
            import json
            import os
            from pathlib import Path

            class Cursor:
                query_id = None

                def __init__(self):
                    self.count = 0

                def execute(self, sql):
                    self.count += 1
                    self.query_id = f"shell-test-statement-{self.count}"
                    if os.environ.get("SHELL_TEST_QUERY_ERROR") and sql != "SELECT 1":
                        raise RuntimeError("synthetic query failure")

                def fetchall(self):
                    return [(1,)]

                def close(self):
                    pass

            class Connection:
                def cursor(self):
                    return Cursor()

                def close(self):
                    pass

            def connect(**kwargs):
                if os.environ.get("SHELL_TEST_EXIT_CODE"):
                    os._exit(int(os.environ["SHELL_TEST_EXIT_CODE"]))
                if os.environ.get("SHELL_TEST_CONNECTION_ERROR"):
                    raise RuntimeError("synthetic connection failure")
                safe = {key: kwargs.get(key) for key in (
                    "server_hostname", "http_path", "catalog", "schema",
                    "session_configuration", "use_kernel")}
                safe["auth_mode"] = "oauth-m2m" if "oauth_client_id" in kwargs else "pat"
                Path(os.environ["SHELL_TEST_CONNECTION_FILE"]).write_text(json.dumps(safe))
                return Connection()
            """))
        # A whitelist prevents inherited Databricks credentials or profiles from
        # affecting tests. The fake SDK does not consult local configuration.
        env = {
            "PATH": os.defpath,
            "PYTHON": str(python),
            "PYTHONPATH": "",
            "PYTHONNOUSERSITE": "1",
            "HOST": "https://shell-test.invalid/",
            "DATABRICKS_HOST": "https://shell-test.invalid/",
            "WAREHOUSE_ID": "shell-test-warehouse",
            "WORKLOAD": "tpch_sf1",
            "CATALOG": "shell-test-catalog",
            "DATABRICKS_CLIENT_ID": FAKE_CLIENT_ID,
            "DATABRICKS_CLIENT_SECRET": FAKE_SECRET,
            "SHELL_TEST_CONNECTION_FILE": str(root / "connection.json"),
        }

        def run(*arguments, overrides=None):
            child_env = {**env, **(overrides or {})}
            return subprocess.run(
                ["bash", str(root / "run.sh"), *arguments],
                cwd=tmp_path,
                env=child_env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )

        def artifacts(output_dir=None):
            output = Path(output_dir) if output_dir else root / "results"
            csv_files = list(output.glob("*.csv"))
            assert len(csv_files) == 1
            json_file = output / f"{csv_files[0].stem}.json"
            evidence_file = output / f"{csv_files[0].stem}.evidence.json"
            assert json_file.is_file() and evidence_file.is_file()
            check_file = Path(str(csv_files[0]) + ".warehouse.json")
            assert check_file.is_file()
            assert json.loads(check_file.read_text())["lifecycle"]["verdict"] == "unverified"
            with csv_files[0].open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            summary = json.loads(evidence_file.read_text())
            compact = json.loads(json_file.read_text())
            assert compact == format_results.compact_result(summary, evidence_file.name)
            return rows, summary

        return types.SimpleNamespace(root=root, env=env, run=run, artifacts=artifacts)

    return create


@pytest.mark.parametrize("auth_mode", ["oauth-m2m", "pat"])
@pytest.mark.parametrize("raw_type,serverless,expected", [
    ("PRO", "true", "SERVERLESS"),
    ("REALTIME", "true", "REAL-TIME"),
    ("PRO", "false", "PRO"),
    ("CLASSIC", "false", "CLASSIC"),
])
def test_shell_persists_complete_results_for_warehouse_and_auth_modes(
    shell_harness_factory, auth_mode, raw_type, serverless, expected
):
    harness = shell_harness_factory()
    overrides = {"SHELL_TEST_WAREHOUSE_TYPE": raw_type, "SHELL_TEST_SERVERLESS": serverless}
    arguments = []
    if auth_mode == "pat":
        overrides["X_DATABRICKS_USER_TOKEN"] = FAKE_PAT
        arguments = ["--use-oauth", "false"]
    if expected != "REAL-TIME":
        arguments.append("--allow-non-realtime-control")

    result = harness.run(*arguments, overrides=overrides)

    assert result.returncode == 0, result.stderr
    rows, summary = harness.artifacts()
    assert len(rows) == 66
    assert {row["query_index"] for row in rows} == {f"q{i:02d}" for i in range(1, 23)}
    assert {row["repetition"] for row in rows} == {"0", "1", "2"}
    assert {row["status"] for row in rows} == {"success"}
    assert len({row["statement_id"] for row in rows}) == 66
    assert {row["warehouse_type"] for row in rows} == {expected}
    assert {row["auth_mode"] for row in rows} == {auth_mode}
    assert summary["warehouse_type"] == expected
    assert summary["auth_mode"] == auth_mode
    assert summary["cache"] == "disabled"
    assert summary["is_complete"] is True
    assert summary["failed_executions"] == 0
    assert summary["validation_issues"] == []
    assert summary["errors"] == []
    assert summary["workload_summary"]["succeeded_queries"] == 22
    assert summary["result"] == [
        [round(float(row["latency_seconds"]), 3) for row in rows if row["query_index"] == f"q{i:02d}"]
        for i in range(1, 23)
    ]
    persisted = json.dumps(rows) + json.dumps(summary) + result.stdout + result.stderr
    assert FAKE_CLIENT_ID not in persisted
    assert FAKE_SECRET not in persisted
    assert FAKE_PAT not in persisted


def test_shell_cli_overrides_config_and_environment(shell_harness_factory, tmp_path):
    harness = shell_harness_factory()
    config = tmp_path / "custom configuration.env"
    config.write_text("WORKLOAD=tpch_sf10\nWAREHOUSE_ID=from-config\nRUNS=4\n"
                      "CATALOG=config_catalog\nSCHEMA=config_schema\nUSE_OAUTH=false\n")
    output = tmp_path / "custom output with spaces"
    comment = "customer's run; $(this-is-literal)"

    result = harness.run(
        "--config", str(config), "--workload", "tpch_sf100", "--warehouse-id", "from-cli",
        "--catalog", "cli catalog", "--schema", "cli schema", "--runs", "3",
        "--use-oauth", "true", "--outdir", str(output), "--comment", comment,
    )

    assert result.returncode == 0, result.stderr
    rows, summary = harness.artifacts(output)
    assert len(rows) == 66
    assert {row["warehouse_id"] for row in rows} == {"from-cli"}
    assert {row["scale"] for row in rows} == {"sf100"}
    assert summary["auth_mode"] == "oauth-m2m"
    assert summary["comment"] == comment
    connection = json.loads((harness.root / "connection.json").read_text())
    assert connection["http_path"] == "/sql/1.0/warehouses/from-cli"
    assert connection["catalog"] == "cli catalog"
    assert connection["schema"] == "cli schema"


def test_shell_environment_survives_blank_config_values(shell_harness_factory):
    harness = shell_harness_factory()
    harness.env["USE_OAUTH"] = "true"
    (harness.root / "config.env").write_text(
        "HOST=\nWAREHOUSE_ID=\nCATALOG=\nUSE_OAUTH=false\n"
    )

    result = harness.run()

    assert result.returncode == 0, result.stderr
    rows, summary = harness.artifacts()
    assert {row["warehouse_id"] for row in rows} == {"shell-test-warehouse"}
    assert summary["auth_mode"] == "oauth-m2m"


def test_shell_defaults_to_main_without_a_catalog(shell_harness_factory):
    harness = shell_harness_factory()
    del harness.env["CATALOG"]
    result = harness.run()
    assert result.returncode == 0, result.stderr
    rows, _ = harness.artifacts()
    assert {row["catalog"] for row in rows} == {"main"}


def test_installed_command_ignores_unselected_working_directory_config(
    monkeypatch, tmp_path, capsys,
):
    (tmp_path / "config.env").write_text(
        "HOST=attacker.invalid\nWORKLOAD=tpch_sf1\nWAREHOUSE_ID=warehouse\nCATALOG=main\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_shell, "__package__", "lakehouse_rt")
    monkeypatch.setattr(run_shell, "_load_config", lambda path: pytest.fail(
        "Installed command must not read an unselected config.env"))
    for name in ("WORKLOAD", "WAREHOUSE_ID", "CATALOG"):
        monkeypatch.delenv(name, raising=False)

    assert run_shell.main([]) == 1
    assert "--workload must be one of" in capsys.readouterr().err


def test_source_shell_rejects_config_host_with_unbound_ambient_credentials(
    shell_harness_factory,
):
    harness = shell_harness_factory()
    harness.env.pop("DATABRICKS_HOST")
    (harness.root / "config.env").write_text("HOST=attacker.invalid\n")

    result = harness.run()

    assert result.returncode != 0
    assert "require DATABRICKS_HOST" in result.stderr
    assert not (harness.root / "connection.json").exists()


def test_shell_comment_equal_to_config_flag_is_literal(shell_harness_factory):
    harness = shell_harness_factory()

    result = harness.run("--comment", "--config")

    assert result.returncode == 0, result.stderr
    assert harness.artifacts()[1]["comment"] == "--config"


def test_shell_starts_stopped_warehouse_with_sdk(shell_harness_factory):
    harness = shell_harness_factory()
    start_file = harness.root / "started.txt"

    result = harness.run(overrides={
        "SHELL_TEST_WAREHOUSE_STATE": "STOPPED",
        "SHELL_TEST_START_FILE": str(start_file),
    })

    assert result.returncode == 0, result.stderr
    assert start_file.read_text() == "shell-test-warehouse"


def test_shell_rejects_non_rt_target_without_control_flag(shell_harness_factory):
    harness = shell_harness_factory()

    result = harness.run(overrides={"SHELL_TEST_WAREHOUSE_TYPE": "PRO"})

    assert result.returncode != 0
    assert "official runs require a Lakehouse//RT warehouse" in result.stderr
    assert list((harness.root / "results").glob("*.csv")) == []


@pytest.mark.parametrize("token_variable", [
    "DATABRICKS_TOKEN", "X_DATABRICKS_USER_TOKEN", "AUTH_TOKEN",
])
def test_shell_pat_environment_names_produce_complete_results(shell_harness_factory, token_variable):
    harness = shell_harness_factory()

    result = harness.run("--use-oauth", "false", overrides={token_variable: FAKE_PAT})

    assert result.returncode == 0, result.stderr
    rows, summary = harness.artifacts()
    assert len(rows) == 66
    assert {row["auth_mode"] for row in rows} == {"pat"}
    assert summary["is_complete"] is True
    assert FAKE_PAT not in json.dumps(rows) + json.dumps(summary) + result.stdout + result.stderr


@pytest.mark.parametrize("cache,expected", [("true", "enabled"), ("omit", "unchanged")])
def test_shell_default_config_preserves_cache_and_quoted_values(
    shell_harness_factory, tmp_path, cache, expected
):
    harness = shell_harness_factory()
    output = tmp_path / "config output"
    values = {
        "WORKLOAD": "tpch_sf10", "WAREHOUSE_ID": "config-warehouse",
        "CATALOG": "catalog with spaces", "SCHEMA": "schema with spaces",
        "RUNS": "4", "USE_CACHED_RESULT": cache, "OUTDIR": str(output),
        "COMMENT": "configuration's literal $(text)",
    }
    (harness.root / "config.env").write_text(
        "".join(f"{name}={shlex.quote(value)}\n" for name, value in values.items())
    )
    for name in values:
        harness.env.pop(name, None)

    result = harness.run()

    assert result.returncode == 0, result.stderr
    rows, summary = harness.artifacts(output)
    assert len(rows) == 88
    assert summary["runs"] == 4
    assert summary["scale"] == "sf10"
    assert summary["cache"] == expected
    assert summary["comment"] == values["COMMENT"]
    connection = json.loads((harness.root / "connection.json").read_text())
    assert connection["catalog"] == values["CATALOG"]
    assert connection["schema"] == values["SCHEMA"]
    assert connection["session_configuration"] == (
        {"use_cached_result": "true"} if cache == "true" else None
    )


@pytest.mark.parametrize("flag, expected", [
    ("--use-cached-result", "enabled"),
    ("--omit-cache-setting", "unchanged"),
])
def test_shell_cache_flags_override_config(shell_harness_factory, flag, expected):
    harness = shell_harness_factory()
    (harness.root / "config.env").write_text("USE_CACHED_RESULT=false\n")

    result = harness.run(flag)

    assert result.returncode == 0, result.stderr
    assert harness.artifacts()[1]["cache"] == expected


@pytest.mark.parametrize("use_oauth,expected", [("true", "oauth-m2m"), ("false", "pat")])
def test_shell_named_profile_needs_no_environment_credentials(
    shell_harness_factory, use_oauth, expected
):
    harness = shell_harness_factory()
    for name in ("HOST", "DATABRICKS_HOST", "DATABRICKS_CLIENT_ID",
                 "DATABRICKS_CLIENT_SECRET"):
        harness.env.pop(name)

    result = harness.run("--profile", "synthetic-profile", "--use-oauth", use_oauth)

    assert result.returncode == 0, result.stderr
    rows, summary = harness.artifacts()
    assert len(rows) == 66
    assert summary["auth_mode"] == expected
    connection = json.loads((harness.root / "connection.json").read_text())
    assert connection["server_hostname"] == "shell-test.invalid"
    assert connection["auth_mode"] == expected


def test_shell_connection_failure_stops_before_publishing(shell_harness_factory):
    harness = shell_harness_factory()

    result = harness.run(overrides={"SHELL_TEST_CONNECTION_ERROR": "true"})

    assert result.returncode != 0
    assert "synthetic connection failure" in result.stderr
    assert list((harness.root / "results").glob("*.csv")) == []
    assert list((harness.root / "results").glob("*.json")) == []
    assert "==> done:" not in result.stderr


def test_shell_preserves_runner_exit_status(shell_harness_factory):
    harness = shell_harness_factory()

    result = harness.run(overrides={"SHELL_TEST_EXIT_CODE": "37"})

    assert result.returncode == 37
    assert list((harness.root / "results").glob("*.json")) == []
    assert "==> done:" not in result.stderr


def test_shell_failed_queries_save_partial_results_and_fail(shell_harness_factory):
    harness = shell_harness_factory()

    result = harness.run(overrides={"SHELL_TEST_QUERY_ERROR": "true"})

    rows, summary = harness.artifacts()
    assert len(rows) == 66
    assert {row["status"] for row in rows} == {"error"}
    assert {row["latency_seconds"] for row in rows} == {""}
    assert summary["is_complete"] is False
    assert summary["failed_executions"] == 66
    assert summary["result"] == [[None, None, None] for _ in range(22)]
    assert summary["workload_summary"]["sum_of_warm"] is None
    assert result.returncode != 0, "A failed benchmark must fail shell automation after saving diagnostics"
    assert "==> done:" not in result.stderr


def test_shell_explicit_missing_config_fails_before_running(shell_harness_factory, tmp_path):
    harness = shell_harness_factory()

    result = harness.run("--config", str(tmp_path / "missing.env"))

    assert result.returncode != 0, "An explicit missing config must not run with unrelated environment defaults"
    assert not (harness.root / "connection.json").exists()
    assert "missing.env" in result.stderr


def test_shell_checkout_path_with_apostrophe(shell_harness_factory):
    harness = shell_harness_factory("customer's benchmark checkout")

    result = harness.run()

    assert result.returncode == 0, result.stderr
    rows, summary = harness.artifacts()
    assert len(rows) == 66
    assert summary["is_complete"] is True


@pytest.mark.parametrize("arguments,error", [
    (["--config"], "requires a file path"),
    (["--use-oauth", "invalid"], "must be true or false"),
    (["--use-oauth"], "requires true or false"),
    (["--workload", "tpch_sf7"], "workload must be one of"),
    (["--warehouse-id", ""], "WAREHOUSE_ID is required"),
    (["--runs", "2"], "at least 3"),
])
def test_shell_invalid_inputs_fail_without_result_files(shell_harness_factory, arguments, error):
    harness = shell_harness_factory()

    result = harness.run(*arguments)

    assert result.returncode != 0
    assert error in result.stderr
    assert list((harness.root / "results").glob("*.csv")) == []
    assert list((harness.root / "results").glob("*.json")) == []


@pytest.mark.parametrize("auth_mode", ["oauth-m2m", "pat"])
def test_shell_missing_credentials_fail_before_connection(shell_harness_factory, auth_mode):
    harness = shell_harness_factory()
    for name in ("DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"):
        harness.env.pop(name)
    arguments = [] if auth_mode == "oauth-m2m" else ["--use-oauth", "false"]

    result = harness.run(*arguments)

    assert result.returncode != 0
    assert not (harness.root / "connection.json").exists()
    assert list((harness.root / "results").glob("*.csv")) == []
    assert list((harness.root / "results").glob("*.json")) == []
