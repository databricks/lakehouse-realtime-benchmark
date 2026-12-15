# Databricks notebook source
# MAGIC %md
# MAGIC # Lakehouse//RT Benchmark
# MAGIC
# MAGIC Measure how long a client takes to run 22 TPC-H-derived queries on your Lakehouse//RT warehouse and fetch the results.
# MAGIC These unaudited measurements cannot be compared directly with published TPC-H benchmark results.
# MAGIC
# MAGIC 1. Select **Serverless** notebook compute and run the **Parameters** cell to show the input widgets.
# MAGIC 2. Enter your Lakehouse//RT warehouse ID in `02_warehouse_id`. The catalog defaults to `main`. To use another catalog with managed storage, enter it in `03_catalog`. Leave `01_workload` at `tpch_sf1` for your first run.
# MAGIC 3. Choose `04_authentication`. OAuth is recommended for best performance. For **Create OAuth**, run the notebook as a workspace admin the first time. For **Existing OAuth** or **PAT**, set the secret references in the **Setup** cell.
# MAGIC 4. Select **Run All**. The final cell shows per-query times. Look for `comparison_eligible = true` before comparing runs.
# MAGIC
# MAGIC For the first run, you need access to `samples.tpch_sf1` or prepared tables. Open `README.md` in this folder for data setup, warehouse sizes, and saved results.

# COMMAND ----------

# DBTITLE 1,① Parameters — widgets

dbutils.widgets.dropdown(
    "01_workload", "tpch_sf1", ["tpch_sf1", "tpch_sf10", "tpch_sf100", "tpch_sf1000"])
dbutils.widgets.text("02_warehouse_id", "")
dbutils.widgets.text("03_catalog", "main")
dbutils.widgets.dropdown(
    "04_authentication", "Create OAuth", ["Create OAuth", "Existing OAuth", "PAT"],
)

# COMMAND ----------

# DBTITLE 1,② Install the SQL connector
# The [kernel] extra provides the client used for Lakehouse//RT.
# Widget values set above persist across the Python restart.
# Validation runs can set validation_offline_packages=true to install the same pinned
# versions from a prebuilt offline wheel folder next to the harness folder.
if dbutils.widgets.getAll().get("validation_offline_packages") == "true":
    from pathlib import Path
    import shlex

    notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    harness_dir = Path("/Workspace" + notebook_path).parent
    requirements = harness_dir / "validation" / "serverless-requirements.txt"
    wheels = harness_dir.parent / "validation-support" / "wheels" / "8db228dcbc6fee05"
    package_args = shlex.join(["--no-index", "--only-binary=:all:", "--require-hashes",
                               "--find-links", wheels.as_uri(), "-r", str(requirements)])
else:
    package_args = '"databricks-sql-connector[kernel]>=4.9" "databricks-sdk==0.171.0"'

# COMMAND ----------

# MAGIC %pip install $package_args

# COMMAND ----------

# DBTITLE 1,② Restart Python after installation
dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,③ Setup — imports, parameters, auth
import os
import sys
import csv as _csv
import json
import types
from contextlib import closing
from datetime import datetime, timezone
from dbruntime.databricks_repl_context import get_context
from databricks.sdk import WorkspaceClient

# Most users should leave these values unchanged.
# Define them after the Python restart so they are available to the remaining cells.
ADVANCED_CONFIG = {
    "schema": None,                 # None uses benchmark_<workload>
    "repetitions": 3,               # minimum 3
    "use_cached_result": "false",  # "false", "true", or "omit"
    "force_reload": False,          # require no existing workload tables; never replace them
    "oauth_secret_scope": "public-benchmark-oauth",
    "oauth_client_id": "",           # existing client ID; blank reads oauth_client_id_key
    "oauth_client_id_key": "client-id",
    "oauth_client_secret_key": "client-secret",
    "oauth_service_principal_name": "Public benchmark harness",
    "pat_secret_scope": "",          # required only when selecting PAT
    "pat_token_key": "",
}

# Locate this notebook's folder in the workspace filesystem so we can import the .py files
# and read the queries/ next to it.
try:
    ctx = get_context()
except Exception:
    ctx = None
notebook_path = getattr(ctx, "notebookPath", None)
workspace_url = getattr(ctx, "workspaceUrl", None)
# Serverless Jobs can omit these fields after restartPython(). Use the notebook
# context and Spark workspace setting only for fields the REPL context omitted.
if not notebook_path:
    try:
        notebook_path = (dbutils.notebook.entry_point.getDbutils().notebook()
                         .getContext().notebookPath().get())
    except Exception:
        notebook_path = None
if not workspace_url:
    try:
        workspace_url = spark.conf.get("spark.databricks.workspaceUrl")
    except Exception:
        workspace_url = None
if not notebook_path or not workspace_url:
    raise RuntimeError("Notebook path and workspace URL are required from the runtime context")
repo_folder = os.path.dirname(notebook_path)
repo_fs = (repo_folder if repo_folder.startswith("/Workspace/")
           else "/Workspace" + repo_folder)
for _p in (repo_fs, f"{repo_fs}/load", f"{repo_fs}/validation"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_benchmark as rb        # noqa: E402
import format_results as fr       # noqa: E402
import load_samples as ls         # noqa: E402
import notebook_auth as na        # noqa: E402
import warehouse_activity as wa   # noqa: E402


def pick(widget, default=""):
    """Widget/job-param value if set, else the built-in default."""
    return dbutils.widgets.get(widget).strip() or default


workload_value = pick("01_workload", "tpch_sf1")
kind, scale, default_schema = rb.parse_workload(workload_value)
catalog = pick("03_catalog", "main")
warehouse_id = pick("02_warehouse_id")
auth_method = na.normalize_auth_method(pick("04_authentication", na.DEFAULT_AUTH_METHOD))
# Validation Jobs can supply these overrides as notebook task parameters.
job_parameters = dbutils.widgets.getAll()
setup_warehouse_id = job_parameters.get("05_setup_warehouse_id", "").strip()
allow_non_realtime_control = job_parameters.get("06_allow_non_realtime_control", "").strip() == "true"

if not isinstance(ADVANCED_CONFIG, dict):
    raise ValueError("ADVANCED_CONFIG must be a dictionary")
unknown_settings = set(ADVANCED_CONFIG) - {
    "schema", "repetitions", "use_cached_result", "force_reload",
    "oauth_secret_scope", "oauth_client_id", "oauth_client_id_key", "oauth_client_secret_key",
    "oauth_service_principal_name", "pat_secret_scope", "pat_token_key",
}
if unknown_settings:
    raise ValueError(f"unknown ADVANCED_CONFIG settings: {sorted(unknown_settings)}")
schema_override = ADVANCED_CONFIG.get("schema")
if schema_override is not None and not isinstance(schema_override, str):
    raise ValueError("ADVANCED_CONFIG['schema'] must be a string or None")
schema = (schema_override or "").strip() or default_schema
runs = ADVANCED_CONFIG.get("repetitions", 3)
repetitions_override = job_parameters.get("07_repetitions", "").strip()
if repetitions_override:
    try:
        runs = int(repetitions_override)
    except ValueError:
        raise ValueError("07_repetitions must be an integer") from None
if type(runs) is not int:
    raise ValueError("repetitions must be an integer")
if runs < 3:
    raise ValueError(f"repetitions must be at least 3 (got {runs})")
use_cached_result = ADVANCED_CONFIG.get("use_cached_result", "false")
if use_cached_result not in ("false", "true", "omit"):
    raise ValueError("ADVANCED_CONFIG['use_cached_result'] must be 'false', 'true', or 'omit'")
force_reload = ADVANCED_CONFIG.get("force_reload", False)
if type(force_reload) is not bool:
    raise ValueError("ADVANCED_CONFIG['force_reload'] must be True or False")
if not warehouse_id:
    raise ValueError("Enter your Lakehouse//RT warehouse ID in the 02_warehouse_id widget.")

comment = ""                          # not a parameter — kept blank in the result
output_dir = f"{repo_fs}/results"     # results land next to this notebook

# Only Create OAuth creates resources; queries and warehouse metadata use the selected credentials.
host = workspace_url


def verify_measured_warehouse(warehouse):
    if ((warehouse["type"] != "REAL-TIME" and not allow_non_realtime_control)
            or not warehouse["size"]):
        raise ValueError(
            "Benchmark scoring requires a verified Lakehouse//RT warehouse type and size."
        )


# For Create OAuth, check before provisioning when the notebook identity can see the target.
# Other methods must inspect it with the credentials selected for the measured query.
preflight_wh = None
if auth_method == na.DEFAULT_AUTH_METHOD:
    try:
        preflight_client = WorkspaceClient(host=f"https://{rb._normalize_host(host)}",
                                           auth_type="runtime")
        preflight_wh = rb._warehouse_snapshot(preflight_client.warehouses.get(warehouse_id),
                                              warehouse_id)
    except na.PermissionDenied:
        pass
    if preflight_wh is not None:
        verify_measured_warehouse(preflight_wh)
auth = na.resolve_notebook_auth(dbutils, ADVANCED_CONFIG, auth_method, host)
auth_mode = auth["auth_mode"]
token = auth["token"]
oauth_client_id = auth["oauth_client_id"]
oauth_client_secret = auth["oauth_client_secret"]
use_oauth = auth_mode == "oauth-m2m"
if preflight_wh is None:
    if use_oauth:
        preflight_auth = rb.resolve_oauth_config(
            host=host, client_id=oauth_client_id, client_secret=oauth_client_secret,
        ).authenticate
    else:
        preflight_auth = token
    preflight_wh = rb.fetch_warehouse_info(host, preflight_auth, warehouse_id)
    verify_measured_warehouse(preflight_wh)

print(f"host={host} workload={workload_value} (kind={kind} scale={scale or 'n/a'}) "
      f"catalog={catalog} schema={schema}")
print(f"warehouse_id={warehouse_id} runs={runs} force_reload={force_reload} "
      f"auth_mode={auth_mode} setup_warehouse_id={setup_warehouse_id or '-'} "
      f"output_dir={output_dir}")
print(f"authentication={auth_method}; credentials={auth['created_or_reused']}")

# COMMAND ----------

# DBTITLE 1,④ Prepare tables from samples
# A writable Serverless SQL warehouse can perform setup entirely through SQL. When no
# setup warehouse is selected, Serverless notebook compute retains the existing path.
# The measured Lakehouse//RT warehouse is read-only and never performs CTAS.
if setup_warehouse_id:
    # Serverless Jobs cannot use the SDK's interactive CLI auth after Python restarts.
    setup_client = WorkspaceClient(host=f"https://{rb._normalize_host(host)}",
                                   auth_type="runtime")
    setup_info = setup_client.warehouses.get(setup_warehouse_id)
    setup_type = getattr(setup_info.warehouse_type, "value", setup_info.warehouse_type)
    if (str(setup_type).upper() not in ("PRO", "CLASSIC")
            or setup_info.enable_serverless_compute is not True):
        raise ValueError("05_setup_warehouse_id must select a writable Serverless SQL warehouse")
    setup_state = getattr(setup_info.state, "value", setup_info.state)
    if setup_state != "RUNNING":
        setup_client.warehouses.start_and_wait(setup_warehouse_id)
    dbsql = rb._import_dbsql()

    try:
        setup_connection = rb.connect_setup_warehouse(
            dbsql, host, setup_warehouse_id, setup_client,
        )
    except Exception as error:
        raise RuntimeError(
            "Serverless SQL setup connection failed "
            f"({type(error).__name__}); check the notebook identity and warehouse access"
        ) from None
    try:
        load_inspection = ls.ensure_loaded_sql(setup_connection, kind, scale, catalog, schema,
                                               force=force_reload)
        try:
            versions_before = ls.capture_table_versions(setup_connection, catalog, schema)
        except RuntimeError:
            versions_before = None
    finally:
        setup_connection.close()
else:
    load_inspection = ls.ensure_loaded(spark, kind, scale, catalog, schema, force=force_reload)
    try:
        versions_before = ls.capture_table_versions(spark, catalog, schema)
    except RuntimeError:
        versions_before = None
versions_before_captured_at = (datetime.now(timezone.utc).isoformat()
                               if versions_before is not None else None)
if use_oauth:
    def check_access(granted_resources):
        rb.wait_for_oauth_warehouse_access(
            host, warehouse_id, catalog, schema, oauth_client_id, oauth_client_secret,
            tables=tuple(ls.TPCH_TABLES), timeout_seconds=300 if granted_resources else 0,
            retry_resource=granted_resources,
        )

    # Reuse existing access; ask a resource owner to grant any missing access.
    # Probes and any grant-propagation wait stay outside the measured benchmark window.
    access_status = na.ensure_benchmark_access(
        auth, warehouse_id, catalog, schema, check_access=check_access,
    )
    print(f"benchmark_access={access_status['access']}")

# COMMAND ----------

# DBTITLE 1,⑤ Run the benchmark + format results
# Keep warehouse metadata and measured SQL queries under the same selected identity.
if use_oauth:
    oauth_config = rb.resolve_oauth_config(
        host=host, client_id=oauth_client_id, client_secret=oauth_client_secret,
    )
    metadata_auth = oauth_config.authenticate
else:
    metadata_auth = token
wh = rb.fetch_warehouse_info(host, metadata_auth, warehouse_id)
if (wh["type"] != "REAL-TIME" and not allow_non_realtime_control) or not wh["size"]:
    raise ValueError(
        "Benchmark scoring requires a verified Lakehouse//RT warehouse type and size."
    )
print(f"warehouse {warehouse_id}: {wh.get('name') or '?'} / {wh.get('size') or '?'} / "
      f"{wh.get('type') or 'UNKNOWN'}")

queries = rb.prepare_queries_for_scale(rb.load_queries(f"{repo_fs}/queries/{kind}"),
                                       kind, scale)
test_id = rb.make_test_id(kind, f"sf{scale}" if scale else None)
print(f"test_id {test_id}: {len(queries)} queries x {runs} runs")

warehouse_check = {}
try:
    lifecycle_client = WorkspaceClient(host=f"https://{rb._normalize_host(host)}",
                                       auth_type="runtime")
except Exception:
    # A failed optional SDK client must not discard the measured diagnostic.
    lifecycle_client = None
results = rb.run(host, token, warehouse_id, queries, runs, catalog, schema,
                 use_cached_result=use_cached_result, start_warehouse=True,
                 oauth_client_id=oauth_client_id, oauth_client_secret=oauth_client_secret,
                 metadata_checks=warehouse_check, lifecycle_client=lifecycle_client,
                 lifecycle_query_warehouse=setup_warehouse_id or None)

# Confirm that none of the eight benchmark tables changed during measurement.
# This check runs after the timed workload, on the selected setup path.
versions_after = None
if setup_warehouse_id:
    try:
        with closing(rb.connect_setup_warehouse(
                rb._import_dbsql(), host, setup_warehouse_id, setup_client,
                catalog=catalog, schema=schema,
        )) as version_connection:
            versions_after = ls.capture_table_versions(version_connection, catalog, schema)
    except Exception:
        pass
else:
    try:
        versions_after = ls.capture_table_versions(spark, catalog, schema)
    except Exception:
        pass
versions_after_captured_at = (datetime.now(timezone.utc).isoformat()
                              if versions_after is not None else None)

data_issues = []
if not isinstance(load_inspection, list) or len(load_inspection) != len(ls.TPCH_TABLES):
    data_issues.append("table_inspection_incomplete")
else:
    for check in load_inspection:
        if (check.get("schema") != "matched" or check.get("format") != "delta"
                or check.get("required_properties") != "matched"):
            data_issues.append("table_schema_or_format_unverified")
        if check.get("table_type") == "EXTERNAL":
            data_issues.append("table_not_managed")
        elif check.get("table_type") != "MANAGED":
            data_issues.append("table_type_unverified")
        stats = check.get("statistics") or {}
        if stats.get("table") != "present" or stats.get("columns") != "present":
            data_issues.append("table_statistics_unverified")
data_issues = sorted(set(data_issues))
if versions_before is None or versions_after is None:
    data_issues.append("table_identity_or_version_unverified")
    version_verdict = "unverified"
else:
    try:
        ls.assert_table_versions_unchanged(versions_before, versions_after)
        version_verdict = "pass"
    except RuntimeError:
        data_issues.append("table_identity_or_version_changed")
        version_verdict = "fail"
data_verdict = ("fail" if version_verdict == "fail" or "table_not_managed" in data_issues else
                "unverified" if data_issues else "pass")
data_validation = {
    "verdict": data_verdict,
    "reason": ",".join(data_issues) if data_issues else "all_tables_verified_unchanged",
    "test_id": test_id,
    "workload": kind,
    "scale": f"sf{scale}" if scale else None,
    "warehouse_id": warehouse_id,
    "catalog": catalog,
    "schema": schema,
    "checked_tables": len(load_inspection) if isinstance(load_inspection, list) else 0,
    "table_inspection": load_inspection,
    "versions_before": versions_before,
    "versions_before_captured_at": versions_before_captured_at,
    "versions_after": versions_after,
    "versions_after_captured_at": versions_after_captured_at,
}
print(f"data_validation={data_verdict} reason={data_validation['reason']}")

# Query History is checked after the measured window. A workspace admin can see
# other users' queries; without verified visibility the result remains unverified.
try:
    activity_client = lifecycle_client or WorkspaceClient(
        host=f"https://{rb._normalize_host(host)}", auth_type="runtime")
    activity = wa.check_run_activity(activity_client, warehouse_id, results, warehouse_check)
except Exception:
    activity = {"verdict": "unverified", "reason": "query_history_check_failed",
                "unexpected_query_count": 0}
print(f"warehouse_activity={activity['verdict']} reason={activity['reason']} "
      f"unexpected_queries={activity['unexpected_query_count']}")

csv_path = f"/tmp/{test_id}.csv"
measured_warehouse = warehouse_check.get("before") or {}
rb.write_csv(results, csv_path, test_id, kind, f"sf{scale}" if scale else "", warehouse_id,
             measured_warehouse.get("name") or wh.get("name", ""),
             measured_warehouse.get("size") or wh.get("size", ""),
             measured_warehouse.get("type") or wh.get("type", "UNKNOWN"),
             auth_mode=auth_mode,
             cache={"false": "disabled", "true": "enabled", "omit": "unchanged"}[use_cached_result],
             requested_runs=runs, catalog=catalog, schema=schema,
             warehouse_check=warehouse_check)

with open(csv_path) as csv_file:
    rows = list(_csv.DictReader(csv_file))
fmt_args = types.SimpleNamespace(warehouse_type=None,
                                 runner="databricks-sql-connector",
                                 data_format=("managed Delta; required property verified"
                                              if "table_schema_or_format_unverified" not in data_issues
                                              and "table_inspection_incomplete" not in data_issues
                                              and "table_not_managed" not in data_issues
                                              and "table_type_unverified" not in data_issues
                                              else None),
                                 cache={"false": "disabled", "true": "enabled", "omit": "unchanged"}[
                                     use_cached_result],
                                 comment=comment, warehouse_activity=activity,
                                 data_validation=data_validation,
                                 warehouse_check=warehouse_check)
result_json = fr.build(rows, fmt_args)
result_str = fr.dumps(result_json)

# COMMAND ----------

# DBTITLE 1,⑥ Save and show results — workload and queries
# Best-effort: show the full evidence only if it cannot be saved.
evidence_file = f"{test_id}.evidence.json"
evidence_saved = False
compact_json = None
try:
    os.makedirs(output_dir, exist_ok=True)  # works for /Volumes, /Workspace, /dbfs paths
    with open(f"{output_dir}/{evidence_file}", "w") as f:
        f.write(result_str + "\n")
    evidence_saved = True
    compact_json = fr.compact_result(result_json, evidence_file)
    with open(f"{output_dir}/{test_id}.json", "w") as f:
        f.write(fr.dumps(compact_json) + "\n")
    with open(csv_path) as source, open(f"{output_dir}/{test_id}.csv", "w") as f:
        f.write(source.read())
    print(f"wrote {output_dir}/{test_id}.json, .evidence.json and .csv")
except Exception as e:
    print(f"WARNING: could not write to output_dir={output_dir}: {e}")
if compact_json is None:
    compact_json = fr.compact_result(result_json)

# Jobs task values have a 48 KiB JSON limit. Keep the full evidence in the file
# and publish a bounded result (or a small evidence pointer for very long runs).
task_value = result_str
if len(json.dumps(task_value).encode("utf-8")) > 40 * 1024:
    task_value = fr.dumps(compact_json)
if len(json.dumps(task_value).encode("utf-8")) > 40 * 1024:
    task_value = json.dumps({
        "test_id": test_id, "is_complete": result_json["is_complete"],
        "comparison_eligible": result_json["comparison_eligible"],
        "official_warm_summary": result_json["official_warm_summary"],
        "evidence_file": evidence_file if evidence_saved else None,
        "full_evidence_in_notebook_output": not evidence_saved,
    })
task_value_error = None
try:
    dbutils.jobs.taskValues.set(key="result_json", value=task_value)
except Exception as e:
    task_value_error = type(e).__name__
    print(f"WARNING: could not set Job task value ({type(e).__name__})")

print("Result")
print(fr.dumps(compact_json))
if not evidence_saved:
    print("Full diagnostic JSON (file save failed)")
    print(result_str)

# Display is optional. Spark/rendering failures must not suppress the published
# task value or the full fallback diagnostic above.
try:
    from pyspark.sql.types import (BooleanType, DoubleType, IntegerType, StringType,
                                   StructField, StructType)

    summary = result_json["workload_summary"]
    summary_schema = StructType([
        StructField("workload", StringType()),
        StructField("warehouse_type", StringType()),
        StructField("warehouse_size", StringType()),
        StructField("runs", IntegerType()),
        StructField("succeeded_queries", IntegerType()),
        StructField("expected_queries", IntegerType()),
        StructField("comparison_eligible", BooleanType()),
        StructField("comparison_issues", StringType()),
        StructField("official_sum_of_warm_seconds", DoubleType()),
        StructField("official_geomean_of_warm_seconds", DoubleType()),
        StructField("start_time", StringType()),
        StructField("end_time", StringType()),
        StructField("is_complete", BooleanType()),
    ])
    summary_row = {
        "workload": workload_value,
        "warehouse_type": result_json["warehouse_type"],
        "warehouse_size": result_json["warehouse_size"],
        "runs": result_json["runs"],
        "succeeded_queries": summary["succeeded_queries"],
        "expected_queries": summary["expected_queries"],
        "comparison_eligible": result_json["comparison_eligible"],
        "comparison_issues": "; ".join(result_json["comparison_issues"]),
        "official_sum_of_warm_seconds": result_json["official_warm_summary"]["sum_of_warm"],
        "official_geomean_of_warm_seconds": result_json["official_warm_summary"]["geomean_of_warm"],
        "start_time": summary["start_time"],
        "end_time": summary["end_time"],
        "is_complete": result_json["is_complete"],
    }
    print("Official warm summary (best of runs 2 onward; blank when ineligible)")
    display(spark.createDataFrame([summary_row], schema=summary_schema))
    if not result_json["comparison_eligible"]:
        print("Diagnostic warm aggregates: "
              f"sum={summary['sum_of_warm']} seconds; "
              f"geomean={summary['geomean_of_warm']} seconds")

    run_count = result_json["runs"]
    query_schema = StructType([
        StructField("query_order", IntegerType()),
        StructField("query_index", StringType()),
        *(StructField(f"run_{rep}_seconds", DoubleType()) for rep in range(1, run_count + 1)),
        StructField("warm_best_seconds", DoubleType()),
        StructField("warm_mean_seconds", DoubleType()),
    ])
    query_indexes = fr.TPCH_QUERY_INDEXES
    if len(query_indexes) != len(result_json["result"]):
        raise ValueError("query rows and formatted results have different query counts")
    query_rows = []
    for query_order, (query_index, latencies) in enumerate(zip(
        query_indexes, result_json["result"]
    )):
        warm_summary = (result_json.get("query_warm_summary") or {}).get(query_index) or {}
        query_row = {"query_order": query_order, "query_index": query_index,
                     "warm_best_seconds": warm_summary.get("best_seconds"),
                     "warm_mean_seconds": warm_summary.get("mean_seconds")}
        query_row.update({f"run_{rep}_seconds": value
                          for rep, value in enumerate(latencies, start=1)})
        query_rows.append(query_row)
    print("Query results (raw timings, warm best and mean, one row per query)")
    display(spark.createDataFrame(query_rows, schema=query_schema)
            .orderBy("query_order").drop("query_order"))
except Exception as error:
    print(f"WARNING: could not display result tables ({type(error).__name__})")

if not result_json["is_complete"]:
    raise RuntimeError(
        "Benchmark is incomplete. CSV/JSON diagnostics were shown and saving was attempted; "
        "review failed_executions, validation_issues, and errors before retrying."
    )
def interactive_run_confirmed():
    # Missing REPL context is not evidence that a Job can discard its task value.
    if ctx is None or not all(hasattr(ctx, name) for name in ("jobId", "currentRunId")):
        return False
    if getattr(ctx, "jobId") or getattr(ctx, "currentRunId"):
        return False
    try:
        tags = (dbutils.notebook.entry_point.getDbutils().notebook()
                .getContext().tags())
        return all(not tags.get(name).isDefined()
                   for name in ("jobId", "jobRunId", "multitaskParentRunId"))
    except Exception:
        return False


if task_value_error and not interactive_run_confirmed():
    raise RuntimeError(
        "Benchmark completed but its Job task value was not published; "
        "review the saved evidence or notebook output before retrying."
    )
