# Contributor validation

## Test coverage

The supported target is Lakehouse//RT. A warehouse metadata fixture alone does not
establish live compatibility.

| Dimension | Cases |
|---|---|
| Entry | Interactive notebook; Jobs notebook task; `run.sh`; direct Python + formatter |
| Auth | Create OAuth; saved-pair reuse; Existing OAuth; PAT; shell profiles and environment |
| Workload | All 22 bundled TPC-H queries; SF1/10/100/1000; at least three repetitions |
| Setup | Fresh import/install; Spark or Serverless SQL loading; existing tables; interrupted preparation; explicit reload |
| Controls | Cache false/true/omit; untimed setup/readiness; distinct result filenames |
| Failure | Missing credentials; denied access; connection/query/fetch errors; save/task-value errors |
| Results | Complete coverage; returned row-count consistency; warehouse activity; unique statement IDs; CSV/JSON equality; no secrets |

Spark or a writable Serverless SQL warehouse prepares the data. Timed queries use the
Python SQL connector; JDBC, ODBC,
Statement Execution REST, concurrency load, and controlled cold-cache resets are outside
this harness's measurement method.

## Local checks

Run these commands from a repository checkout containing `run_notebook.py`. It is a
Databricks Python source notebook, not a Jupyter `.ipynb` file. Import it into a
workspace to create a runnable notebook.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
bash -n run.sh
./run.sh --help
```

The suite replaces external service clients with test clients. It exercises the real
configuration, authentication selection, data preparation, timing and formatting code.
Shell tests run the actual bash/Python/formatter chain. Also verify clean installation
and connector/kernel imports on every Python version claimed by the package.

`warehouse_activity.py` checks Query History for other queries overlapping a benchmark's
timed window. Verifying a clean window requires sufficient visibility into query history.

## Live checks

Use an idle warehouse and record its size and cluster count. Run the changed revision
through the affected entry point and authentication method. An interactive notebook and
a Jobs notebook share source but are separate execution contexts.

1. Import the changed source and configure your existing credentials and warehouse.
2. Run `run_notebook` with `tpch_sf1`: require 66 successful measurements with 66 distinct
   statement IDs. Exercise `05_setup_warehouse_id` with a writable Serverless SQL warehouse;
   verify returned row counts, Query History activity, recorded warehouse/authentication/package
   versions, result-cache state, and independently recomputed CSV/JSON metrics.
3. Exercise `run.sh` and direct Python when their code changes. Keep setup and authentication
   outside measured latency and verify the saved outputs.
4. Test larger scales when changing scale-specific loading or query behavior. The documented
   starting sizes are Small for SF1/10, Medium for SF100, and Large for SF1000.

Failed, partial, or untraceable measurements are validation gaps. Local tests and live
results from an earlier revision do not validate a changed runtime path.

## Minimal Job example

[job_settings.example.json](job_settings.example.json) runs one SF1 validation task with
Serverless notebook compute. Replace `__NOTEBOOK_FOLDER__`, `__WAREHOUSE_ID__`,
`__WRITABLE_SERVERLESS_WAREHOUSE_ID__`, and `__DESTINATION_CATALOG__`, then configure
`ADVANCED_CONFIG` in the notebook. The example uses
**Create OAuth**; see the root README for created resources and required permissions.
The Job schedules Serverless notebook compute. Its Python SQL connector sends the measured
queries to the selected Lakehouse//RT warehouse.
