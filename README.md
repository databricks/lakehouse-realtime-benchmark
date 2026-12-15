# Lakehouse//RT Benchmark

Measure how long a client takes to run 22 TPC-H-derived queries on your Lakehouse//RT warehouse and fetch the results.

## Run your first benchmark

1. If the harness is already in your workspace, open its folder. Otherwise, use the Databricks CLI from a clean copy of the harness directory to import it. Replace `YOUR_EMAIL` with your workspace email.

   ```bash
   databricks workspace import-dir . "/Users/YOUR_EMAIL/lakehouse-realtime-benchmark"
   ```

2. Open `run_notebook`, select **Serverless** notebook compute, and run the **Parameters** cell to show the widgets.
3. Set `02_warehouse_id` to the ID at the end of your Lakehouse//RT warehouse’s HTTP path (under **Connection details**). The notebook uses `main` by default. To use another catalog, enter it in `03_catalog`. The catalog needs managed storage and permission to create a schema and tables. Leave `01_workload` at `tpch_sf1` for your first run.
4. Choose `04_authentication` below. If you can read `samples.tpch_sf1`, select **Run All** to load the data and run the queries. Otherwise, use the [prepared tables option](#prepare-the-data-once).

OAuth is recommended for best performance.

| Authentication | What you need |
|---|---|
| **Create OAuth** (default) | Run the notebook as a workspace admin the first time, with permission to grant warehouse and schema access. It creates a benchmark service principal and grants it access to the warehouse and benchmark schema. Later runs reuse its saved credentials. |
| **Existing OAuth** | In the **Setup** cell’s `ADVANCED_CONFIG`, set `oauth_secret_scope`, `oauth_client_id_key`, and `oauth_client_secret_key` to the scope and keys for your existing service principal. |
| **PAT** (personal access token) | In `ADVANCED_CONFIG`, set `pat_secret_scope` and `pat_token_key` to the scope and key for your token. |

For **Existing OAuth** and **PAT**, the credential owner needs permission to use the warehouse and read the tables. Enter secret names in the notebook and keep the values in Databricks Secrets.

## Prepare the data once

On the first SF1 run, **Run All** copies missing tables from `samples.tpch_sf1` into `<catalog>.benchmark_tpch_sf1`. Reserve that schema for the benchmark. Repeat runs reuse the same tables.

| Workload | Approx. source data | Starting warehouse size |
|---|---:|---|
| `tpch_sf1` | 1 GB | Small |
| `tpch_sf10` | 10 GB | Small |
| `tpch_sf100` | 100 GB | Medium |
| `tpch_sf1000` | 1 TB | Large |

**Prepared tables.** If you cannot read the matching `samples.tpch_sf<scale>` source, supply all eight TPC-H tables for that scale as managed Delta tables with `delta.parquet.format.version=2.12.0`. Set `ADVANCED_CONFIG["schema"]` if you use a different schema, then select **Run All**. Prepared tables with unverifiable source definitions yield diagnostic timings.

## Read the results

Each query runs three times by default with result caching disabled. The warm score uses the fastest execution after the first for each query. Use a warehouse without competing queries. Each run checks for other queries from its first timed query start through its last timed query finish, after table setup.

In the final cell, `comparison_eligible = true` means the run qualified for comparison. For saved results, open `results/<test_id>.json` beside the notebook and check `status`.

| Status | What to do |
|---|---|
| `eligible` | Compare `warm_sum_seconds` across eligible runs with the same workload, data, and settings. Lower is better. |
| `diagnostic` | Use the timings for investigation. Open `<test_id>.evidence.json` for the reasons the run did not qualify. |
| `incomplete` | Check the errors in `<test_id>.evidence.json` before rerunning. |

The CSV contains times and statement IDs for individual executions. These unaudited measurements cannot be compared directly with published TPC-H benchmark results.

## Run from a shell

For diagnostic timings on prepared tables, install the CLI from the harness directory with Python 3.11+ and use a Databricks OAuth machine-to-machine profile for your workspace.

```bash
python -m pip install .
lakehouse-rt-benchmark --profile YOUR_M2M_PROFILE --warehouse-id YOUR_WAREHOUSE_ID \
  --workload tpch_sf1
```

The CLI defaults to `main`. Use `--catalog` to select another catalog and `--schema` to select a prepared schema. Use `--help` for other options. OAuth is recommended for best performance. For a PAT profile, add `--use-oauth false`. Results are written to `results/` in the current directory.

## Support

Maintained by Databricks. To report a problem or ask a question, open an issue in this repository.

[Lakehouse//RT documentation](https://docs.databricks.com/aws/en/compute/sql-warehouse/real-time) · [Contributor validation](validation/README.md) · [License](LICENSE) · [Notices](NOTICE)
