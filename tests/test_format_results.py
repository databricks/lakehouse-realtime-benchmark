import csv
import hashlib
import json
import math
import sys
from types import SimpleNamespace

import pytest

import format_results
import run_benchmark


ARGS = SimpleNamespace(
    data_format=None,
    warehouse_type="SERVERLESS",
    runner="databricks-sql-connector",
    cache="disabled",
    comment="",
)


def row(query_index, repetition, latency="1.23456", status="success"):
    return {
        "test_id": "test",
        "workload": "tpch",
        "scale": "sf1",
        "warehouse_id": "warehouse",
        "warehouse_size": "Small",
        "query_index": query_index,
        "repetition": str(repetition),
        "status": status,
        "latency_seconds": latency if status == "success" else "",
        "statement_id": f"statement-{query_index}-{repetition}",
        "start_time": "2026-01-01T00:00:00+00:00",
        "end_time": "2026-01-01T00:00:01+00:00",
        "error": "query failed" if status != "success" else "",
        "row_count": "1" if status == "success" else "",
    }


def complete_rows():
    return [row(f"q{query:02d}", repetition) for query in range(1, 23) for repetition in range(3)]


@pytest.mark.parametrize("auth_mode", ["token", "pat", "oauth-m2m"])
def test_authentication_mode_survives_csv_to_json(auth_mode):
    rows = [{**execution, "auth_mode": auth_mode} for execution in complete_rows()]

    result = format_results.build(rows, ARGS)

    assert result["auth_mode"] == auth_mode
    assert result["is_complete"] is True


def test_legacy_csv_leaves_authentication_unknown():
    result = format_results.build(complete_rows(), ARGS)
    assert result["auth_mode"] is None
    assert result["connector_version"] is None
    assert result["kernel_version"] is None


def test_connector_versions_survive_csv_and_json_roundtrip(monkeypatch, tmp_path):
    versions = {"databricks-sql-connector": "4.9.0", "databricks-sql-kernel": "1.4.0"}
    monkeypatch.setattr(run_benchmark.metadata, "version", versions.__getitem__)
    timings = [run_benchmark.Timing(
        execution["query_index"], int(execution["repetition"]), execution["status"],
        float(execution["latency_seconds"]), execution["statement_id"], execution["start_time"],
        execution["end_time"], None, 1,
    ) for execution in complete_rows()]
    output = tmp_path / "results.csv"
    run_benchmark.write_csv(timings, str(output), "test", "tpch", "sf1", "warehouse", "name",
                            "Small", "REAL-TIME", auth_mode="oauth-m2m")
    with output.open() as handle:
        rows = list(csv.DictReader(handle))

    result = json.loads(format_results.dumps(format_results.build(rows, ARGS)))

    assert result["connector_version"] == "4.9.0"
    assert result["kernel_version"] == "1.4.0"
    assert result["auth_mode"] == "oauth-m2m"
    assert result["is_complete"] is True


@pytest.mark.parametrize("field", ["connector_version", "kernel_version"])
def test_mixed_connector_versions_have_no_workload_aggregate(field):
    rows = [{**execution, "connector_version": "4.9.0", "kernel_version": "1.4.0"}
            for execution in complete_rows()]
    rows[-1][field] = "different-version"

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["sum_of_warm"] is None
    assert result["workload_summary"]["geomean_of_warm"] is None
    assert any(f"inconsistent {field}" in issue for issue in result["validation_issues"])


def test_mixed_authentication_modes_have_no_workload_aggregate():
    rows = [{**execution, "auth_mode": "oauth-m2m"} for execution in complete_rows()]
    rows[-1]["auth_mode"] = "token"

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["sum_of_warm"] is None
    assert any("inconsistent auth_mode" in issue for issue in result["validation_issues"])


def test_unknown_authentication_mode_is_rejected():
    rows = complete_rows()
    rows[-1]["auth_mode"] = "unrecognized"
    with pytest.raises(ValueError, match="auth_mode"):
        format_results.build(rows, ARGS)


def test_complete_result_rounds_and_summarizes_latency():
    rows = complete_rows()
    rows[0]["latency_seconds"] = "9.87654"
    rows[1]["latency_seconds"] = "2.34567"
    rows[2]["latency_seconds"] = "1.11119"

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is True
    assert result["result"][0] == [9.877, 2.346, 1.111]
    assert result["repetition_roles"] == ["unclassified", "warm_score", "warm_score"]
    assert result["query_warm_summary"]["q01"] == {
        "best_seconds": 1.111, "mean_seconds": 1.728,
    }
    assert result["row_count_validation"]["consistent_queries"] == 22
    assert not {"query_indexes", "warm_min_seconds", "mean_seconds"} & result.keys()
    assert result["workload_summary"] == {
        "expected_queries": 22,
        "observed_queries": 22,
        "succeeded_queries": 22,
        "sum_of_warm": 27.037,
        "geomean_of_warm": round(
            math.exp((math.log(1.11119) + 21 * math.log(1.23456)) / 22), 3
        ),
        "start_time": "2026-01-01T00:00:00+00:00",
        "end_time": "2026-01-01T00:00:01+00:00",
    }

    rendered = format_results.dumps(result)
    assert json.loads(rendered) == result
    assert "    [9.877, 2.346, 1.111]" in rendered
    assert rendered.count("    [") == 22


def verified_score_inputs():
    rows = [{**execution, "warehouse_type": "REAL-TIME", "query_source": "bundled",
             "cache": "disabled", "requested_runs": "3", "catalog": "benchmark",
             "schema": "benchmark_tpch_sf1", "warehouse_state_before": "RUNNING",
             "warehouse_type_before": "REAL-TIME", "warehouse_size_before": "Small",
             "warehouse_state_after": "RUNNING", "warehouse_type_after": "REAL-TIME",
             "warehouse_size_after": "Small"} for execution in complete_rows()]
    statement_ids = sorted(execution["statement_id"] for execution in rows)
    statement_digest = hashlib.sha256("\n".join(statement_ids).encode()).hexdigest()
    table_names = ("region", "nation", "supplier", "customer", "part", "partsupp",
                   "orders", "lineitem")
    table_versions = {name: {"table_id": f"id-{name}", "version": 1}
                      for name in table_names}
    args = SimpleNamespace(**{**vars(ARGS),
                              "warehouse_activity": {
                                  "verdict": "clean",
                                  "reason": "no_overlapping_unexpected_queries",
                                  "warehouse_id": "warehouse",
                                  "window_start_utc": "2026-01-01T00:00:00+00:00",
                                  "window_end_utc": "2026-01-01T00:00:01+00:00",
                                  "window_time_basis": "server_aligned",
                                  "clock_uncertainty_ms": 0,
                                  "full_visibility_verified": True,
                                  "history_complete": True,
                                  "pages_scanned": 1,
                                  "expected_statement_count": 66,
                                  "observed_final_statement_count": 66,
                                  "observed_completed_statement_count": 66,
                                  "expected_statement_ids_sha256": statement_digest,
                                  "observed_final_statement_ids_sha256": statement_digest,
                                  "observed_completed_statement_ids_sha256": statement_digest,
                                  "unexpected_query_count": 0,
                                  "unidentified_overlap_count": 0,
                              },
                              "warehouse_check": {
                                  "warehouse_id": "warehouse",
                                  "interval_start": "2026-01-01T00:00:00+00:00",
                                  "interval_end": "2026-01-01T00:00:01+00:00",
                                  "server_interval_start": "2026-01-01T00:00:00+00:00",
                                  "server_interval_end": "2026-01-01T00:00:01+00:00",
                                  "clock": {"verdict": "verified", "offset_lower_ms": 0,
                                            "offset_upper_ms": 0},
                                  "lifecycle": {
                                  "source": "system.compute.warehouse_events",
                                  "warehouse_id": "warehouse",
                                  "start_time": "2026-01-01T00:00:00+00:00",
                                  "end_time": "2026-01-01T00:00:01+00:00",
                                  "checked_at": "2026-01-01T00:00:02+00:00",
                                  "verdict": "clean", "scan_complete": True,
                                  "reason": "no_lifecycle_event_currently_observed",
                                  "event_feed_lag_possible": True,
                              }},
                              "data_validation": {
                                  "verdict": "pass", "reason": "all_tables_verified",
                                  "test_id": "test", "workload": "tpch", "scale": "sf1",
                                  "warehouse_id": "warehouse", "catalog": "benchmark",
                                  "schema": "benchmark_tpch_sf1",
                                  "checked_tables": 8,
                                  "table_inspection": [
                                      {"table": name, "schema": "matched", "format": "delta",
                                       "table_type": "MANAGED", "required_properties": "matched",
                                       "statistics": {"table": "present", "columns": "present"}}
                                      for name in table_names
                                  ],
                                  "versions_before": table_versions,
                                  "versions_after": table_versions,
                                  "versions_before_captured_at": "2025-12-31T23:59:59+00:00",
                                  "versions_after_captured_at": "2026-01-01T00:00:02+00:00",
                                  "data_format": "Delta; delta.parquet.format.version=2.12.0",
                              }})
    return rows, args


@pytest.mark.parametrize("field,value", [
    ("warehouse_id", "another-warehouse"),
    ("window_end_utc", "2025-12-31T23:59:59+00:00"),
    ("full_visibility_verified", False),
    ("history_complete", False),
    ("observed_completed_statement_count", 0),
    ("observed_completed_statement_ids_sha256", "0" * 64),
    ("expected_statement_ids_sha256", "0" * 64),
    ("unexpected_query_count", 1),
])
def test_clean_activity_from_another_or_incomplete_run_cannot_admit_score(field, value):
    rows, args = verified_score_inputs()
    args.warehouse_activity[field] = value

    result = format_results.build(rows, args)

    assert result["comparison_eligible"] is False
    assert result["warehouse_activity"]["verdict"] == "unverified"
    assert result["warehouse_activity"]["reason"] == "query_history_evidence_not_bound_to_run"


@pytest.mark.parametrize("reason", [
    "query_history_not_checked", "query_history_unavailable",
    "expected_statements_missing_or_not_finished", "history_scan_timeout",
    "full_visibility_not_verified",
])
def test_missing_or_partial_history_does_not_block_client_score(reason):
    rows, args = verified_score_inputs()
    if reason == "query_history_not_checked":
        args.warehouse_activity = None
    else:
        args.warehouse_activity.update(
            verdict="unverified", reason=reason, observed_completed_statement_count=36,
            full_visibility_verified=(reason != "full_visibility_not_verified"))
    result = format_results.build(rows, args)
    assert len(rows) == 66 and result["is_complete"] is True
    assert result["comparison_eligible"] is True
    assert result["official_warm_summary"]["sum_of_warm"] == 27.16
    assert result["warehouse_activity"]["verdict"] == "unverified"


@pytest.mark.parametrize("reason", [
    "server_clock_unverified",
    "query_history_evidence_not_bound_to_run", "query_history_check_failed",
    "incomplete_query_history_rows", "unknown_reason",
])
def test_other_unverified_activity_remains_blocking(reason):
    rows, args = verified_score_inputs()
    args.warehouse_activity = {"verdict": "unverified", "reason": reason,
                               "unexpected_query_count": 0}
    result = format_results.build(rows, args)
    assert result["comparison_eligible"] is False
    assert "warehouse activity unverified" in result["comparison_issues"]


@pytest.mark.parametrize("field,value", [
    ("unexpected_query_count", 1), ("unidentified_overlap_count", 1),
    ("warehouse_id", "another"),
    ("window_end_utc", "2025-12-31T23:59:59+00:00"),
])
def test_optional_history_reason_does_not_override_conflicting_evidence(field, value):
    rows, args = verified_score_inputs()
    args.warehouse_activity.update(verdict="unverified", reason="history_scan_timeout")
    args.warehouse_activity[field] = value
    result = format_results.build(rows, args)
    assert result["comparison_eligible"] is False
    assert result["warehouse_activity"][field] == value


def test_finished_query_can_score_before_history_metrics_are_final():
    rows, args = verified_score_inputs()
    statement_ids = sorted(execution["statement_id"] for execution in rows)
    args.warehouse_activity["observed_final_statement_count"] = 65
    args.warehouse_activity["observed_final_statement_ids_sha256"] = hashlib.sha256(
        "\n".join(statement_ids[:-1]).encode()
    ).hexdigest()

    result = format_results.build(rows, args)

    assert result["comparison_eligible"] is True
    assert result["warehouse_activity"]["observed_completed_statement_count"] == 66


def test_legacy_final_history_sidecar_remains_accepted():
    rows, args = verified_score_inputs()
    del args.warehouse_activity["observed_completed_statement_count"]
    del args.warehouse_activity["observed_completed_statement_ids_sha256"]

    assert format_results.build(rows, args)["comparison_eligible"] is True


@pytest.mark.parametrize("field,value", [
    ("test_id", "another-run"),
    ("catalog", "another-catalog"),
    ("scale", "sf1000"),
    ("versions_after_captured_at", "2025-12-31T23:59:59+00:00"),
    ("versions_after", {}),
])
def test_unverified_table_evidence_remains_diagnostic_without_blocking_score(field, value):
    rows, args = verified_score_inputs()
    args.data_validation[field] = value

    result = format_results.build(rows, args)

    assert result["comparison_eligible"] is True
    assert result["data_validation"]["verdict"] == "unverified"
    assert result["data_validation"]["reason"] == "table_validation_evidence_not_bound_to_run"


def test_official_score_requires_complete_rows_and_clean_warehouse():
    rows, args = verified_score_inputs()

    result = format_results.build(rows, args)

    assert result["is_complete"] is True
    assert result["comparison_eligible"] is True
    assert result["comparison_issues"] == []
    assert result["row_count_validation"]["consistent_queries"] == 22
    assert result["warehouse_check"]["verdict"] == "stable"
    assert result["requested_runs"] == 3
    assert result["catalog"] == "benchmark"
    assert result["schema"] == "benchmark_tpch_sf1"
    assert result["data_format"] == "Delta; delta.parquet.format.version=2.12.0"
    assert result["official_warm_summary"]["sum_of_warm"] == result["workload_summary"]["sum_of_warm"]


def test_server_aligned_lifecycle_and_activity_bind_under_clock_skew():
    rows, args = verified_score_inputs()
    args.warehouse_check["clock"].update(offset_lower_ms=60000,
                                         offset_upper_ms=60000)
    args.warehouse_check["server_interval_start"] = "2026-01-01T00:01:00+00:00"
    args.warehouse_check["server_interval_end"] = "2026-01-01T00:01:01+00:00"
    args.warehouse_check["lifecycle"]["start_time"] = "2026-01-01T00:01:00+00:00"
    args.warehouse_check["lifecycle"]["end_time"] = "2026-01-01T00:01:01+00:00"
    args.warehouse_activity["window_start_utc"] = "2026-01-01T00:01:00+00:00"
    args.warehouse_activity["window_end_utc"] = "2026-01-01T00:01:01+00:00"

    result = format_results.build(rows, args)

    assert result["comparison_eligible"] is True
    assert result["warehouse_check"]["verdict"] == "stable"
    assert result["warehouse_activity"]["verdict"] == "clean"


def test_tampered_server_window_cannot_certify_score():
    rows, args = verified_score_inputs()
    args.warehouse_check["server_interval_start"] = "2026-01-01T00:00:01+00:00"

    result = format_results.build(rows, args)

    assert result["comparison_eligible"] is False
    assert result["warehouse_check"]["reason"] == "warehouse_lifecycle_evidence_invalid"
    assert result["warehouse_activity"]["reason"] == "query_history_evidence_not_bound_to_run"


def test_returned_to_same_warehouse_size_stays_diagnostic_when_event_found():
    rows, args = verified_score_inputs()
    args.warehouse_check["lifecycle"].update(
        verdict="changed", reason="warehouse_lifecycle_event_observed",
        event_type="STARTING", scan_complete=False,
    )

    result = format_results.build(rows, args)

    assert result["is_complete"] is True
    assert result["warehouse_check"]["verdict"] == "changed"
    assert result["comparison_eligible"] is False
    assert result["official_warm_summary"]["sum_of_warm"] is None
    assert result["workload_summary"]["sum_of_warm"] is not None


def test_unavailable_event_scan_cannot_certify_same_boundary_warehouse():
    rows, args = verified_score_inputs()
    args.warehouse_check["lifecycle"].update(
        verdict="unverified", reason="warehouse_event_history_unavailable",
        scan_complete=False,
    )

    result = format_results.build(rows, args)

    assert result["is_complete"] is True
    assert result["warehouse_check"]["verdict"] == "unverified"
    assert result["comparison_eligible"] is False
    assert "warehouse lifecycle interval unverified" in result["comparison_issues"]


@pytest.mark.parametrize("location", ["outer", "inner"])
def test_wrong_warehouse_lifecycle_evidence_cannot_certify_score(location):
    rows, args = verified_score_inputs()
    if location == "outer":
        args.warehouse_check["warehouse_id"] = "other-warehouse"
    else:
        args.warehouse_check["lifecycle"]["warehouse_id"] = "other-warehouse"

    result = format_results.build(rows, args)

    assert result["is_complete"] is True
    assert result["warehouse_check"]["reason"] == "warehouse_lifecycle_evidence_invalid"
    assert result["comparison_eligible"] is False


def test_uniformly_truncated_requested_runs_are_incomplete():
    rows, args = verified_score_inputs()
    for execution in rows:
        execution["requested_runs"] = "4"

    result = format_results.build(rows, args)

    assert result["requested_runs"] == 4
    assert result["runs"] == 4
    assert result["is_complete"] is False
    assert result["comparison_eligible"] is False
    assert result["result"][0][-1] is None
    assert any("incomplete repetitions for query q01" in issue
               for issue in result["validation_issues"])


def test_legacy_csv_retains_diagnostic_timings_without_official_evidence():
    rows, args = verified_score_inputs()
    for execution in rows:
        for field in ("requested_runs", "catalog", "schema", *format_results.WAREHOUSE_BOUNDARY_FIELDS):
            execution.pop(field)

    result = format_results.build(rows, args)

    assert result["is_complete"] is True
    assert result["workload_summary"]["sum_of_warm"] is not None
    assert result["comparison_eligible"] is False
    assert "requested repetition count was not recorded" in result["comparison_issues"]
    assert "warehouse measurement boundary unverified" in result["comparison_issues"]


@pytest.mark.parametrize("field,value,verdict", [
    ("warehouse_size_after", "Medium", "changed"),
    ("warehouse_state_after", "STOPPED", "changed"),
    ("warehouse_type_after", "SERVERLESS", "changed"),
    ("warehouse_size_after", "", "unverified"),
])
def test_warehouse_change_or_unavailable_boundary_blocks_official_score(field, value, verdict):
    rows, args = verified_score_inputs()
    for execution in rows:
        execution[field] = value

    result = format_results.build(rows, args)

    assert result["is_complete"] is True
    assert result["warehouse_check"]["verdict"] == verdict
    assert result["comparison_eligible"] is False
    assert f"warehouse measurement boundary {verdict}" in result["comparison_issues"]


def test_unverified_table_format_or_incomplete_inspection_is_diagnostic():
    rows, args = verified_score_inputs()
    args.data_validation = {"verdict": "pass", "checked_tables": 7}

    result = format_results.build(rows, args)

    assert result["is_complete"] is True
    assert result["comparison_eligible"] is True
    assert result["data_validation"]["verdict"] == "unverified"
    assert result["data_format"] == "unverified"
    assert result["official_warm_summary"]["sum_of_warm"] is not None


def test_table_version_change_preserves_complete_diagnostic_run():
    rows, args = verified_score_inputs()
    args.data_validation = {
        **args.data_validation,
        "verdict": "fail",
        "reason": "table_versions_changed",
    }

    result = format_results.build(rows, args)

    assert result["is_complete"] is True
    assert result["validation_issues"] == []
    assert result["workload_summary"]["succeeded_queries"] == 22
    assert result["row_count_validation"]["consistent_queries"] == 22
    assert len(result["result"]) == 22
    assert all(len(repetitions) == 3 and all(value is not None for value in repetitions)
               for repetitions in result["result"])
    assert result["workload_summary"]["sum_of_warm"] is not None
    assert result["comparison_eligible"] is False
    assert "benchmark table validation failed" in result[
        "comparison_issues"]
    assert result["official_warm_summary"] == {
        "sum_of_warm": None, "geomean_of_warm": None}
    assert result["data_validation"]["reason"] == "table_versions_changed"


@pytest.mark.parametrize("verdict", ["pass", "unverified"])
def test_changed_bound_table_snapshot_blocks_even_if_sidecar_does_not_fail(verdict):
    rows, args = verified_score_inputs()
    args.data_validation["verdict"] = verdict
    args.data_validation["versions_after"] = {
        name: dict(snapshot) for name, snapshot in args.data_validation["versions_after"].items()
    }
    args.data_validation["versions_after"]["lineitem"]["version"] += 1
    result = format_results.build(rows, args)
    assert result["data_validation"]["verdict"] == "fail"
    assert result["data_validation"]["reason"] == "table_identity_or_version_changed"
    assert result["comparison_eligible"] is False
    assert "benchmark table validation failed" in result["comparison_issues"]


@pytest.mark.parametrize("change, issue", [
    ("interference", "warehouse activity interference"),
    ("unverified", "warehouse activity unverified"),
    ("cached", "SQL result cache was not disabled"),
    ("custom", "canonical bundled queries were not verified"),
])
def test_diagnostic_result_retains_warm_metrics_but_has_no_official_score(change, issue):
    rows, args = verified_score_inputs()
    if change in ("interference", "unverified"):
        args.warehouse_activity = {"verdict": change, "reason": "observed"}
    elif change == "cached":
        for execution in rows:
            execution["cache"] = "enabled"
    elif change == "custom":
        for execution in rows:
            execution["query_source"] = "custom"

    result = format_results.build(rows, args)

    assert result["is_complete"] is True
    assert result["comparison_eligible"] is False
    assert issue in result["comparison_issues"]
    assert result["official_warm_summary"]["sum_of_warm"] is None
    assert result["workload_summary"]["sum_of_warm"] is not None


def test_failure_is_published_as_incomplete_without_latency():
    rows = complete_rows()
    rows[-1] = row("q22", 2, status="error")

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["failed_executions"] == 1
    assert result["result"][-1][-1] is None
    assert result["errors"][0]["query_index"] == "q22"
    assert result["workload_summary"]["succeeded_queries"] == 21
    assert result["workload_summary"]["sum_of_warm"] is None
    assert result["workload_summary"]["geomean_of_warm"] is None


@pytest.mark.parametrize("latency", ["", "nan", "inf", "-inf", "-1", "invalid"])
def test_invalid_success_latency_is_not_published_as_complete(latency):
    rows = complete_rows()
    rows[0]["latency_seconds"] = latency

    with pytest.raises(ValueError):
        format_results.build(rows, ARGS)


def test_zero_latency_is_valid():
    rows = complete_rows()
    rows[1]["latency_seconds"] = "0"

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is True
    assert result["result"][0][1] == 0.0
    assert result["workload_summary"]["sum_of_warm"] == 25.926
    assert result["workload_summary"]["geomean_of_warm"] == 0.0


def test_missing_and_duplicate_repetitions_are_reported():
    rows = complete_rows()[:-1]
    rows.append(row("q21", 2))

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["result"][-1][-1] is None
    assert any("missing=[2]" in issue for issue in result["validation_issues"])
    assert any("duplicate repetition 2" in issue for issue in result["validation_issues"])
    assert result["workload_summary"]["succeeded_queries"] == 20
    assert result["workload_summary"]["sum_of_warm"] is None


def test_missing_query_has_no_workload_aggregate():
    result = format_results.build(complete_rows()[:-3], ARGS)

    assert result["is_complete"] is False
    assert len(result["result"]) == 22
    assert result["result"][-1] == [None, None, None]
    assert any("q22" in issue for issue in result["validation_issues"])
    assert result["workload_summary"]["expected_queries"] == 22
    assert result["workload_summary"]["observed_queries"] == 21
    assert result["workload_summary"]["succeeded_queries"] == 21
    assert result["workload_summary"]["sum_of_warm"] is None
    assert result["workload_summary"]["geomean_of_warm"] is None


def test_tpch_results_keep_query_order_when_csv_rows_are_out_of_order():
    rows = complete_rows()
    for execution in rows[-3:]:
        execution["latency_seconds"] = "2.5"

    result = format_results.build(rows[-3:] + rows[:-3], ARGS)

    assert result["is_complete"] is True
    assert result["result"][0] == [1.235, 1.235, 1.235]
    assert result["result"][-1] == [2.5, 2.5, 2.5]


def test_unexpected_query_cannot_replace_missing_tpch_query():
    rows = complete_rows()[3:] + [row("q23", repetition) for repetition in range(3)]

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert len(result["result"]) == 22
    assert result["result"][0] == [None, None, None]
    assert any("missing tpch query indexes" in issue for issue in result["validation_issues"])
    assert any("unexpected tpch query indexes" in issue for issue in result["validation_issues"])
    assert result["workload_summary"]["observed_queries"] == 22
    assert result["workload_summary"]["succeeded_queries"] == 21


def test_missing_timestamp_invalidates_full_workload_summary():
    rows = complete_rows()
    rows[0]["start_time"] = ""

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["sum_of_warm"] is None
    assert any("missing start/end timestamps" in issue for issue in result["validation_issues"])


@pytest.mark.parametrize("field, value", [
    ("test_id", "another run"),
    ("workload", "another workload"),
    ("scale", "sf10"),
    ("warehouse_id", "another warehouse"),
    ("warehouse_name", "another warehouse"),
    ("warehouse_size", "Large"),
    ("warehouse_type", "REAL-TIME"),
])
def test_mixed_run_metadata_invalidates_workload(field, value):
    rows = complete_rows()
    rows[-1][field] = value

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["sum_of_warm"] is None
    assert any(f"inconsistent {field}" in issue for issue in result["validation_issues"])


def test_fourth_run_can_improve_warm_best_and_contributes_to_mean():
    rows = [row(f"q{query:02d}", repetition)
            for query in range(1, 23) for repetition in range(4)]
    rows[0]["latency_seconds"] = "0.0001"  # First run is excluded even when fastest.
    rows[3]["latency_seconds"] = "0.001"

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is True
    assert result["runs"] == 4
    assert result["repetition_roles"] == ["unclassified", "warm_score", "warm_score",
                                          "warm_score"]
    assert result["result"][0][3] == 0.001
    assert result["query_warm_summary"]["q01"] == {
        "best_seconds": 0.001, "mean_seconds": 0.823,
    }
    assert result["workload_summary"]["sum_of_warm"] == 25.927
    assert result["workload_summary"]["geomean_of_warm"] == round(
        math.exp((math.log(0.001) + 21 * math.log(1.23456)) / 22), 3
    )


def test_result_row_count_mismatch_blocks_warm_score():
    rows = complete_rows()
    rows[2]["row_count"] = "2"

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["succeeded_queries"] == 21
    assert result["workload_summary"]["sum_of_warm"] is None
    assert any("inconsistent returned row counts for q01" in issue
               for issue in result["validation_issues"])


def test_legacy_answer_digest_is_ignored_when_row_counts_agree():
    rows = complete_rows()
    for execution in rows:
        execution["answer_digest"] = "a" * 64
    rows[2]["answer_digest"] = "f" * 64

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is True
    assert result["workload_summary"]["succeeded_queries"] == 22
    assert result["workload_summary"]["geomean_of_warm"] is not None
    assert "answer_validation" not in result


def test_extra_warm_run_must_still_have_consistent_row_count():
    rows = [row(f"q{query:02d}", repetition)
            for query in range(1, 23) for repetition in range(4)]
    rows[3]["row_count"] = "2"

    result = format_results.build(rows, ARGS)

    assert result["repetition_roles"][-1] == "warm_score"
    assert result["is_complete"] is False
    assert result["workload_summary"]["sum_of_warm"] is None


@pytest.mark.parametrize("field", ["test_id", "warehouse_id", "workload", "scale"])
def test_missing_run_provenance_blocks_warm_score(field):
    rows = complete_rows()
    for execution in rows:
        execution[field] = ""

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["sum_of_warm"] is None
    assert any(f"missing {field}" in issue for issue in result["validation_issues"])


def test_missing_row_count_blocks_warm_score():
    rows = complete_rows()
    rows[0]["row_count"] = ""

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["sum_of_warm"] is None
    assert any("row counts" in issue for issue in result["validation_issues"])


@pytest.mark.parametrize("statement_id", [None, "", "   "])
def test_missing_statement_id_preserves_measurements_without_aggregate(statement_id):
    rows = complete_rows()
    rows[0]["statement_id"] = statement_id

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["result"][0][0] == 1.235
    assert result["workload_summary"]["sum_of_warm"] is None
    assert any("missing statement IDs" in issue for issue in result["validation_issues"])


def test_duplicate_success_statement_id_invalidates_workload():
    rows = complete_rows()
    rows[-1]["statement_id"] = rows[0]["statement_id"]

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["geomean_of_warm"] is None
    assert any("statement IDs are reused" in issue for issue in result["validation_issues"])


@pytest.mark.parametrize("start,end,issue", [
    ("invalid", "2026-01-01T00:00:01Z", "invalid or timezone-free"),
    ("2026-01-01T00:00:00", "2026-01-01T00:00:01Z", "invalid or timezone-free"),
    ("2026-01-01T00:00:02Z", "2026-01-01T00:00:01Z", "end before they start"),
])
def test_invalid_timestamp_pair_invalidates_workload(start, end, issue):
    rows = complete_rows()
    rows[0].update(start_time=start, end_time=end)

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["sum_of_warm"] is None
    assert any(issue in value for value in result["validation_issues"])


def test_timestamp_bounds_compare_instants_and_report_utc_date():
    rows = complete_rows()
    rows[0].update(start_time="2025-12-31T23:00:00.123456-02:00",
                   end_time="2025-12-31T23:00:01.123456-02:00")
    rows[-1].update(start_time="2026-01-01T01:00:00+02:00",
                    end_time="2026-01-01T01:00:01+02:00")

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is True
    assert result["date"] == "2025-12-31"
    assert result["test_start_time"] == "2025-12-31T23:00:00+00:00"
    assert result["test_end_time"] == "2026-01-01T01:00:01.123456+00:00"


@pytest.mark.parametrize("repetition", ["-1", "1000000000", None, "invalid"])
def test_invalid_repetition_indexes_are_rejected_without_sparse_allocation(repetition):
    rows = complete_rows()
    rows[0]["repetition"] = repetition
    with pytest.raises(ValueError, match="repetition index"):
        format_results.build(rows, ARGS)


@pytest.mark.parametrize("complete", [True, False])
def test_cli_exit_status_matches_completeness_and_preserves_json(monkeypatch, tmp_path, complete):
    rows = complete_rows()
    if not complete:
        rows[-1] = row("q22", 2, status="error")
    input_path = tmp_path / "results.csv"
    output_path = tmp_path / "results.json"
    with input_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(sys, "argv", ["format_results.py", "-i", str(input_path),
                                      "-o", str(output_path)])

    assert format_results.main() == (0 if complete else 1)
    compact = json.loads(output_path.read_text())
    evidence_path = tmp_path / "results.evidence.json"
    result = json.loads(evidence_path.read_text())
    assert compact == format_results.compact_result(result, evidence_path.name)
    assert compact["status"] == ("diagnostic" if complete else "incomplete")
    assert "comparison_issues" not in compact
    assert "warehouse_activity" not in compact
    assert compact["evidence_file"] == evidence_path.name
    assert result["is_complete"] is complete
    assert result["failed_executions"] == (0 if complete else 1)


def test_malformed_csv_columns_produce_actionable_error(monkeypatch, tmp_path, capsys):
    input_path = tmp_path / "results.csv"
    output_path = tmp_path / "results.json"
    input_path.write_text("query_index,status\nq01,success\n")
    monkeypatch.setattr(sys, "argv", ["format_results.py", "-i", str(input_path),
                                      "-o", str(output_path)])

    assert format_results.main() == 1
    assert "requires columns" in capsys.readouterr().err
    assert not output_path.exists()


def test_unknown_status_preserves_structured_actionable_error():
    rows = complete_rows()
    rows[0].update(status="succes", error="")

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["result"][0][0] is None
    assert result["errors"] == [{
        "query_index": "q01", "repetition": 0,
        "error": "unrecognized execution status: 'succes'",
    }]
    assert any("unrecognized execution status" in issue for issue in result["validation_issues"])


@pytest.mark.parametrize("cache", ["disabled", "enabled", "unchanged"])
def test_recorded_cache_state_takes_precedence_over_formatter_fallback(cache):
    rows = [{**execution, "cache": cache} for execution in complete_rows()]
    args = SimpleNamespace(**{**vars(ARGS), "cache": "enabled" if cache == "disabled" else "disabled"})

    result = format_results.build(rows, args)

    assert result["cache"] == cache
    assert result["is_complete"] is True


@pytest.mark.parametrize("cache", ["disabled", "enabled", "unchanged"])
def test_legacy_csv_uses_explicit_cache_fallback(cache):
    args = SimpleNamespace(**{**vars(ARGS), "cache": cache})

    result = format_results.build(complete_rows(), args)

    assert result["cache"] == cache
    assert result["is_complete"] is True


@pytest.mark.parametrize("last_cache", ["disabled", "", None])
def test_inconsistent_cache_metadata_invalidates_workload(last_cache):
    rows = [{**execution, "cache": "enabled"} for execution in complete_rows()]
    rows[-1]["cache"] = last_cache

    result = format_results.build(rows, ARGS)

    assert result["is_complete"] is False
    assert result["workload_summary"]["sum_of_warm"] is None
    assert any("inconsistent cache" in issue for issue in result["validation_issues"])


def test_unknown_recorded_cache_state_is_rejected():
    rows = complete_rows()
    rows[0]["cache"] = "false"
    with pytest.raises(ValueError, match="cache must be disabled, enabled, or unchanged"):
        format_results.build(rows, ARGS)


def test_default_data_format_does_not_claim_unverified_storage_properties():
    result = format_results.build(complete_rows(), ARGS)

    assert result["data_format"] == "unverified"


def test_verified_data_format_can_be_supplied_explicitly():
    args = SimpleNamespace(**{**vars(ARGS), "data_format": "Delta; verified table properties"})

    result = format_results.build(complete_rows(), args)

    assert result["data_format"] == "Delta; verified table properties"
