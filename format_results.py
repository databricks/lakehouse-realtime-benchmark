#!/usr/bin/env python3
"""
Turn a run_benchmark.py CSV into a short result JSON and a full evidence JSON.

For TPC-H, the JSON `result` contains 22 arrays in q01–q22 order, each holding
the per-run client wall-clock latencies. A failed or missing run is `null`;
a wholly missing query has an all-`null` array. The companion `.evidence.json` lists
failed executions under `errors` and missing queries under `validation_issues`. Per-query
detail (query_index, statement_id, returned row count, per-run timestamps)
stays in the CSV, with one row per repetition.

Returned row counts are compared across repetitions of the same query.
The first repetition has unclassified cache state. Every later repetition contributes
to the warm best and per-query warm mean.

Run, warehouse, and cache metadata come from the CSV. Flags supply the runner,
data-format, comment, and a cache fallback for older CSV files.

Example:
  ./format_results.py --input results/tpch_sf100.csv --output results/tpch_sf100.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .clock_alignment import server_aligned_interval
else:
    from clock_alignment import server_aligned_interval

# Table preparation checks row counts, not every reused table's storage properties.
# Only an independently verified --data-format value can describe those properties.
DATA_FORMAT = {
    "tpch": "unverified",
}
CACHE_STATES = ("disabled", "enabled", "unchanged")
TPCH_QUERY_INDEXES = tuple(f"q{query:02d}" for query in range(1, 23))
TPCH_TABLES = ("region", "nation", "supplier", "customer", "part", "partsupp",
               "orders", "lineitem")
EXPECTED_QUERY_INDEXES = {"tpch": TPCH_QUERY_INDEXES}
WAREHOUSE_BOUNDARY_FIELDS = (
    "warehouse_state_before", "warehouse_type_before", "warehouse_size_before",
    "warehouse_state_after", "warehouse_type_after", "warehouse_size_after",
)


def _warehouse_check_from_row(row: dict) -> dict:
    """Evaluate persisted boundary reads independently of the runner's verdict."""
    before = {name: row.get(f"warehouse_{name}_before") or ""
              for name in ("state", "type", "size")}
    after = {name: row.get(f"warehouse_{name}_after") or ""
             for name in ("state", "type", "size")}
    if any(not before[name] or not after[name] for name in before):
        verdict, reason = "unverified", "warehouse_boundary_metadata_unavailable"
    elif any(before[name] != after[name] for name in before):
        verdict, reason = "changed", "warehouse_state_type_or_size_changed"
    elif before["state"] != "RUNNING":
        verdict, reason = "changed", "warehouse_not_running_at_measurement_boundary"
    else:
        verdict, reason = "stable", "warehouse_state_type_and_size_stable"
    return {"verdict": verdict, "reason": reason, "before": before, "after": after}


def _aligned_window(submitted: object, starts: list[datetime],
                    ends: list[datetime]) -> tuple[datetime, datetime]:
    """Bind a saved server window and clock calibration to measured CSV rows."""
    if not isinstance(submitted, dict) or not starts or not ends:
        raise ValueError("server window unavailable")
    client_start = _utc_time(submitted.get("interval_start"))
    client_end = _utc_time(submitted.get("interval_end"))
    if client_start != min(starts) or client_end != max(ends):
        raise ValueError("client window does not match measured rows")
    server_start, server_end = server_aligned_interval(
        client_start, client_end, submitted.get("clock"))
    if (_utc_time(submitted.get("server_interval_start")) != server_start or
            _utc_time(submitted.get("server_interval_end")) != server_end):
        raise ValueError("server window does not match calibration")
    return server_start, server_end


def _with_lifecycle_evidence(boundary_check: dict, submitted: object,
                             warehouse_id: str, starts: list, ends: list) -> dict:
    """Require interval evidence in addition to equal warehouse boundary reads."""
    check = dict(boundary_check)
    lifecycle = submitted.get("lifecycle") if isinstance(submitted, dict) else None
    if isinstance(submitted, dict):
        for name in ("warehouse_id", "interval_start", "interval_end",
                     "server_interval_start", "server_interval_end", "clock"):
            if name in submitted:
                check[name] = submitted[name]
    if isinstance(lifecycle, dict):
        check["lifecycle"] = lifecycle
    if boundary_check["verdict"] != "stable":
        return check
    if not isinstance(lifecycle, dict):
        check.update(verdict="unverified", reason="warehouse_lifecycle_interval_unverified")
        return check
    try:
        server_start, server_end = _aligned_window(submitted, starts, ends)
        if (_utc_time(lifecycle.get("start_time")) != server_start
                or _utc_time(lifecycle.get("end_time")) != server_end
                or submitted.get("warehouse_id") != warehouse_id
                or lifecycle.get("warehouse_id") != warehouse_id
                or lifecycle.get("source") != "system.compute.warehouse_events"
                or not _utc_time(lifecycle.get("checked_at"))
                or _utc_time(lifecycle["checked_at"]) < max(ends)):
            raise ValueError("lifecycle interval does not cover benchmark")
    except (KeyError, TypeError, ValueError, OverflowError):
        check.update(verdict="unverified", reason="warehouse_lifecycle_evidence_invalid")
        return check
    verdict = lifecycle.get("verdict")
    if verdict == "changed":
        check.update(verdict="changed", reason="warehouse_lifecycle_event_observed")
    elif (verdict == "clean" and lifecycle.get("scan_complete") is True
          and lifecycle.get("reason") == "no_lifecycle_event_currently_observed"):
        check.update(verdict="stable", reason="warehouse_boundaries_and_lifecycle_stable")
    else:
        check.update(verdict="unverified", reason="warehouse_lifecycle_interval_unverified")
    return check


def _utc_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else None
    except (ValueError, OverflowError):
        return None


def _covers_measurement(before: object, after: object,
                        starts: list[datetime], ends: list[datetime]) -> bool:
    start, end = _utc_time(before), _utc_time(after)
    return bool(start and end and starts and ends
                and start <= min(starts) and end >= max(ends))


def _statement_ids_sha256(statement_ids: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(statement_ids)).encode("utf-8")).hexdigest()


def _with_activity_run_binding(activity: dict, warehouse_check: dict,
                               warehouse_id: str,
                               starts: list[datetime], ends: list[datetime],
                               statement_ids: set[str]) -> dict:
    """Reject a clean Query History sidecar from another run or incomplete scan."""
    if activity["verdict"] != "clean":
        return activity
    digest = _statement_ids_sha256(statement_ids)
    # Older sidecars recorded only final history rows. Newer sidecars also
    # accept a FINISHED execution with an end time while metrics settle.
    completed_count = activity.get("observed_completed_statement_count",
                                   activity.get("observed_final_statement_count"))
    completed_digest = activity.get("observed_completed_statement_ids_sha256",
                                    activity.get("observed_final_statement_ids_sha256"))
    try:
        server_start, server_end = _aligned_window(warehouse_check, starts, ends)
        clock = warehouse_check["clock"]
        window_bound = (
            activity.get("window_time_basis") == "server_aligned"
            and _utc_time(activity.get("window_start_utc")) == server_start
            and _utc_time(activity.get("window_end_utc")) == server_end
            and activity.get("clock_uncertainty_ms") ==
                clock["offset_upper_ms"] - clock["offset_lower_ms"])
    except (KeyError, TypeError, ValueError, OverflowError):
        window_bound = False
    valid = (
        activity.get("reason") == "no_overlapping_unexpected_queries"
        and activity.get("warehouse_id") == warehouse_id
        and window_bound
        and activity.get("full_visibility_verified") is True
        and activity.get("history_complete") is True
        and type(activity.get("pages_scanned")) is int
        and activity["pages_scanned"] >= 1
        and type(activity.get("expected_statement_count")) is int
        and activity["expected_statement_count"] == len(statement_ids)
        and type(completed_count) is int
        and completed_count == len(statement_ids)
        and activity.get("expected_statement_ids_sha256") == digest
        and completed_digest == digest
        and type(activity.get("unexpected_query_count")) is int
        and activity.get("unexpected_query_count") == 0
        and type(activity.get("unidentified_overlap_count")) is int
        and activity.get("unidentified_overlap_count") == 0
    )
    return activity if valid else {
        **activity, "verdict": "unverified",
        "reason": "query_history_evidence_not_bound_to_run",
    }


def _with_data_run_binding(data_validation: dict, test_id: str, workload: str,
                           scale: str | None, warehouse_id: str, catalog: str | None,
                           schema: str | None, starts: list[datetime],
                           ends: list[datetime]) -> dict:
    """Recheck the eight named tables and snapshots behind a passing sidecar."""
    if data_validation["verdict"] == "fail":
        return data_validation
    metadata = {"test_id": test_id, "workload": workload, "scale": scale,
                "warehouse_id": warehouse_id, "catalog": catalog, "schema": schema}
    inspection = data_validation.get("table_inspection")
    before = data_validation.get("versions_before")
    after = data_validation.get("versions_after")
    # A complete, run-bound pair of differing snapshots is an observed change,
    # even if a sidecar incorrectly claims that validation passed.
    if (all(data_validation.get(name) == value for name, value in metadata.items())
            and isinstance(before, dict) and isinstance(after, dict)
            and set(before) == set(TPCH_TABLES) and set(after) == set(TPCH_TABLES)
            and all(isinstance(snapshot, dict)
                    and isinstance(snapshot.get("table_id"), str)
                    and bool(snapshot["table_id"].strip())
                    and type(snapshot.get("version")) is int and snapshot["version"] >= 0
                    for snapshot in (*before.values(), *after.values()))
            and _covers_measurement(data_validation.get("versions_before_captured_at"),
                                    data_validation.get("versions_after_captured_at"),
                                    starts, ends)
            and before != after):
        return {**data_validation, "verdict": "fail",
                "reason": "table_identity_or_version_changed"}
    if data_validation["verdict"] != "pass":
        return data_validation
    valid = (
        all(data_validation.get(name) == value for name, value in metadata.items())
        and data_validation.get("checked_tables") == len(TPCH_TABLES)
        and isinstance(inspection, list)
        and len(inspection) == len(TPCH_TABLES)
        and all(isinstance(item, dict) and isinstance(item.get("table"), str)
                for item in inspection)
        and {item["table"] for item in inspection} == set(TPCH_TABLES)
        and all(
            isinstance(item, dict)
            and item.get("schema") == "matched"
            and item.get("format") == "delta"
            and item.get("table_type") == "MANAGED"
            and item.get("required_properties") == "matched"
            and isinstance(item.get("statistics"), dict)
            and item["statistics"].get("table") == "present"
            and item["statistics"].get("columns") == "present"
            for item in inspection
        )
        and isinstance(before, dict) and isinstance(after, dict)
        and set(before) == set(TPCH_TABLES) and set(after) == set(TPCH_TABLES)
        and before == after
        and all(
            isinstance(snapshot, dict)
            and isinstance(snapshot.get("table_id"), str)
            and bool(snapshot["table_id"].strip())
            and type(snapshot.get("version")) is int
            and snapshot["version"] >= 0
            for snapshot in before.values()
        )
        and _covers_measurement(data_validation.get("versions_before_captured_at"),
                                data_validation.get("versions_after_captured_at"),
                                starts, ends)
    )
    return data_validation if valid else {
        **data_validation, "verdict": "unverified",
        "reason": "table_validation_evidence_not_bound_to_run",
    }


def build(rows: list, args: argparse.Namespace) -> dict:
    """Assemble the result dict from CSV rows (list of dicts)."""
    if not rows:
        raise ValueError("no rows in input CSV")
    required_fields = {"query_index", "repetition", "status", "latency_seconds"}
    if any(not required_fields.issubset(row) for row in rows):
        raise ValueError(f"input CSV requires columns: {', '.join(sorted(required_fields))}")

    test_id = rows[0].get("test_id", "")
    workload = rows[0].get("workload", "")
    scale = rows[0].get("scale") or None
    warehouse_id = rows[0].get("warehouse_id", "")
    warehouse_size = rows[0].get("warehouse_size") or None
    warehouse_type = rows[0].get("warehouse_type") or args.warehouse_type or "UNKNOWN"
    catalog = rows[0].get("catalog") or None
    schema = rows[0].get("schema") or None
    warehouse_check = _warehouse_check_from_row(rows[0])
    # Older CSV files did not record authentication; leave their mode unknown.
    auth_mode = rows[0].get("auth_mode") or None
    connector_version = rows[0].get("connector_version") or None
    kernel_version = rows[0].get("kernel_version") or None
    query_source = rows[0].get("query_source") or "unknown"
    cache = rows[0].get("cache") or args.cache
    activity = getattr(args, "warehouse_activity", None) or {
        "verdict": "unverified", "reason": "query_history_not_checked",
    }
    if not isinstance(activity, dict) or activity.get("verdict") not in (
            "clean", "interference", "unverified"):
        raise ValueError("warehouse_activity must have a clean, interference, or unverified verdict")
    data_validation = getattr(args, "data_validation", None) or {
        "verdict": "unverified", "reason": "benchmark_tables_not_checked", "checked_tables": 0,
    }
    if not isinstance(data_validation, dict) or data_validation.get("verdict") not in (
            "pass", "fail", "unverified"):
        raise ValueError("data_validation must have a pass, fail, or unverified verdict")
    if any(row.get("auth_mode") not in (None, "", "token", "pat", "oauth-m2m") for row in rows):
        raise ValueError("auth_mode must be token, pat, or oauth-m2m when recorded")
    if any(row.get("cache") not in (None, "", *CACHE_STATES) for row in rows):
        raise ValueError("cache must be disabled, enabled, or unchanged when recorded")
    if cache not in CACHE_STATES:
        raise ValueError("cache fallback must be disabled, enabled, or unchanged")
    if query_source not in ("bundled", "custom", "unknown"):
        raise ValueError("query_source must be bundled, custom, or unknown")
    # Group runs by query, preserving first-seen order for noncanonical workloads.
    by_query: "OrderedDict[str, dict]" = OrderedDict()
    row_counts: "OrderedDict[str, dict]" = OrderedDict()
    errors = []
    validation_issues = []
    for field in ("test_id", "workload", "warehouse_id"):
        if not str(rows[0].get(field) or "").strip():
            validation_issues.append(f"missing {field} in run metadata")
    requested_runs = None
    raw_requested_runs = str(rows[0].get("requested_runs") or "").strip()
    if raw_requested_runs:
        try:
            requested_runs = int(raw_requested_runs)
        except ValueError:
            validation_issues.append("invalid requested_runs in run metadata")
        else:
            if requested_runs < 3:
                validation_issues.append("requested_runs must be at least 3")
            if requested_runs > len(rows):
                validation_issues.append("requested_runs exceeds the number of execution rows")
    # A table change invalidates comparison eligibility, but the query workload
    # remains complete when every requested execution and row-count check passed.
    # Keep its timings available as diagnostic evidence below.
    passed_warehouse_check = getattr(args, "warehouse_check", None)
    if (any(rows[0].get(field) for field in WAREHOUSE_BOUNDARY_FIELDS)
            and isinstance(passed_warehouse_check, dict)
            and any(boundary in passed_warehouse_check for boundary in ("before", "after"))):
        if not isinstance(passed_warehouse_check, dict) or any(
                (passed_warehouse_check.get(boundary) or {}).get(name) !=
                warehouse_check[boundary][name]
                for boundary in ("before", "after") for name in ("state", "type", "size")):
            validation_issues.append("warehouse boundary evidence differs from CSV")
    if warehouse_check["verdict"] == "stable" and (
            warehouse_check["before"]["size"] != warehouse_size
            or warehouse_check["before"]["type"] != warehouse_type):
        validation_issues.append("warehouse metadata differs from measurement boundary")
    if workload == "tpch" and not scale:
        validation_issues.append("missing scale in TPC-H run metadata")
    duplicate_queries = set()
    starts, ends = [], []
    missing_timestamp_rows = 0
    invalid_timestamp_rows = 0
    reversed_timestamp_rows = 0
    missing_statement_rows = 0
    duplicate_statement_ids = set()
    statement_ids = set()
    missing_row_count_rows = 0
    invalid_row_count_rows = 0
    for field in ("test_id", "workload", "scale", "warehouse_id", "warehouse_name",
                  "warehouse_size", "warehouse_type", "auth_mode", "connector_version",
                  "kernel_version", "cache", "query_source", "requested_runs",
                  "catalog", "schema", *WAREHOUSE_BOUNDARY_FIELDS):
        first_value = rows[0].get(field) or ""
        differing_rows = sum((row.get(field) or "") != first_value for row in rows[1:])
        if differing_rows:
            validation_issues.append(f"inconsistent {field} across {differing_rows} execution rows")
    for r in rows:
        query_index = r["query_index"]
        if not query_index:
            raise ValueError("execution rows require a query index")
        try:
            rep = int(r["repetition"])
        except (TypeError, ValueError):
            raise ValueError(f"invalid repetition index for query {query_index}") from None
        # A complete contiguous run cannot contain an index outside its row count.
        # Bound malformed sparse inputs before allocating the per-repetition arrays.
        if rep < 0 or rep >= len(rows):
            raise ValueError(f"invalid repetition index for query {query_index}: {rep}")
        status = r["status"]
        ok = status == "success"
        if status not in ("success", "error"):
            validation_issues.append(
                f"unrecognized execution status {status!r} for query {query_index}, repetition {rep}"
            )
        try:
            latency = float(r["latency_seconds"]) if ok else None
        except (TypeError, ValueError):
            raise ValueError(f"invalid latency for query {query_index}, repetition {rep}") from None
        if ok and (not math.isfinite(latency) or latency < 0):
            raise ValueError(f"invalid latency for query {query_index}, repetition {rep}: {latency}")
        query_runs = by_query.setdefault(query_index, {})
        if rep in query_runs:
            validation_issues.append(f"duplicate repetition {rep} for query {query_index}")
            duplicate_queries.add(query_index)
        query_runs[rep] = latency
        if ok:
            raw_row_count = str(r.get("row_count") or "").strip()
            row_count = None
            if not raw_row_count:
                missing_row_count_rows += 1
            else:
                try:
                    row_count = int(raw_row_count)
                    if row_count < 0:
                        raise ValueError("negative row count")
                except ValueError:
                    invalid_row_count_rows += 1
                    row_count = None
            row_counts.setdefault(query_index, {})[rep] = row_count
        if not r.get("start_time") or not r.get("end_time"):
            missing_timestamp_rows += 1
        else:
            try:
                start = datetime.fromisoformat(r["start_time"])
                end = datetime.fromisoformat(r["end_time"])
                if start.tzinfo is None or end.tzinfo is None:
                    raise ValueError("timestamps must include their UTC offset")
                start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
            except (TypeError, ValueError, OverflowError):
                invalid_timestamp_rows += 1
            else:
                if end < start:
                    reversed_timestamp_rows += 1
                else:
                    starts.append(start)
                    ends.append(end)
        if ok:
            statement_id = (r.get("statement_id") or "").strip()
            if not statement_id:
                missing_statement_rows += 1
            elif statement_id in statement_ids:
                duplicate_statement_ids.add(statement_id)
            else:
                statement_ids.add(statement_id)
        if not ok:
            detail = r.get("error") or (
                f"unrecognized execution status: {status!r}" if status != "error"
                else "query execution failed without an error message"
            )
            errors.append({"query_index": query_index, "repetition": rep, "error": detail})

    if missing_timestamp_rows:
        validation_issues.append(
            f"{missing_timestamp_rows} execution rows are missing start/end timestamps"
        )
    if invalid_timestamp_rows:
        validation_issues.append(
            f"{invalid_timestamp_rows} execution rows have invalid or timezone-free timestamps"
        )
    if reversed_timestamp_rows:
        validation_issues.append(
            f"{reversed_timestamp_rows} execution rows end before they start"
        )
    if missing_statement_rows:
        validation_issues.append(
            f"{missing_statement_rows} successful execution rows are missing statement IDs"
        )
    if duplicate_statement_ids:
        validation_issues.append(
            f"{len(duplicate_statement_ids)} statement IDs are reused by successful execution rows"
        )
    if missing_row_count_rows:
        validation_issues.append(f"{missing_row_count_rows} successful execution rows lack row counts")
    if invalid_row_count_rows:
        validation_issues.append(f"{invalid_row_count_rows} successful execution rows have invalid row counts")

    expected_query_indexes = EXPECTED_QUERY_INDEXES.get(workload)
    if expected_query_indexes is not None:
        expected_set = set(expected_query_indexes)
        missing_queries = sorted(expected_set - by_query.keys())
        unexpected_queries = sorted(by_query.keys() - expected_set)
        if missing_queries:
            validation_issues.append(f"missing {workload} query indexes: {missing_queries}")
        if unexpected_queries:
            validation_issues.append(f"unexpected {workload} query indexes: {unexpected_queries}")
    query_indexes = expected_query_indexes or tuple(by_query)
    expected_queries = len(expected_query_indexes) if expected_query_indexes is not None else None

    # Compare with the requested count. Inferring it from the CSV would accept a
    # uniformly truncated run (for example, three rows per query from a four-run job).
    observed_runs = max((max(reps) + 1 for reps in by_query.values() if reps), default=0)
    bounded_requested_runs = min(requested_runs, len(rows) + 1) if requested_runs else 0
    runs = max(3, observed_runs, bounded_requested_runs)
    if observed_runs < 3:
        validation_issues.append(f"fewer than 3 repetitions were observed (found {observed_runs})")
    expected_repetitions = set(range(bounded_requested_runs or runs))
    for query_index, reps in by_query.items():
        actual_repetitions = set(reps)
        if actual_repetitions != expected_repetitions:
            missing = sorted(expected_repetitions - actual_repetitions)
            extra = sorted(actual_repetitions - expected_repetitions)
            validation_issues.append(
                f"incomplete repetitions for query {query_index}: missing={missing}, extra={extra}"
            )
    consistent_queries = set()
    for query_index, checks in row_counts.items():
        counts = {count for count in checks.values() if count is not None}
        if len(counts) > 1:
            validation_issues.append(f"inconsistent returned row counts for {query_index}")
        if (set(checks) == expected_repetitions and len(counts) == 1
                and all(count is not None for count in checks.values())):
            consistent_queries.add(query_index)

    result = []
    warm_min_raw = []
    query_warm_summary = {}
    for query_index in query_indexes:
        reps = by_query.get(query_index, {})
        ordered = [reps.get(k) for k in range(runs)]
        result.append([round(value, 3) if value is not None else None for value in ordered])
        # All executions after the first are warm candidates, including runs 4+.
        warm = [value for value in ordered[1:] if value is not None]
        warm_best = min(warm) if warm else None
        warm_min_raw.append(warm_best)
        query_warm_summary[query_index] = {
            "best_seconds": round(warm_best, 3) if warm_best is not None else None,
            "mean_seconds": round(math.fsum(warm) / len(warm), 3) if warm else None,
        }

    succeeded_queries = sum(
        query_index not in duplicate_queries
        and query_index in consistent_queries
        and set(by_query.get(query_index, {})) == expected_repetitions
        and all(value is not None for value in by_query[query_index].values())
        for query_index in query_indexes
    )
    warehouse_check = _with_lifecycle_evidence(
        warehouse_check, passed_warehouse_check, warehouse_id, starts, ends,
    )
    activity = _with_activity_run_binding(
        activity, warehouse_check, warehouse_id, starts, ends, statement_ids,
    )
    data_validation = _with_data_run_binding(
        data_validation, test_id, workload, scale, warehouse_id, catalog, schema,
        starts, ends,
    )
    is_complete = not errors and not validation_issues
    # An incomplete workload must not have a comparable workload-level latency.
    if is_complete:
        warm_values = [value for value in warm_min_raw if value is not None]
        sum_of_warm = round(math.fsum(warm_values), 3)
        geomean_of_warm = (
            0.0 if 0.0 in warm_values else
            round(math.exp(math.fsum(math.log(value) for value in warm_values) /
                           len(warm_values)), 3)
        )
    else:
        sum_of_warm = None
        geomean_of_warm = None

    test_start = min(starts).isoformat() if starts else None
    test_end = max(ends).isoformat() if ends else None
    date = (test_start[:10] if test_start else "")

    data_format = (args.data_format or data_validation.get("data_format")
                   or DATA_FORMAT.get(workload, "unverified"))

    comparison_issues = []
    if not is_complete:
        comparison_issues.append("incomplete workload")
    if workload != "tpch" or scale not in ("sf1", "sf10", "sf100", "sf1000"):
        comparison_issues.append("unsupported workload or scale for an official score")
    if requested_runs is None:
        comparison_issues.append("requested repetition count was not recorded")
    if not catalog or not schema:
        comparison_issues.append("benchmark catalog or schema was not recorded")
    if warehouse_type != "REAL-TIME" or not warehouse_size:
        comparison_issues.append("warehouse is not verified Lakehouse//RT with a size")
    if warehouse_check["verdict"] != "stable":
        part = ("warehouse lifecycle interval" if
                warehouse_check["reason"].startswith("warehouse_lifecycle") else
                "warehouse measurement boundary")
        comparison_issues.append(f"{part} {warehouse_check['verdict']}")
    if cache != "disabled":
        comparison_issues.append("SQL result cache was not disabled")
    if query_source != "bundled":
        comparison_issues.append("canonical bundled queries were not verified")
    # Missing Query History and lagging statement matches are optional; other
    # unverified isolation evidence and any observed overlap remain blocking.
    optional_history_reasons = {
        "query_history_not_checked", "query_history_unavailable",
        "expected_statements_missing_or_not_finished", "history_scan_timeout",
        "full_visibility_not_verified",
    }
    no_reported_overlap = all(
        field not in activity or (type(activity[field]) is int and activity[field] == 0)
        for field in ("unexpected_query_count", "unidentified_overlap_count")
    )
    # If a scan produced evidence, bind its warehouse and window to this run.
    # The no-sidecar case has no scan evidence to bind.
    history_bound = (activity.get("reason") == "query_history_not_checked"
                     and not any(field in activity for field in (
                         "warehouse_id", "window_start_utc", "window_end_utc",
                         "window_time_basis", "clock_uncertainty_ms",
                         "full_visibility_verified")))
    if not history_bound:
        try:
            server_start, server_end = _aligned_window(warehouse_check, starts, ends)
            clock = warehouse_check["clock"]
            history_bound = (
                activity.get("warehouse_id") == warehouse_id
                and activity.get("window_time_basis") == "server_aligned"
                and _utc_time(activity.get("window_start_utc")) == server_start
                and _utc_time(activity.get("window_end_utc")) == server_end
                and activity.get("clock_uncertainty_ms") ==
                    clock["offset_upper_ms"] - clock["offset_lower_ms"]
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            history_bound = False
    optional_history = (activity["verdict"] == "unverified"
                        and activity.get("reason") in optional_history_reasons
                        and no_reported_overlap and history_bound)
    if activity["verdict"] != "clean" and not optional_history:
        comparison_issues.append(f"warehouse activity {activity['verdict']}")
    if data_validation["verdict"] == "fail":
        comparison_issues.append("benchmark table validation failed")
    comparison_eligible = not comparison_issues

    out = {
        "test_id": test_id,
        "warehouse_id": warehouse_id,
        "warehouse_type": warehouse_type,
        "warehouse_size": warehouse_size,
        "date": date,
        "workload": workload,
        "scale": scale,
        "catalog": catalog,
        "schema": schema,
        "runner": args.runner,
        "auth_mode": auth_mode,
        "connector_version": connector_version,
        "kernel_version": kernel_version,
        "query_source": query_source,
        "data_format": data_format,
        "cache": cache,
        "runs": runs,
        "requested_runs": requested_runs,
        "repetition_roles": ["unclassified"] + ["warm_score"] * (runs - 1),
        "query_warm_summary": query_warm_summary,
        "row_count_validation": {
            "method": "returned_row_count_across_repetitions",
            "consistent_queries": len(consistent_queries),
        },
        "warehouse_activity": activity,
        "warehouse_check": warehouse_check,
        "data_validation": data_validation,
        "comparison_eligible": comparison_eligible,
        "comparison_issues": comparison_issues,
        "official_warm_summary": {
            "sum_of_warm": sum_of_warm if comparison_eligible else None,
            "geomean_of_warm": geomean_of_warm if comparison_eligible else None,
        },
        "comment": args.comment,
        "test_start_time": test_start,
        "test_end_time": test_end,
        "is_complete": is_complete,
        "failed_executions": len(errors),
        "validation_issues": validation_issues,
        "errors": errors,
        "workload_summary": {
            "expected_queries": expected_queries or len(by_query),
            "observed_queries": len(by_query),
            "succeeded_queries": succeeded_queries,
            "sum_of_warm": sum_of_warm,
            "geomean_of_warm": geomean_of_warm,
            "start_time": test_start,
            "end_time": test_end,
        },
        "result": result,
    }
    return out


def dumps(out: dict) -> str:
    """Pretty-print JSON with one compact latency array per query."""
    lines = ["{"]
    items = list(out.items())
    for index, (key, value) in enumerate(items):
        if key == "result" and value:
            value_json = "[\n" + ",\n".join(
                "    " + json.dumps(query_runs, allow_nan=False) for query_runs in value
            ) + "\n  ]"
        else:
            value_json = json.dumps(value, indent=2, allow_nan=False).replace("\n", "\n  ")
        comma = "," if index < len(items) - 1 else ""
        lines.append(f"  {json.dumps(key)}: {value_json}{comma}")
    lines.append("}")
    return "\n".join(lines)


def compact_result(out: dict, evidence_file: str | None = None) -> dict:
    """Keep the user-facing result small while retaining the full audit record."""
    summary = out["workload_summary"]
    official = out["official_warm_summary"]
    status = ("incomplete" if not out["is_complete"] else
              "eligible" if out["comparison_eligible"] else "diagnostic")
    result = {
        "test_id": out["test_id"],
        "workload": "_".join(part for part in (out["workload"], out["scale"]) if part),
        "warehouse": f"{out['warehouse_type']} {out['warehouse_size']}".strip(),
        "status": status,
        "queries": f"{summary['succeeded_queries']}/{summary['expected_queries']}",
        "warm_sum_seconds": official["sum_of_warm"],
        "warm_geomean_seconds": official["geomean_of_warm"],
    }
    if out["failed_executions"]:
        result["failed_executions"] = out["failed_executions"]
    if evidence_file:
        result["evidence_file"] = evidence_file
    result["result"] = out["result"]
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", "-i", required=True, help="run_benchmark.py CSV path")
    p.add_argument("--output", "-o", required=True, help="Output JSON path")
    p.add_argument("--warehouse-type", default=None,
                   help="Fallback warehouse type for legacy CSV files without warehouse_type")
    p.add_argument("--runner", default="databricks-sql-connector",
                   help="Runner description")
    p.add_argument("--data-format", default=None,
                   help="Independently verified data format (default: unverified)")
    p.add_argument("--cache", default="disabled", choices=CACHE_STATES,
                   help="Fallback for CSV files without cache metadata (default: disabled)")
    p.add_argument("--activity-file", default=None,
                   help="Post-run warehouse activity JSON from the runner")
    p.add_argument("--warehouse-check-file", default=None,
                   help="Warehouse boundary and lifecycle evidence JSON from the runner")
    p.add_argument("--data-validation-file", default=None,
                   help="Run-bound before/after table validation JSON from the notebook")
    p.add_argument("--comment", default="", help="Free-text comment")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        with open(args.input, newline="") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error) as e:
        print(f"Error: unable to read input CSV: {e}", file=sys.stderr)
        return 1
    if not rows:
        print(f"Error: {args.input} has no rows", file=sys.stderr)
        return 1

    if args.activity_file:
        try:
            with open(args.activity_file, encoding="utf-8") as activity_file:
                args.warehouse_activity = json.load(activity_file)
        except (OSError, json.JSONDecodeError) as error:
            print(f"Error: unable to read warehouse activity JSON: {error}", file=sys.stderr)
            return 1
    if args.warehouse_check_file:
        try:
            with open(args.warehouse_check_file, encoding="utf-8") as check_file:
                args.warehouse_check = json.load(check_file)
        except (OSError, json.JSONDecodeError) as error:
            print(f"Error: unable to read warehouse check JSON: {error}", file=sys.stderr)
            return 1
    if args.data_validation_file:
        try:
            with open(args.data_validation_file, encoding="utf-8") as validation_file:
                args.data_validation = json.load(validation_file)
        except (OSError, json.JSONDecodeError) as error:
            print(f"Error: unable to read table validation JSON: {error}", file=sys.stderr)
            return 1

    try:
        out = build(rows, args)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    evidence_path = Path(args.output).with_name(Path(args.output).stem + ".evidence.json")
    compact = compact_result(out, evidence_path.name)
    try:
        with evidence_path.open("w") as f:
            f.write(dumps(out) + "\n")
        with open(args.output, "w") as f:
            f.write(dumps(compact) + "\n")
    except OSError as e:
        print(f"Error: unable to write result JSON or evidence: {e}", file=sys.stderr)
        return 1

    n_err = len(out["errors"])
    print(f"Wrote {args.output} and {evidence_path}: "
          f"{len(out['result'])} queries, {out['runs']} runs each"
          + (f", {n_err} failed runs" if n_err else ""), file=sys.stderr)
    if not out["is_complete"]:
        print("Error: benchmark is incomplete; inspect errors and validation_issues "
              "in the evidence JSON",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
