"""Check for other queries on a benchmark warehouse during timed executions.

The caller must independently verify that the supplied SDK client can see every
user's query history on this warehouse. A selected benchmark principal with only
CAN_USE does not establish that visibility. This check never reads query text.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import datetime, timezone
from time import monotonic, sleep
from typing import Any

from databricks.sdk.service import sql

if __package__ and "." in __package__:
    from ..clock_alignment import server_aligned_interval
else:
    from clock_alignment import server_aligned_interval


# A submitted-time range is limited to 30 days. Omitting it asks the service for
# retained history, including statements queued before the measured interval.
MAX_RANGE_MS = 30 * 24 * 60 * 60 * 1000
PAGE_SIZE = 1000
MAX_PAGES = 100
MAX_REPORTED_QUERY_IDS = 20
HISTORY_PROPAGATION_TIMEOUT_SECONDS = 60
HISTORY_PROPAGATION_POLL_SECONDS = 5


def has_workspace_admin_visibility(client: Any) -> bool:
    """Require verified workspace-admin membership before declaring history clean.

    A warehouse CAN_USE grant cannot establish visibility into other users' queries.
    Missing or inaccessible group information conservatively returns False.
    """
    try:
        user = client.current_user.me()
        groups = _field(user, "groups") or []
        if not groups and _field(user, "id"):
            groups = _field(client.users.get(_field(user, "id")), "groups") or []
        return any(
            str(_field(group, "display") or _field(group, "value") or "").casefold()
            == "admins"
            for group in groups
        )
    except Exception:
        return False


def _field(value: Any, name: str):
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _utc_ms(value: datetime, name: str) -> int:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return int(value.astimezone(timezone.utc).timestamp() * 1000)


def _time_ms(value: Any) -> int | None:
    if value is None:
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def _query_status(query: Any) -> str:
    status = _field(query, "status")
    return str(getattr(status, "value", status) or "").upper()


def _statement_ids_sha256(statement_ids: Iterable[str]) -> str:
    """Bind a history scan to its executions without copying IDs into the summary."""
    return hashlib.sha256("\n".join(sorted(statement_ids)).encode("utf-8")).hexdigest()


def observe_idle_warehouse(client: Any, warehouse_id: str) -> dict | None:
    """Record a pre-run interval during which all-user history showed no active queries."""
    try:
        if not has_workspace_admin_visibility(client):
            return None
        started = datetime.now(timezone.utc)
        terminal = {sql.QueryStatus.CANCELED, sql.QueryStatus.FAILED, sql.QueryStatus.FINISHED}
        active = [status for status in sql.QueryStatus if status not in terminal]
        page = client.query_history.list(
            filter_by=sql.QueryFilter(warehouse_ids=[warehouse_id], statuses=active),
            include_metrics=False, max_results=1,
        )
        if page is None or _field(page, "res") or _field(page, "has_next_page") or _field(page, "next_page_token"):
            return None
        return {"warehouse_id": warehouse_id, "start": started.isoformat(),
                "end": datetime.now(timezone.utc).isoformat()}
    except Exception:
        return None


def _check_warehouse_activity_once(
    client: Any,
    warehouse_id: str,
    start_time: datetime,
    end_time: datetime,
    expected_statement_ids: Iterable[str],
    *,
    full_visibility_verified: bool,
    ignored_statement_ids: Iterable[str] = (),
    history_start_ms: int | None = None,
    deadline: float | None = None,
    max_pages: int = MAX_PAGES,
) -> dict[str, Any]:
    """Scan the retained Query History once for a timed window.

    ``full_visibility_verified`` must come from an independent admin or warehouse
    permission check, not from an empty Query History response. Query History is
    filtered by submission time. Use the verified idle boundary if available,
    otherwise scan retained history for earlier submissions that could overlap.
    """
    if not isinstance(warehouse_id, str) or not warehouse_id.strip():
        raise ValueError("warehouse_id must be nonempty")
    if type(full_visibility_verified) is not bool:
        raise ValueError("full_visibility_verified must be a boolean")
    if type(max_pages) is not int or max_pages < 1:
        raise ValueError("max_pages must be a positive integer")
    window_start_ms = _utc_ms(start_time, "start_time")
    window_end_ms = _utc_ms(end_time, "end_time")
    if window_end_ms <= window_start_ms:
        raise ValueError("end_time must follow start_time")
    expected_ids = {item.strip() for item in expected_statement_ids
                    if isinstance(item, str) and item.strip()}
    ignored_ids = {item.strip() for item in ignored_statement_ids
                   if isinstance(item, str) and item.strip()}
    filter_by = sql.QueryFilter(
        warehouse_ids=[warehouse_id],
        query_start_time_range=(sql.TimeRange(start_time_ms=history_start_ms, end_time_ms=window_end_ms)
                                if history_start_ms is not None else None),
    )

    final_expected: set[str] = set()
    completed_expected: set[str] = set()
    unexpected_ids: set[str] = set()
    unidentified_overlaps = 0
    incomplete_rows = 0
    page_token = None
    seen_tokens: set[str] = set()
    pages_scanned = 0
    history_complete = False
    scan_problem = None

    while pages_scanned < max_pages:
        if pages_scanned and deadline is not None and monotonic() >= deadline:
            scan_problem = "history_scan_timeout"
            break
        try:
            response = client.query_history.list(
                filter_by=filter_by,
                include_metrics=False,
                max_results=PAGE_SIZE,
                page_token=page_token,
            )
        except Exception:
            # SDK errors can include credentials or query text. Do not persist them.
            scan_problem = "query_history_unavailable"
            break
        pages_scanned += 1
        for query in _field(response, "res") or []:
            query_warehouse = _field(query, "warehouse_id")
            if query_warehouse != warehouse_id:
                incomplete_rows += 1
                continue
            query_id = _field(query, "query_id")
            status = _query_status(query)
            query_start_ms = _time_ms(_field(query, "query_start_time_ms"))
            query_end_ms = _time_ms(_field(query, "query_end_time_ms"))
            if query_end_ms is None:
                query_end_ms = _time_ms(_field(query, "execution_end_time_ms"))
            if isinstance(query_id, str) and query_id in expected_ids:
                # A stale cursor ID from before this run must not stand in for
                # a query whose new history row has not arrived yet.
                if (status == "FINISHED" and query_start_ms is not None
                        and query_end_ms is not None
                        and query_start_ms <= query_end_ms
                        and query_start_ms < window_end_ms
                        and query_end_ms > window_start_ms):
                    completed_expected.add(query_id)
                    if _field(query, "is_final") is True:
                        final_expected.add(query_id)
                continue
            if isinstance(query_id, str) and query_id in ignored_ids:
                # Untimed clock probes may fall inside the expanded window.
                continue
            if query_start_ms is None:
                incomplete_rows += 1
                continue
            if query_start_ms >= window_end_ms:
                continue
            if query_end_ms is not None and status in {"FINISHED", "FAILED", "CANCELED"}:
                overlaps = query_end_ms > window_start_ms
            elif _field(query, "is_final") is False:
                # Still queued or running after the timed window.
                overlaps = True
            elif query_start_ms >= window_start_ms:
                overlaps = True
            else:
                # A final query that began before the window needs an end time
                # before we can rule out overlap.
                incomplete_rows += 1
                continue
            if overlaps:
                if isinstance(query_id, str) and query_id:
                    unexpected_ids.add(query_id)
                else:
                    unidentified_overlaps += 1

        has_next_page = _field(response, "has_next_page")
        next_page_token = _field(response, "next_page_token")
        if has_next_page is False and next_page_token:
            scan_problem = "inconsistent_pagination"
            break
        if has_next_page is not True and not next_page_token:
            # The API can omit false booleans on the final page.
            history_complete = True
            break
        if has_next_page is not True or not next_page_token:
            scan_problem = "incomplete_pagination"
            break
        if next_page_token in seen_tokens:
            scan_problem = "pagination_cycle"
            break
        seen_tokens.add(next_page_token)
        page_token = next_page_token
    else:
        scan_problem = "page_limit_reached"

    unexpected_count = len(unexpected_ids) + unidentified_overlaps
    if unexpected_count:
        verdict, reason = "interference", "overlapping_unexpected_query"
    elif scan_problem:
        verdict, reason = "unverified", scan_problem
    elif not full_visibility_verified:
        verdict, reason = "unverified", "full_visibility_not_verified"
    elif incomplete_rows:
        verdict, reason = "unverified", "incomplete_query_history_rows"
    elif not expected_ids:
        verdict, reason = "unverified", "missing_expected_statement_ids"
    elif completed_expected != expected_ids:
        verdict, reason = "unverified", "expected_statements_missing_or_not_finished"
    elif not history_complete:
        verdict, reason = "unverified", "incomplete_pagination"
    else:
        verdict, reason = "clean", "no_overlapping_unexpected_queries"

    return {
        "verdict": verdict,
        "reason": reason,
        "warehouse_id": warehouse_id,
        "window_start_utc": start_time.astimezone(timezone.utc).isoformat(),
        "window_end_utc": end_time.astimezone(timezone.utc).isoformat(),
        "full_visibility_verified": full_visibility_verified,
        "history_complete": history_complete,
        "pages_scanned": pages_scanned,
        "history_start_ms": history_start_ms,
        "expected_statement_count": len(expected_ids),
        "expected_statement_ids_sha256": _statement_ids_sha256(expected_ids),
        "observed_final_statement_count": len(final_expected),
        "observed_final_statement_ids_sha256": _statement_ids_sha256(final_expected),
        "observed_completed_statement_count": len(completed_expected),
        "observed_completed_statement_ids_sha256": _statement_ids_sha256(completed_expected),
        "unexpected_query_count": unexpected_count,
        "unexpected_query_ids": sorted(unexpected_ids)[:MAX_REPORTED_QUERY_IDS],
        "unidentified_overlap_count": unidentified_overlaps,
    }


def check_warehouse_activity(
    client: Any,
    warehouse_id: str,
    start_time: datetime,
    end_time: datetime,
    expected_statement_ids: Iterable[str],
    *,
    full_visibility_verified: bool,
    clock_calibration: dict | None = None,
    idle_observation: dict | None = None,
    internal_statement_ids: Iterable[str] = (),
    max_pages: int = MAX_PAGES,
    history_wait_seconds: int = HISTORY_PROPAGATION_TIMEOUT_SECONDS,
    history_poll_seconds: int = HISTORY_PROPAGATION_POLL_SECONDS,
) -> dict[str, Any]:
    """Check isolation after measurement, allowing Query History time to settle.

    Retry only when expected statements have not appeared or become final. Each
    attempt covers the same submission interval, so an unexpected query
    stops the check immediately. A deadline leaves lagging history unverified.
    """
    if type(history_wait_seconds) is not int or history_wait_seconds < 0:
        raise ValueError("history_wait_seconds must be a nonnegative integer")
    if type(history_poll_seconds) is not int or history_poll_seconds < 1:
        raise ValueError("history_poll_seconds must be a positive integer")
    # Notebook callers supply a generator; retain its IDs across retries.
    expected_ids = tuple(expected_statement_ids)
    try:
        server_start, server_end = server_aligned_interval(
            start_time, end_time, clock_calibration)
        probe_ids = clock_calibration["probe_statement_ids"]
        if (not isinstance(probe_ids, list) or len(probe_ids) != 2 or
                any(not isinstance(item, str) or not item for item in probe_ids)):
            raise ValueError("server clock probe IDs unavailable")
        ignored_ids = [*probe_ids, *(item for item in internal_statement_ids
                                     if isinstance(item, str) and item)]
    except (KeyError, TypeError, ValueError):
        return {"verdict": "unverified", "reason": "server_clock_unverified",
                "warehouse_id": warehouse_id, "unexpected_query_count": 0,
                "expected_statement_count": len(expected_ids)}
    history_start_ms = None
    if isinstance(idle_observation, dict) and idle_observation.get("warehouse_id") == warehouse_id:
        try:
            first, last = server_aligned_interval(
                datetime.fromisoformat(idle_observation["start"]),
                datetime.fromisoformat(idle_observation["end"]), clock_calibration)
            duration_ms = _utc_ms(server_end, "end") - _utc_ms(first, "start")
            if last <= server_start and 0 < duration_ms <= MAX_RANGE_MS:
                history_start_ms = _utc_ms(first, "start")
        except (KeyError, ValueError, TypeError):
            pass  # Unusable preflight evidence requires the complete retained history.
    deadline = monotonic() + history_wait_seconds
    while True:
        result = _check_warehouse_activity_once(
            client, warehouse_id, server_start, server_end, expected_ids,
            full_visibility_verified=full_visibility_verified,
            ignored_statement_ids=ignored_ids, max_pages=max_pages,
            history_start_ms=history_start_ms, deadline=deadline,
        )
        result["window_time_basis"] = "server_aligned"
        result["clock_uncertainty_ms"] = (
            clock_calibration["offset_upper_ms"] - clock_calibration["offset_lower_ms"])
        if result["reason"] != "expected_statements_missing_or_not_finished":
            return result
        remaining = deadline - monotonic()
        if remaining <= 0:
            return result
        sleep(min(history_poll_seconds, remaining))


def check_run_activity(client: Any, warehouse_id: str, results, warehouse_check: dict) -> dict:
    """Bind history checks to this run's measured calls and existing boundary evidence."""
    return check_warehouse_activity(
        client, warehouse_id,
        datetime.fromisoformat(min(result.start_time for result in results)),
        datetime.fromisoformat(max(result.end_time for result in results)),
        (result.statement_id for result in results),
        clock_calibration=warehouse_check.get("clock"),
        idle_observation=warehouse_check.get("idle_observation"),
        internal_statement_ids=((warehouse_check.get("lifecycle") or {}).get(
            "statement_id"),),
        full_visibility_verified=has_workspace_admin_visibility(client),
    )
