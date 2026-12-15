"""Behavioral checks for the post-run warehouse isolation evidence."""

import hashlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import validation.warehouse_activity as activity
from validation.warehouse_activity import (check_warehouse_activity,
                                           has_workspace_admin_visibility)


WAREHOUSE = "warehouse-id"
START = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)
END = START + timedelta(minutes=1)


def ms(value):
    return int(value.timestamp() * 1000)


def query(query_id, start, end=None, *, final=True, warehouse_id=WAREHOUSE,
          status=None):
    return SimpleNamespace(
        query_id=query_id,
        warehouse_id=warehouse_id,
        query_start_time_ms=ms(start),
        query_end_time_ms=ms(end) if end else None,
        execution_end_time_ms=None,
        is_final=final,
        status=status or ("FINISHED" if end else "RUNNING"),
    )


class History:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def list(self, **kwargs):
        self.calls.append(kwargs)
        page = kwargs.get("page_token")
        response = self.pages[page]
        if isinstance(response, Exception):
            raise response
        return response


class SequencedHistory:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def list(self, **kwargs):
        self.calls.append(kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def client(pages):
    return SimpleNamespace(query_history=History(pages))


def page(rows, *, next_token=None):
    return SimpleNamespace(
        res=rows,
        has_next_page=next_token is not None,
        next_page_token=next_token,
    )


def check(history_client, expected=("own",), *, full_visibility_verified=True, **kwargs):
    calibration = kwargs.pop("clock_calibration", {
        "verdict": "verified", "offset_lower_ms": 0, "offset_upper_ms": 0,
        "probe_statement_ids": ["clock-before", "clock-after"],
    })
    return check_warehouse_activity(
        history_client, WAREHOUSE, START, END, expected,
        full_visibility_verified=full_visibility_verified,
        clock_calibration=calibration, **kwargs,
    )


@pytest.fixture
def history_clock(monkeypatch):
    now = [0.0]
    sleeps = []
    monkeypatch.setattr(activity, "monotonic", lambda: now[0])

    def advance(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(activity, "sleep", advance)
    return now, sleeps


def test_clean_requires_complete_paginated_history_and_finished_own_queries():
    history_client = client({
        None: page([
            query("earlier", START - timedelta(minutes=2), START - timedelta(seconds=1)),
        ], next_token="page-2"),
        "page-2": page([
            query("own", START + timedelta(seconds=2), END - timedelta(seconds=2)),
        ]),
    })

    result = check(history_client)

    assert result["verdict"] == "clean"
    assert result["history_complete"] is True
    assert result["pages_scanned"] == 2
    assert result["observed_final_statement_count"] == 1
    assert result["observed_completed_statement_count"] == 1
    own_digest = hashlib.sha256(b"own").hexdigest()
    assert result["expected_statement_ids_sha256"] == own_digest
    assert result["observed_final_statement_ids_sha256"] == own_digest
    first_call, second_call = history_client.query_history.calls
    assert first_call["page_token"] is None
    assert second_call["page_token"] == "page-2"
    assert first_call["filter_by"].warehouse_ids == [WAREHOUSE]
    assert first_call["filter_by"].query_start_time_range is None


def test_missing_clock_calibration_cannot_certify_clean_history():
    history_client = client({None: page([query("own", START, END)])})

    result = check(history_client, clock_calibration=None)

    assert result["verdict"] == "unverified"
    assert result["reason"] == "server_clock_unverified"
    assert history_client.query_history.calls == []


def test_server_aligned_window_detects_interference_under_clock_skew():
    skew = timedelta(seconds=60)
    history_client = client({None: page([
        query("clock-before", START + skew, START + skew + timedelta(seconds=1)),
        query("own", START + skew + timedelta(seconds=2), END + skew - timedelta(seconds=2)),
        query("other", START + skew - timedelta(seconds=1),
              START + skew + timedelta(seconds=3)),
    ])})
    calibration = {"verdict": "verified", "offset_lower_ms": 60000,
                   "offset_upper_ms": 60000,
                   "probe_statement_ids": ["clock-before", "clock-after"]}

    result = check(history_client, clock_calibration=calibration)

    assert result["verdict"] == "interference"
    assert result["unexpected_query_ids"] == ["other"]
    assert result["window_time_basis"] == "server_aligned"
    filter_by = history_client.query_history.calls[0]["filter_by"]
    assert filter_by.query_start_time_range is None
    assert result["window_end_utc"] == (END + skew).isoformat()


def test_clock_probe_in_expanded_window_is_not_interference():
    result = check(client({None: page([
        query("clock-before", START, START + timedelta(seconds=1)),
        query("own", START + timedelta(seconds=2), END - timedelta(seconds=2)),
        query("clock-after", END - timedelta(seconds=1), END),
    ])}))

    assert result["verdict"] == "clean"


def test_internal_lifecycle_query_in_expanded_window_is_not_interference():
    result = check(client({None: page([
        query("own", START + timedelta(seconds=2), END - timedelta(seconds=2)),
        query("lifecycle", END - timedelta(seconds=1), END),
    ])}), internal_statement_ids=("lifecycle",))

    assert result["verdict"] == "clean"


def test_final_page_with_omitted_false_flag_is_complete():
    history_client = client({None: SimpleNamespace(res=[query("own", START, END)])})

    result = check(history_client)

    assert result["verdict"] == "clean"
    assert result["history_complete"] is True


def test_explicit_false_with_next_token_is_inconsistent():
    history_client = client({None: SimpleNamespace(
        res=[query("own", START, END)], has_next_page=False,
        next_page_token="unexpected",
    )})

    result = check(history_client)

    assert result["verdict"] == "unverified"
    assert result["reason"] == "inconsistent_pagination"


def test_overlapping_other_query_is_interference_even_without_full_visibility():
    history_client = client({None: page([
        query("own", START, END),
        query("other", START - timedelta(seconds=30), START + timedelta(seconds=5)),
    ])})

    result = check(history_client, full_visibility_verified=False)

    assert result["verdict"] == "interference"
    assert result["reason"] == "overlapping_unexpected_query"
    assert result["unexpected_query_ids"] == ["other"]


def test_unknown_queued_query_without_end_time_is_interference():
    history_client = client({None: page([
        query("own", START, END),
        query("queued", START - timedelta(minutes=10), final=False),
    ])})

    result = check(history_client)

    assert result["verdict"] == "interference"
    assert result["unexpected_query_ids"] == ["queued"]


def test_old_query_that_finishes_during_window_is_interference():
    result = check(client({None: page([
        query("own", START, END),
        query("other", START - timedelta(minutes=10), START + timedelta(seconds=5)),
    ])}))

    assert result["verdict"] == "interference"
    assert result["unexpected_query_ids"] == ["other"]


@pytest.mark.parametrize("own_rows", [[], [query("own", START, final=False)]])
def test_missing_or_unfinished_own_query_cannot_prove_clean_history(own_rows):
    result = check(client({None: page(own_rows)}), history_wait_seconds=0)

    assert result["verdict"] == "unverified"
    assert result["reason"] == "expected_statements_missing_or_not_finished"


def test_finished_expected_query_with_end_time_need_not_have_settled_metrics():
    result = check(client({None: page([
        query("own", START, END, final=False, status="FINISHED"),
    ])}), history_wait_seconds=0)

    assert result["verdict"] == "clean"
    assert result["observed_final_statement_count"] == 0
    assert result["observed_completed_statement_count"] == 1


def test_stale_expected_id_from_before_run_cannot_certify_clean_history():
    result = check(client({None: page([
        query("own", START - timedelta(minutes=2), START - timedelta(minutes=1)),
    ])}), history_wait_seconds=0)

    assert result["verdict"] == "unverified"
    assert result["observed_completed_statement_count"] == 0


@pytest.mark.parametrize("status,ended,final", [
    ("RUNNING", True, False),
    ("FINISHED", False, False),
    ("FAILED", True, True),
    ("CANCELED", True, True),
])
def test_unfinished_or_failed_expected_query_remains_unverified(status, ended, final):
    result = check(client({None: page([
        query("own", START, END if ended else None, final=final, status=status),
    ])}), history_wait_seconds=0)

    assert result["verdict"] == "unverified"
    assert result["reason"] == "expected_statements_missing_or_not_finished"


def test_unfinished_external_query_with_provisional_end_is_conservative():
    result = check(client({None: page([
        query("own", START, END),
        query("other", START - timedelta(minutes=2), START - timedelta(seconds=1),
              final=False, status="RUNNING"),
    ])}))

    assert result["verdict"] == "interference"
    assert result["unexpected_query_ids"] == ["other"]


def test_lagging_expected_query_becomes_final_after_bounded_retry(history_clock):
    now, sleeps = history_clock
    history = SequencedHistory([
        page([]),
        page([query("own", START, final=False)]),
        page([query("own", START, END)]),
    ])
    history_client = SimpleNamespace(query_history=history)

    result = check(history_client, expected=(item for item in ("own",)),
                   history_wait_seconds=10, history_poll_seconds=2)

    assert result["verdict"] == "clean"
    assert result["observed_final_statement_count"] == 1
    assert len(history.calls) == 3
    assert all(call["page_token"] is None for call in history.calls)
    assert sleeps == [2, 2]
    assert now[0] == 4


def test_interference_seen_during_retry_is_not_discarded(history_clock):
    _, sleeps = history_clock
    history = SequencedHistory([
        page([]),
        page([
            query("own", START, END),
            query("other", START + timedelta(seconds=5), END),
        ]),
    ])

    result = check(SimpleNamespace(query_history=history),
                   history_wait_seconds=10, history_poll_seconds=2)

    assert result["verdict"] == "interference"
    assert result["unexpected_query_ids"] == ["other"]
    assert len(history.calls) == 2
    assert sleeps == [2]


def test_interference_before_expected_query_appears_stops_retry(history_clock):
    _, sleeps = history_clock
    history = SequencedHistory([
        page([query("other", START + timedelta(seconds=5), END)]),
        page([query("own", START, END)]),
    ])

    result = check(SimpleNamespace(query_history=history),
                   history_wait_seconds=10, history_poll_seconds=2)

    assert result["verdict"] == "interference"
    assert result["unexpected_query_ids"] == ["other"]
    assert len(history.calls) == 1
    assert sleeps == []


def test_lagging_history_remains_unverified_at_deadline(history_clock):
    now, sleeps = history_clock
    history_client = client({None: page([])})

    result = check(history_client, history_wait_seconds=5, history_poll_seconds=2)

    assert result["verdict"] == "unverified"
    assert result["reason"] == "expected_statements_missing_or_not_finished"
    assert len(history_client.query_history.calls) == 4
    assert sleeps == [2, 2, 1]
    assert now[0] == 5


def test_query_history_error_during_retry_stays_unverified(history_clock):
    _, sleeps = history_clock
    history = SequencedHistory([page([]), RuntimeError("secret-bearer-token")])

    result = check(SimpleNamespace(query_history=history),
                   history_wait_seconds=10, history_poll_seconds=2)

    assert result["verdict"] == "unverified"
    assert result["reason"] == "query_history_unavailable"
    assert "secret-bearer-token" not in str(result)
    assert len(history.calls) == 2
    assert sleeps == [2]


def test_empty_history_without_full_visibility_is_unverified():
    result = check(client({None: page([])}), full_visibility_verified=False)

    assert result["verdict"] == "unverified"
    assert result["reason"] == "full_visibility_not_verified"


@pytest.mark.parametrize("pages,reason", [
    ({None: SimpleNamespace(res=[], has_next_page=True, next_page_token=None)},
     "incomplete_pagination"),
    ({None: page([], next_token="next"), "next": RuntimeError("secret-bearer-token")},
     "query_history_unavailable"),
    ({None: page([], next_token="next"), "next": page([], next_token="next")},
     "pagination_cycle"),
])
def test_incomplete_history_is_unverified_without_exposing_sdk_error(pages, reason):
    result = check(client(pages), expected=())

    assert result["verdict"] == "unverified"
    assert result["reason"] == reason
    assert "secret-bearer-token" not in str(result)


def test_page_limit_cannot_produce_clean_verdict():
    result = check(client({None: page([
        query("own", START, END),
    ], next_token="next")}), max_pages=1)

    assert result["verdict"] == "unverified"
    assert result["reason"] == "page_limit_reached"


def test_final_prior_query_with_missing_end_time_makes_history_unverified():
    result = check(client({None: page([
        query("own", START, END),
        query("other", START - timedelta(seconds=30)),
    ])}))

    assert result["verdict"] == "unverified"
    assert result["reason"] == "incomplete_query_history_rows"


def test_final_query_started_during_window_without_end_time_is_interference():
    result = check(client({None: page([
        query("own", START, END),
        query("other", START + timedelta(seconds=5)),
    ])}))

    assert result["verdict"] == "interference"
    assert result["unexpected_query_ids"] == ["other"]


def test_workspace_admin_membership_is_required_for_clean_visibility():
    admin = SimpleNamespace(current_user=SimpleNamespace(me=lambda: SimpleNamespace(
        groups=[SimpleNamespace(display="admins")])))
    ordinary = SimpleNamespace(current_user=SimpleNamespace(me=lambda: SimpleNamespace(
        groups=[SimpleNamespace(display="users")])))

    assert has_workspace_admin_visibility(admin) is True
    assert has_workspace_admin_visibility(ordinary) is False


def test_idle_preflight_bounds_post_run_submission_scan(monkeypatch):
    history_client = client({None: page([])})
    monkeypatch.setattr(activity, "has_workspace_admin_visibility", lambda _: True)
    observation = activity.observe_idle_warehouse(history_client, WAREHOUSE)
    assert observation["warehouse_id"] == WAREHOUSE
    status_filter = history_client.query_history.calls[0]["filter_by"]
    assert {status.value for status in status_filter.statuses} == {
        "QUEUED", "STARTED", "COMPILING", "COMPILED", "RUNNING"}
    assert status_filter.query_start_time_range is None
    observation.update(start=(START - timedelta(seconds=6)).isoformat(),
                       end=(START - timedelta(seconds=5)).isoformat())
    history_client.query_history.pages[None] = page([query("own", START, END)])
    result = check(history_client, idle_observation=observation)
    assert result["verdict"] == "clean"
    actual = history_client.query_history.calls[-1]["filter_by"].query_start_time_range
    assert actual.start_time_ms == ms(START - timedelta(seconds=6))
    assert actual.end_time_ms == ms(END)


def test_busy_or_incomplete_preflight_cannot_shorten_history(monkeypatch):
    monkeypatch.setattr(activity, "has_workspace_admin_visibility", lambda _: True)
    assert activity.observe_idle_warehouse(client({None: page([query(
        "other", START - timedelta(hours=1), final=False)])}), WAREHOUSE) is None
    assert activity.observe_idle_warehouse(client({None: page([], next_token="another")}), WAREHOUSE) is None
    observation = {"warehouse_id": WAREHOUSE, "start": (START - timedelta(days=31)).isoformat(),
                   "end": (START - timedelta(minutes=1)).isoformat()}
    history_client = client({None: page([query("own", START, END)])})
    assert check(history_client, idle_observation=observation)["history_start_ms"] is None


def test_scan_deadline_stops_before_requesting_another_page():
    history_client = client({None: page([query("own", START, END)], next_token="another")})
    result = check(history_client, history_wait_seconds=0)
    assert (result["verdict"], result["reason"]) == ("unverified", "history_scan_timeout")
    assert len(history_client.query_history.calls) == 1


@pytest.mark.parametrize("admin,expected_verdict", [(True, "clean"), (False, "unverified")])
def test_run_activity_retains_clock_idle_lifecycle_and_visibility_evidence(admin, expected_verdict):
    shift = timedelta(seconds=30)
    history_client = client({None: page([
        query("own", START + shift, END + shift),
        query("lifecycle", START + shift, END + shift),
    ])})
    history_client.current_user = SimpleNamespace(me=lambda: SimpleNamespace(
        groups=[SimpleNamespace(display="admins" if admin else "users")]))
    results = [SimpleNamespace(start_time=START.isoformat(), end_time=END.isoformat(),
                               statement_id="own")]
    warehouse_check = {
        "clock": {"verdict": "verified", "offset_lower_ms": 30000, "offset_upper_ms": 30000,
                  "probe_statement_ids": ["clock-before", "clock-after"]},
        "idle_observation": {"warehouse_id": WAREHOUSE,
                             "start": (START - timedelta(seconds=6)).isoformat(),
                             "end": (START - timedelta(seconds=5)).isoformat()},
        "lifecycle": {"statement_id": "lifecycle"},
    }

    result = activity.check_run_activity(history_client, WAREHOUSE, results, warehouse_check)

    assert result["verdict"] == expected_verdict
    assert result["unexpected_query_count"] == 0
    assert result["expected_statement_count"] == 1
    time_range = history_client.query_history.calls[0]["filter_by"].query_start_time_range
    assert time_range.start_time_ms == ms(START - timedelta(seconds=6) + shift)
    assert time_range.end_time_ms == ms(END + shift)
