"""Bound the server-time interval corresponding to client-observed query calls."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


# Include scheduling and timestamp rounding around both server-time probes.
CLOCK_GUARD_MS = 1000
MAX_CLOCK_UNCERTAINTY_MS = 30000
MAX_CLIENT_CLOCK_DRIFT_MS = 1000
MIN_SERVER_EPOCH_MS = 946684800000  # 2000-01-01 UTC
MAX_SERVER_EPOCH_MS = 4102444800000  # 2100-01-01 UTC


def calibrate_server_clock(before: dict | None, after: dict | None) -> dict:
    """Return a conservative offset range, or an unverified verdict.

    A server timestamp is evaluated inside each SQL call, so its offset from
    the client clock lies between server time minus response and server time
    minus request. Two probes bracket the measured queries. A changed client
    wall clock or an excessively wide offset range cannot certify the window.
    """
    invalid = {"verdict": "unverified", "reason": "server_clock_probe_unavailable"}
    if not isinstance(before, dict) or not isinstance(after, dict):
        return invalid
    try:
        for probe in (before, after):
            if not isinstance(probe["statement_id"], str) or not probe["statement_id"]:
                return invalid
            if not MIN_SERVER_EPOCH_MS <= probe["server_ms"] < MAX_SERVER_EPOCH_MS:
                return invalid
            wall_ms = probe["client_after_ms"] - probe["client_before_ms"]
            monotonic_ms = probe["monotonic_after_ms"] - probe["monotonic_before_ms"]
            if (wall_ms < 0 or monotonic_ms < 0 or
                    abs(wall_ms - monotonic_ms) > MAX_CLIENT_CLOCK_DRIFT_MS):
                return invalid
        wall_ms = after["client_after_ms"] - before["client_before_ms"]
        monotonic_ms = after["monotonic_after_ms"] - before["monotonic_before_ms"]
        if (wall_ms < 0 or monotonic_ms < 0 or
                abs(wall_ms - monotonic_ms) > MAX_CLIENT_CLOCK_DRIFT_MS):
            return {"verdict": "unverified", "reason": "client_clock_changed"}
        lower = min(probe["server_ms"] - probe["client_after_ms"]
                    for probe in (before, after)) - CLOCK_GUARD_MS
        upper = max(probe["server_ms"] - probe["client_before_ms"]
                    for probe in (before, after)) + CLOCK_GUARD_MS
    except (KeyError, TypeError, ValueError):
        return invalid
    if upper - lower > MAX_CLOCK_UNCERTAINTY_MS:
        return {"verdict": "unverified", "reason": "server_clock_uncertainty_too_large",
                "uncertainty_ms": upper - lower}
    return {"verdict": "verified", "reason": "bounded_server_clock_offset",
            "offset_lower_ms": lower, "offset_upper_ms": upper,
            "uncertainty_ms": upper - lower,
            "probe_statement_ids": [before["statement_id"], after["statement_id"]]}


def server_aligned_interval(start: datetime, end: datetime,
                            calibration: dict | None) -> tuple[datetime, datetime]:
    """Expand client bounds in server time; reject absent or invalid calibration."""
    if (not isinstance(calibration, dict) or calibration.get("verdict") != "verified"
            or not isinstance(start, datetime) or not isinstance(end, datetime)
            or start.tzinfo is None or end.tzinfo is None or end <= start):
        raise ValueError("server clock alignment unavailable")
    lower = calibration.get("offset_lower_ms")
    upper = calibration.get("offset_upper_ms")
    if (type(lower) is not int or type(upper) is not int or lower > upper or
            upper - lower > MAX_CLOCK_UNCERTAINTY_MS):
        raise ValueError("server clock alignment unavailable")
    return (start.astimezone(timezone.utc) + timedelta(milliseconds=lower),
            end.astimezone(timezone.utc) + timedelta(milliseconds=upper))
