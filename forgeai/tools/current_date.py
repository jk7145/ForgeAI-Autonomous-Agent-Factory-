"""
ForgeAI Tool: Current Date
Returns current UTC date, local date, day of week, and ISO timestamp.
"""
from __future__ import annotations

import datetime


def get_current_date(timezone: str = "UTC") -> dict:
    """
    Returns current date/time information.

    Args:
        timezone: "UTC" or "local"

    Returns:
        dict with date, time, day_of_week, iso_timestamp, unix_timestamp
    """
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_local = datetime.datetime.now()

    if timezone.upper() == "UTC":
        dt = now_utc
    else:
        dt = now_local

    return {
        "date": dt.strftime("%Y-%m-%d"),
        "time": dt.strftime("%H:%M:%S"),
        "day_of_week": dt.strftime("%A"),
        "month": dt.strftime("%B"),
        "year": dt.year,
        "iso_timestamp": dt.isoformat(),
        "unix_timestamp": int(now_utc.timestamp()),
        "timezone": timezone,
    }


TOOL_SCHEMA = {
    "name": "current_date",
    "description": (
        "Returns the current date, time, day of the week, and ISO timestamp. "
        "Use when the user asks about today's date, the current time, or day of the week."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "enum": ["UTC", "local"],
                "description": "Which timezone to use. Default is UTC.",
            }
        },
        "required": [],
    },
    "handler": get_current_date,
}
