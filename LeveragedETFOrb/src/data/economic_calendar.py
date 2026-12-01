import datetime as dt

# High-impact US economic events for 2026.
# These are the dates where macro-aware positioning applies -- the 2nd-place finisher in
# Trading Arena 2026 made a podium finish almost entirely by knowing NFP was the morning of
# Day 3 and carrying SQQQ overnight into it.
#
# Dates are hardcoded for simplicity (no API key required). To extend this to a live feed,
# replace the dicts below with a fetch from ForexFactory's weekly JSON:
#   r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json")
#   events = [e for e in r.json() if e["impact"] == "High" and e["country"] == "USD"]
# Map event["date"] (ISO format) to get the same behavior as is_macro_event_day() below.

# NFP = Non-Farm Payrolls (first Friday of each month, released 8:30am ET)
_NFP_2026 = [
    dt.date(2026, 1, 9),
    dt.date(2026, 2, 6),
    dt.date(2026, 3, 6),
    dt.date(2026, 4, 3),
    dt.date(2026, 5, 8),
    dt.date(2026, 6, 5),
    dt.date(2026, 7, 10),
    dt.date(2026, 8, 7),
    dt.date(2026, 9, 4),
    dt.date(2026, 10, 2),
    dt.date(2026, 11, 6),
    dt.date(2026, 12, 4),
]

# FOMC = Federal Open Market Committee rate decisions (day 2 of 2-day meeting, ~2pm ET)
_FOMC_2026 = [
    dt.date(2026, 1, 28),
    dt.date(2026, 3, 18),
    dt.date(2026, 4, 29),
    dt.date(2026, 6, 17),
    dt.date(2026, 7, 29),
    dt.date(2026, 9, 16),
    dt.date(2026, 10, 28),
    dt.date(2026, 12, 16),
]

# CPI = Consumer Price Index (released ~2nd or 3rd Wednesday of each month, 8:30am ET)
_CPI_2026 = [
    dt.date(2026, 1, 15),
    dt.date(2026, 2, 11),
    dt.date(2026, 3, 11),
    dt.date(2026, 4, 10),
    dt.date(2026, 5, 13),
    dt.date(2026, 6, 10),
    dt.date(2026, 7, 15),
    dt.date(2026, 8, 12),
    dt.date(2026, 9, 9),
    dt.date(2026, 10, 14),
    dt.date(2026, 11, 10),
    dt.date(2026, 12, 11),
]

_ALL_EVENTS: dict[dt.date, list[str]] = {}
for _d in _NFP_2026:
    _ALL_EVENTS.setdefault(_d, []).append("NFP")
for _d in _FOMC_2026:
    _ALL_EVENTS.setdefault(_d, []).append("FOMC")
for _d in _CPI_2026:
    _ALL_EVENTS.setdefault(_d, []).append("CPI")


def get_events_today(date: dt.date | None = None) -> list[str]:
    return _ALL_EVENTS.get(date or dt.date.today(), [])


def is_macro_event_day(date: dt.date | None = None) -> bool:
    return bool(get_events_today(date or dt.date.today()))
