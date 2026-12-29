"""Time helpers shared by storage, insights and the API.

All stored timestamps stay in UTC (ISO strings). Days and 3-hour blocks use the
farm's local offset (settings.LOCAL_UTC_OFFSET_MINUTES, default +05:30), so
"today" in the app changes at local midnight, not at UTC midnight.
"""

from __future__ import annotations

import datetime as dt

from . import settings

UTC = dt.timezone.utc


def utcnow() -> dt.datetime:
    return dt.datetime.now(UTC)


def iso(moment: dt.datetime | None = None) -> str:
    return (moment or utcnow()).astimezone(UTC).isoformat(timespec="seconds")


def parse_iso(value: object) -> dt.datetime | None:
    if not value:
        return None
    try:
        moment = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def offset_minutes() -> int:
    return int(settings.LOCAL_UTC_OFFSET_MINUTES)


def offset_delta() -> dt.timedelta:
    return dt.timedelta(minutes=offset_minutes())


def local_moment(moment: dt.datetime | None = None) -> dt.datetime:
    """Wall clock at the farm, kept as a UTC-based datetime for easy compare."""
    base = (moment or utcnow()).astimezone(UTC)
    return base + offset_delta()


def local_date(moment: dt.datetime | None = None) -> dt.date:
    return local_moment(moment).date()


def local_day(moment: dt.datetime | None = None) -> str:
    return local_date(moment).isoformat()


def block_index(moment: dt.datetime | None = None) -> int:
    return local_moment(moment).hour // 3


def block_for_iso(value: object) -> tuple[str, int]:
    """(local day, 3-hour block 0..7) for a stored ISO timestamp."""
    moment = parse_iso(value) or utcnow()
    local = local_moment(moment)
    return local.date().isoformat(), local.hour // 3
