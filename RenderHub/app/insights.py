"""Health signals on top of the stored decisions.

The rules are the same as CowCollar_v4, moved here so the phone app gets them
from the database directly:

* baseline = median of clean days, 100 = this cow's own normal;
* heat     = activity above 140 for 4 h with rumination below 85 in 2 of them;
* illness  = activity below 65 AND rumination below 70 for 6 h;
* offline  = no decision for 2 h;
* alerts close again after 2 normal hours.

All timestamps are ISO strings in UTC. The hour key is the first 13 characters
("2026-12-28T10").
"""

from __future__ import annotations

import datetime as dt

from . import settings

HOUR_KEY = "%Y-%m-%dT%H"
METRICS = ("walking_share", "ruminating_share", "eating_share", "idle_share",
           "ruminating_lying_share", "ruminating_standing_share")


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _parse(value: str | None) -> dt.datetime | None:
    if not value:
        return None
    try:
        moment = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=dt.timezone.utc)
    return moment.astimezone(dt.timezone.utc)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return float((ordered[middle - 1] + ordered[middle]) / 2.0)


def _mad(values: list[float], centre: float) -> float:
    return _median([abs(value - centre) for value in values])


def index(value: float, baseline: float | None) -> float | None:
    """100 means exactly this cow's normal."""
    if baseline is None or baseline <= 0.002:
        return None
    return round(100.0 * value / baseline, 1)


# -- daily shares --------------------------------------------------------------
def daily_shares(row: dict) -> dict[str, float]:
    total = float(row.get("total") or 0) or 1.0
    labels = row.get("labels") or {}
    posture = row.get("posture") or {}
    shares = {
        "walking_share": float(labels.get("WALKING", 0)) / total,
        "eating_share": float(labels.get("EATING", 0)) / total,
        "ruminating_share": float(labels.get("RUMINATING", 0)) / total,
        "idle_share": float(labels.get("IDLE", 0)) / total,
        "ruminating_lying_share": float(posture.get("LYING", 0)) / total
        if labels.get("RUMINATING") else 0.0,
        "ruminating_standing_share": float(posture.get("STANDING", 0)) / total
        if labels.get("RUMINATING") else 0.0,
    }
    # Old models had no RUMINATING label. Keep the same fallback as v4.
    if not labels.get("RUMINATING") and labels.get("EATING", 0):
        shares["ruminating_share"] = shares["eating_share"]
    return {key: round(value, 4) for key, value in shares.items()}


# -- baseline ------------------------------------------------------------------
def compute_baseline(store, cow_id: str, today: dt.date | None = None) -> dict:
    today = today or _utcnow().date()
    start = today - dt.timedelta(days=settings.BASELINE_LOOKBACK_DAYS)
    rows = store.daily_rows(cow_id, start.isoformat(), today.isoformat())
    result: dict = {
        "sufficient": False,
        "clean_days": 0,
        "total_days": len(rows),
        "contaminated": [],
        "metrics": {},
        "first_date": rows[0]["date"] if rows else None,
        "last_date": rows[-1]["date"] if rows else None,
        "computed_at": _utcnow().isoformat(timespec="seconds"),
        "note": "",
    }
    if not rows:
        result["note"] = "No finished days yet. The baseline starts after the first full day."
        return result

    shares_rows = [(row, daily_shares(row)) for row in rows]
    values = {metric: [shares[metric] for _, shares in shares_rows] for metric in METRICS}
    centres = {metric: _median(values[metric]) for metric in METRICS}
    limits = {
        metric: max(settings.CONTAMINATION_MAD_K * _mad(values[metric], centres[metric]),
                    settings.MIN_ABSOLUTE_SPREAD)
        for metric in METRICS
    }

    clean: list[dict[str, float]] = []
    contaminated: list[str] = []
    for row, shares in shares_rows:
        off = [metric for metric in METRICS
               if abs(shares[metric] - centres[metric]) > limits[metric]]
        if off:
            contaminated.append(row["date"])
        else:
            clean.append(shares)

    if not clean:
        clean = [shares for _, shares in shares_rows]
        contaminated = []
        result["note"] = "Every day looked unusual; the baseline is a plain average."

    result["contaminated"] = contaminated
    result["clean_days"] = len(clean)
    result["sufficient"] = len(clean) >= settings.MIN_CLEAN_DAYS
    if not result["sufficient"]:
        noun = "day" if len(clean) == 1 else "days"
        result["note"] = (f"Only {len(clean)} clean {noun} in the last "
                          f"{settings.BASELINE_LOOKBACK_DAYS}; need "
                          f"{settings.MIN_CLEAN_DAYS} before alerts are meaningful.")

    weights = [1.0] * len(clean)
    if len(clean) > 1:
        weights = [1.0 + settings.RECENT_WEIGHT * (idx / (len(clean) - 1))
                   for idx in range(len(clean))]
    total_weight = sum(weights) or 1.0

    for metric in METRICS:
        series = [shares[metric] for shares in clean]
        baseline_value = sum(w * v for w, v in zip(weights, series)) / total_weight
        spread = max(2.0 * _mad(series, _median(series)), settings.MIN_ABSOLUTE_SPREAD)
        result["metrics"][metric] = {
            "baseline": round(baseline_value, 4),
            "spread": round(spread, 4),
        }
    return result


# -- hourly metrics ------------------------------------------------------------
def hourly_metrics(store, cow_id: str, base: dict, now: dt.datetime | None = None,
                   hours: int = 30) -> list[dict]:
    now = now or _utcnow()
    since = (now - dt.timedelta(hours=hours)).isoformat(timespec="seconds")
    until = now.isoformat(timespec="seconds")
    rows = store.hourly(cow_id, since, until)
    metrics = base.get("metrics", {})

    def baseline_of(name: str) -> float | None:
        return (metrics.get(name) or {}).get("baseline")

    out: list[dict] = []
    for row in rows:
        n = int(row.get("n") or 0) or 1
        shares = {label.lower() + "_share": float(row.get(label, 0) or 0) / n
                  for label in settings.BEHAVIORS}
        rumination = shares["ruminating_share"]
        if not row.get("RUMINATING"):
            rumination = shares["eating_share"]
        out.append({
            "hour": row["hour"],
            "decisions": int(row.get("n") or 0),
            **{key: round(value, 4) for key, value in shares.items()},
            "rumination_share": round(rumination, 4),
            "ruminating_lying_share": round(float(row.get("ruminating_lying", 0) or 0) / n, 4),
            "ruminating_standing_share": round(float(row.get("ruminating_standing", 0) or 0) / n, 4),
            "activity": index(shares["walking_share"], baseline_of("walking_share")),
            "rumination": index(rumination, baseline_of("ruminating_share")),
            "eating_index": index(shares["eating_share"], baseline_of("eating_share")),
            "idle_index": index(shares["idle_share"], baseline_of("idle_share")),
            "valid": int(row.get("n") or 0) >= settings.MIN_DECISIONS_PER_HOUR,
        })
    return out


# -- alert rules ---------------------------------------------------------------
def _runs(hours: list[dict], predicate) -> list[list[dict]]:
    runs: list[list[dict]] = []
    current: list[dict] = []
    previous: dt.datetime | None = None
    for item in hours:
        if not item["valid"] or not predicate(item):
            if current:
                runs.append(current)
                current = []
            previous = None
            continue
        moment = dt.datetime.strptime(item["hour"], HOUR_KEY).replace(tzinfo=dt.timezone.utc)
        if previous is not None and moment - previous != dt.timedelta(hours=1):
            if current:
                runs.append(current)
            current = []
        current.append(item)
        previous = moment
    if current:
        runs.append(current)
    return runs


def _is_recent(run: list[dict], now: dt.datetime, within_hours: int = 2) -> bool:
    if not run:
        return False
    last = dt.datetime.strptime(run[-1]["hour"], HOUR_KEY).replace(
        tzinfo=dt.timezone.utc) + dt.timedelta(hours=1)
    return (now - last) <= dt.timedelta(hours=within_hours)


def _cycle_allows_heat(store, cow_id: str, now: dt.datetime) -> bool:
    moment = _parse(store.last_alert_at(cow_id, "heat"))
    if moment is None:
        return True
    return (now - moment) >= dt.timedelta(days=settings.CYCLE_MIN_DAYS)


def _heat_severity(run: list[dict]) -> str:
    peak = max((item["activity"] or 0) for item in run)
    return "high" if peak >= 180 else "medium"


def evaluate(store, cow_id: str, base: dict,
             now: dt.datetime | None = None) -> list[dict]:
    """Open and close alerts. Returns what changed this call."""
    now = now or _utcnow()
    at = now.isoformat(timespec="seconds")
    hours = hourly_metrics(store, cow_id, base, now)
    valid = [item for item in hours if item["valid"] and item["activity"] is not None]
    events: list[dict] = []

    # -- heat ---------------------------------------------------------------
    if base.get("sufficient") and not store.is_open(cow_id, "heat"):
        runs = _runs(valid, lambda item: (item["activity"] or 0) > settings.HEAT_ACTIVITY_INDEX)
        run = runs[-1] if runs else []
        if len(run) >= settings.HEAT_MIN_HOURS and _is_recent(run, now):
            dropped = [item for item in run
                       if item["rumination"] is not None
                       and item["rumination"] < settings.HEAT_RUMINATION_INDEX]
            if len(dropped) >= settings.HEAT_CONFIRM_HOURS and _cycle_allows_heat(store, cow_id, now):
                peak = max(item["activity"] for item in run)
                severity = _heat_severity(run)
                message = (f"Heat likely: activity {peak:.0f}% of normal for "
                           f"{len(run)} h, rumination down in {len(dropped)} of them.")
                alert_id = store.open_alert(cow_id, "heat", severity, message, at)
                events.append({"action": "open", "type": "heat", "severity": severity,
                               "message": message, "at": at, "id": alert_id})

    # -- illness ------------------------------------------------------------
    if base.get("sufficient") and not store.is_open(cow_id, "illness"):
        def unwell(item: dict) -> bool:
            activity = item["activity"]
            rumination = item["rumination"]
            return (activity is not None and rumination is not None
                    and activity < settings.ILLNESS_ACTIVITY_INDEX
                    and rumination < settings.ILLNESS_RUMINATION_INDEX)

        runs = _runs(valid, unwell)
        run = runs[-1] if runs else []
        if len(run) >= settings.ILLNESS_MIN_HOURS and _is_recent(run, now):
            low_activity = min(item["activity"] for item in run)
            low_rumination = min(item["rumination"] for item in run)
            severity = "high" if min(low_activity, low_rumination) < 50 else "medium"
            message = (f"Possible illness: activity {low_activity:.0f}% and "
                       f"rumination {low_rumination:.0f}% of normal for {len(run)} h.")
            alert_id = store.open_alert(cow_id, "illness", severity, message, at)
            events.append({"action": "open", "type": "illness", "severity": severity,
                           "message": message, "at": at, "id": alert_id})

    # -- collar quiet -------------------------------------------------------
    last = store.last_decision(cow_id)
    total = store.decision_count(cow_id)
    if total >= settings.OFFLINE_MIN_HISTORY and not store.is_open(cow_id, "offline"):
        moment = _parse(last["at"]) if last else None
        quiet = (now - moment) if moment else dt.timedelta(days=99)
        if quiet >= dt.timedelta(hours=settings.OFFLINE_HOURS):
            message = (f"No decision for {quiet.total_seconds() / 3600:.1f} h. "
                       "Check the collar is on and has Wi-Fi.")
            alert_id = store.open_alert(cow_id, "offline", "medium", message, at)
            events.append({"action": "open", "type": "offline", "severity": "medium",
                           "message": message, "at": at, "id": alert_id})

    # -- closing (hysteresis) ------------------------------------------------
    def normal_enough(item: dict) -> bool:
        activity = item["activity"] or 0
        return settings.NORMAL_LOW <= activity <= settings.NORMAL_HIGH

    def fully_normal(item: dict) -> bool:
        return normal_enough(item) and (item["rumination"] or 0) >= settings.NORMAL_LOW

    normal_runs = _runs(valid, normal_enough)
    last_normal = normal_runs[-1] if normal_runs else []
    if (store.is_open(cow_id, "heat")
            and len(last_normal) >= settings.HYSTERESIS_HOURS
            and _is_recent(last_normal, now)):
        store.close_alert(cow_id, "heat", at)
        events.append({"action": "close", "type": "heat",
                       "message": f"Activity back to normal for {settings.HYSTERESIS_HOURS} h.",
                       "at": at})

    well_runs = _runs(valid, fully_normal)
    last_well = well_runs[-1] if well_runs else []
    if (store.is_open(cow_id, "illness")
            and len(last_well) >= settings.HYSTERESIS_HOURS
            and _is_recent(last_well, now)):
        store.close_alert(cow_id, "illness", at)
        events.append({"action": "close", "type": "illness",
                       "message": "Activity and rumination back to normal for "
                                  f"{settings.HYSTERESIS_HOURS} h.", "at": at})

    if store.is_open(cow_id, "offline"):
        moment = _parse(last["at"]) if last else None
        if moment and (now - moment) <= dt.timedelta(minutes=10):
            store.close_alert(cow_id, "offline", at)
            events.append({"action": "close", "type": "offline",
                           "message": "Predictions are arriving again.", "at": at})
    return events


def summary(store, cow_id: str, now: dt.datetime | None = None) -> dict:
    """Baseline + indices for today + alerts, ready for the phone app."""
    now = now or _utcnow()
    base = compute_baseline(store, cow_id, now.date())
    metrics = base.get("metrics", {})
    today_row = store.daily_for(cow_id, now.date().isoformat())
    today_indices: dict[str, float | None] = {
        "activity": None, "rumination": None, "eating": None, "idle": None}
    if today_row:
        shares = daily_shares(today_row)

        def baseline_of(name: str) -> float | None:
            return (metrics.get(name) or {}).get("baseline")

        today_indices = {
            "activity": index(shares["walking_share"], baseline_of("walking_share")),
            "rumination": index(shares["ruminating_share"], baseline_of("ruminating_share")),
            "eating": index(shares["eating_share"], baseline_of("eating_share")),
            "idle": index(shares["idle_share"], baseline_of("idle_share")),
        }
    alerts = store.alerts(cow_id, limit=20)
    return {
        "cow_id": cow_id,
        "now": now.isoformat(timespec="seconds"),
        "baseline": base,
        "today_indices": today_indices,
        "alerts": alerts,
        "open_alerts": [a for a in alerts if a.get("status") == "open"],
    }
