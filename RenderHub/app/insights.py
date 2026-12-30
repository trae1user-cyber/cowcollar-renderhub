"""Health signals on top of the stored decisions.

The rules are the same as CowCollar_v4, moved here so the phone app gets them
from the database directly:

* baseline = median of clean days, 100 = this cow's own normal;
* heat     = activity above 140 for 4 h with rumination below 85 in 2 of them;
* illness  = activity below 65 AND rumination below 70 for 6 h;
* offline  = no decision for 2 h;
* baseline = eating or rumination below 65% of normal in 2 finished 3-hour
  blocks in a row (same clock block on past clean days);
* alerts close again after 2 normal hours.

All timestamps are ISO strings in UTC. The hour key is the first 13 characters
("2026-12-28T10").
"""

from __future__ import annotations

import datetime as dt

from . import settings, timekeys as tk

HOUR_KEY = "%Y-%m-%dT%H"
METRICS = ("walking_share", "ruminating_share", "eating_share", "idle_share",
           "ruminating_lying_share", "ruminating_standing_share")
BLOCK_METRICS = ("walking_share", "ruminating_share", "eating_share", "idle_share")
BLOCK_COUNT = 8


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
    today = today or tk.local_date()
    start = today - dt.timedelta(days=settings.BASELINE_LOOKBACK_DAYS)
    rows = store.daily_rows(cow_id, start.isoformat(), today.isoformat())
    result: dict = {
        "sufficient": False,
        "clean_days": 0,
        "total_days": len(rows),
        "contaminated": [],
        "clean_dates": [],
        "metrics": {},
        "first_date": rows[0]["date"] if rows else None,
        "last_date": rows[-1]["date"] if rows else None,
        "computed_at": tk.iso(),
        "note": "",
        "local_offset_minutes": tk.offset_minutes(),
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
    clean_dates: list[str] = []
    contaminated: list[str] = []
    for row, shares in shares_rows:
        off = [metric for metric in METRICS
               if abs(shares[metric] - centres[metric]) > limits[metric]]
        if off:
            contaminated.append(row["date"])
        else:
            clean.append(shares)
            clean_dates.append(row["date"])

    if not clean:
        clean = [shares for _, shares in shares_rows]
        clean_dates = [row["date"] for row, _ in shares_rows]
        contaminated = []
        result["note"] = "Every day looked unusual; the baseline is a plain average."

    result["contaminated"] = contaminated
    result["clean_dates"] = clean_dates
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


# -- 3-hour blocks (same clock time over past days) ---------------------------
def block_label(block: int) -> str:
    start = block * 3
    return f"{start:02d}-{min(start + 3, 24):02d}"


def indices_for_shares(shares: dict, base: dict) -> dict:
    metrics = base.get("metrics") or {}

    def baseline_of(name: str) -> float | None:
        return (metrics.get(name) or {}).get("baseline")

    return {
        "activity": index(float(shares.get("walking_share", 0.0) or 0.0),
                          baseline_of("walking_share")),
        "rumination": index(float(shares.get("ruminating_share", 0.0) or 0.0),
                            baseline_of("ruminating_share")),
        "eating": index(float(shares.get("eating_share", 0.0) or 0.0),
                        baseline_of("eating_share")),
        "idle": index(float(shares.get("idle_share", 0.0) or 0.0),
                      baseline_of("idle_share")),
    }


def compute_block_baseline(store, cow_id: str, today: dt.date | None = None,
                           base: dict | None = None) -> dict:
    """Normal share for each 3-hour clock block on this cow's clean days."""
    today = today or tk.local_date()
    base = base if base is not None else compute_baseline(store, cow_id, today)
    start = today - dt.timedelta(days=settings.BASELINE_LOOKBACK_DAYS)
    rows = store.blocks_rows(cow_id, start.isoformat(), today.isoformat())
    clean_dates = set(base.get("clean_dates") or [])

    samples: dict[int, dict[str, list[float]]] = {
        block: {metric: [] for metric in BLOCK_METRICS} for block in range(BLOCK_COUNT)}
    for row in rows:
        if clean_dates and row.get("date") not in clean_dates:
            continue
        if int(row.get("total") or 0) < settings.MIN_BLOCK_DECISIONS:
            continue
        block = int(row.get("block", -1))
        if block < 0 or block >= BLOCK_COUNT:
            continue
        shares = daily_shares(row)
        for metric in BLOCK_METRICS:
            samples[block][metric].append(float(shares.get(metric, 0.0)))

    result: dict = {
        "available": False,
        "clean_days": int(base.get("clean_days") or 0),
        "min_days": settings.MIN_BLOCK_DAYS,
        "blocks": {},
    }
    for block in range(BLOCK_COUNT):
        counts = [len(samples[block][metric]) for metric in BLOCK_METRICS]
        days = max(counts) if counts else 0
        entry: dict = {"days": days, "ready": days >= settings.MIN_BLOCK_DAYS,
                       "shares": {}, "spread": {}}
        if days:
            for metric in BLOCK_METRICS:
                values = samples[block][metric]
                centre = _median(values)
                if len(values) > 1:
                    weights = [1.0 + settings.RECENT_WEIGHT * (i / (len(values) - 1))
                               for i in range(len(values))]
                    value = sum(w * v for w, v in zip(weights, values)) / sum(weights)
                else:
                    value = values[0]
                spread = max(2.0 * _mad(values, centre), settings.MIN_ABSOLUTE_SPREAD)
                entry["shares"][metric] = round(float(value), 4)
                entry["spread"][metric] = round(float(spread), 4)
        result["blocks"][str(block)] = entry
        if entry["ready"]:
            result["available"] = True
    return result


def block_comparison(store, cow_id: str, now: dt.datetime | None = None,
                     base: dict | None = None) -> dict:
    """Today's 3-hour blocks against the same clock blocks on past clean days."""
    now = now or tk.utcnow()
    local_now = tk.local_moment(now)
    today = local_now.date()
    base = base if base is not None else compute_baseline(store, cow_id, today)
    block_base = compute_block_baseline(store, cow_id, today, base)
    rows = store.blocks_rows(cow_id, today.isoformat(),
                             (today + dt.timedelta(days=1)).isoformat())
    by_block = {int(row.get("block", -1)): row for row in rows}
    current_block = local_now.hour // 3

    blocks: list[dict] = []
    for block in range(BLOCK_COUNT):
        row = by_block.get(block)
        total = int((row or {}).get("total") or 0)
        shares = daily_shares(row) if row else {metric: 0.0 for metric in BLOCK_METRICS}
        entry_base = block_base["blocks"][str(block)]
        indices = {
            "activity": index(shares.get("walking_share", 0.0),
                              entry_base["shares"].get("walking_share"))
            if entry_base["ready"] else None,
            "rumination": index(shares.get("ruminating_share", 0.0),
                                entry_base["shares"].get("ruminating_share"))
            if entry_base["ready"] else None,
            "eating": index(shares.get("eating_share", 0.0),
                            entry_base["shares"].get("eating_share"))
            if entry_base["ready"] else None,
            "idle": index(shares.get("idle_share", 0.0),
                          entry_base["shares"].get("idle_share"))
            if entry_base["ready"] else None,
        }
        if total <= 0:
            status = "no_data"
        elif not entry_base["ready"]:
            status = "learning"
        else:
            activity = indices.get("activity")
            if activity is None:
                status = "normal"
            elif activity > settings.HEAT_ACTIVITY_INDEX:
                status = "high"
            elif activity < settings.ILLNESS_ACTIVITY_INDEX:
                status = "low"
            else:
                status = "normal"
        if block == current_block:
            phase = "in_progress"
        elif block > current_block and total <= 0:
            phase = "upcoming"
        else:
            phase = "complete"
        blocks.append({
            "block": block,
            "label": block_label(block),
            "phase": phase,
            "decisions": total,
            "seconds": total * settings.WINDOW_SECONDS,
            "shares": {metric: round(float(shares.get(metric, 0.0)), 4)
                       for metric in BLOCK_METRICS},
            "baseline": {"ready": entry_base["ready"], "days": entry_base["days"],
                         "shares": entry_base["shares"]},
            "indices": indices,
            "status": status,
        })

    if not block_base.get("available"):
        note = ("3-hour baseline is still learning. It compares the same clock block "
                f"on past clean days (needs {settings.MIN_BLOCK_DAYS} days per block).")
    elif base.get("contaminated"):
        note = ("Compared with clean days only. Unusual days skipped: "
                + ", ".join(base["contaminated"]))
    else:
        note = ("Each 3-hour block is compared with the same clock block on this "
                "cow's clean days. 100 = normal.")
    return {
        "date": today.isoformat(),
        "now": tk.iso(now),
        "current_block": current_block,
        "baseline_ready": bool(block_base.get("available")),
        "min_block_days": settings.MIN_BLOCK_DAYS,
        "blocks": blocks,
        "note": note,
    }


def compare(store, cow_id: str, days: int = 14,
            now: dt.datetime | None = None) -> dict:
    """Day-wise graph data: daily shares/indices, 3-hour blocks, day profiles."""
    now = now or tk.utcnow()
    today = tk.local_date(now)
    days = max(1, min(int(days), 60))
    start = today - dt.timedelta(days=days)
    base = compute_baseline(store, cow_id, today)
    rows = store.daily_rows(cow_id, start.isoformat(),
                            (today + dt.timedelta(days=1)).isoformat())

    daily_out: list[dict] = []
    for row in rows:
        shares = daily_shares(row)
        total = int(row.get("total") or 0)
        daily_out.append({
            "date": row["date"],
            "total": total,
            "seconds": total * settings.WINDOW_SECONDS,
            "labels": {label: int((row.get("labels") or {}).get(label, 0) or 0)
                       for label in settings.BEHAVIORS},
            "shares": shares,
            "indices": indices_for_shares(shares, base),
            "complete": row["date"] < today.isoformat(),
        })

    # Last few days in 3-hour blocks, for the eye-sight line chart.
    profile_days = max(1, min(days, settings.PROFILE_DAYS))
    profile_start = today - dt.timedelta(days=profile_days - 1)
    block_rows = store.blocks_rows(cow_id, profile_start.isoformat(),
                                   (today + dt.timedelta(days=1)).isoformat())
    bucket = {(row.get("date"), int(row.get("block", -1))): row for row in block_rows}
    profiles: list[dict] = []
    for offset in range(profile_days):
        date = profile_start + dt.timedelta(days=offset)
        day_blocks: list[dict] = []
        for block in range(BLOCK_COUNT):
            row = bucket.get((date.isoformat(), block))
            total = int((row or {}).get("total") or 0)
            shares = daily_shares(row) if row else {metric: 0.0 for metric in BLOCK_METRICS}
            day_blocks.append({
                "block": block,
                "label": block_label(block),
                "decisions": total,
                "shares": {metric: round(float(shares.get(metric, 0.0)), 4)
                           for metric in BLOCK_METRICS},
            })
        profiles.append({"date": date.isoformat(), "is_today": date == today,
                         "blocks": day_blocks})

    three_hour = block_comparison(store, cow_id, now, base)
    return {
        "cow_id": cow_id,
        "now": tk.iso(now),
        "today": today.isoformat(),
        "local_offset_minutes": tk.offset_minutes(),
        "window_seconds": settings.WINDOW_SECONDS,
        "baseline": base,
        "days": daily_out,
        "day_profiles": profiles,
        "three_hour": three_hour,
    }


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
    enough_history = store.has_decisions_at_least(cow_id, settings.OFFLINE_MIN_HISTORY)
    if enough_history and not store.is_open(cow_id, "offline"):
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

    # -- baseline change (3-hour block vs same block on past clean days) ----
    if base.get("sufficient"):
        three = block_comparison(store, cow_id, now, base)
        completed = [
            item for item in three.get("blocks") or []
            if item.get("phase") == "complete"
            and int(item.get("decisions") or 0) >= settings.MIN_BLOCK_DECISIONS
            and (item.get("baseline") or {}).get("ready")
        ]

        def low_vs_normal(item: dict) -> bool:
            indices = item.get("indices") or {}
            eating = indices.get("eating")
            rumination = indices.get("rumination")
            return ((eating is not None
                     and eating < settings.BASELINE_ALERT_LOW_INDEX)
                    or (rumination is not None
                        and rumination < settings.BASELINE_ALERT_LOW_INDEX))

        tail: list[dict] = []
        expected: int | None = None
        for item in reversed(completed):
            if not low_vs_normal(item):
                break
            if expected is not None and item["block"] != expected:
                break
            tail.insert(0, item)
            expected = item["block"] - 1

        if (len(tail) >= settings.BASELINE_ALERT_BLOCKS
                and not store.is_open(cow_id, "baseline")):
            eating_low = min((item["indices"]["eating"] for item in tail
                              if item["indices"].get("eating") is not None),
                             default=100.0)
            rum_low = min((item["indices"]["rumination"] for item in tail
                           if item["indices"].get("rumination") is not None),
                          default=100.0)
            worst = min(eating_low, rum_low)
            severity = "high" if worst < 50 else "medium"
            labels = ", ".join(item["label"] for item in tail)
            message = (f"Baseline change: eating {eating_low:.0f}% and rumination "
                       f"{rum_low:.0f}% of normal for {len(tail)} blocks "
                       f"({labels}). Check the cow.")
            alert_id = store.open_alert(cow_id, "baseline", severity, message, at)
            events.append({"action": "open", "type": "baseline",
                           "severity": severity, "message": message,
                           "at": at, "id": alert_id})

        if store.is_open(cow_id, "baseline") and completed:
            latest = completed[-1]
            indices = latest.get("indices") or {}
            eating = indices.get("eating")
            rumination = indices.get("rumination")
            if ((eating is None or eating >= settings.NORMAL_LOW)
                    and (rumination is None
                         or rumination >= settings.NORMAL_LOW)):
                store.close_alert(cow_id, "baseline", at)
                events.append({"action": "close", "type": "baseline",
                               "message": "Eating and rumination back to normal "
                                          "for this time of day.", "at": at})
    return events


def summary(store, cow_id: str, now: dt.datetime | None = None) -> dict:
    """Baseline + indices for today + 3-hour blocks + alerts for the phone app."""
    now = now or tk.utcnow()
    today = tk.local_date(now)
    base = compute_baseline(store, cow_id, today)
    today_row = store.daily_for(cow_id, today.isoformat())
    today_indices: dict[str, float | None] = {
        "activity": None, "rumination": None, "eating": None, "idle": None}
    if today_row:
        today_indices = indices_for_shares(daily_shares(today_row), base)
    alerts = store.alerts(cow_id, limit=20)
    return {
        "cow_id": cow_id,
        "now": tk.iso(now),
        "today": today.isoformat(),
        "baseline": base,
        "today_indices": today_indices,
        "three_hour": block_comparison(store, cow_id, now, base),
        "alerts": alerts,
        "open_alerts": [a for a in alerts if a.get("status") == "open"],
    }
