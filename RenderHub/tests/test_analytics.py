"""Day-wise summaries, 3-hour blocks and the local-day baseline comparison."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import insights, main, settings, timekeys as tk
from app.store import Store

COW = "cow-001"


def decision(at: dt.datetime, behavior: str = "WALKING",
             posture: str = "STANDING") -> dict:
    return {
        "cow_id": COW,
        "device_id": "test",
        "at": at.astimezone(dt.timezone.utc).isoformat(timespec="seconds"),
        "behavior": behavior,
        "posture": posture,
        "behavior_conf": 0.9,
        "posture_conf": 0.9,
    }


def fill_block(store: Store, day: dt.date, block: int, count: int,
               weights: dict[str, int], posture: str = "STANDING") -> None:
    """Write `count` decisions inside one local 3-hour block."""
    start_local = dt.datetime(day.year, day.month, day.day, block * 3, 0, 0,
                              tzinfo=dt.timezone.utc) - tk.offset_delta()
    made = 0
    for behavior, n in weights.items():
        for i in range(n):
            at = start_local + dt.timedelta(seconds=13 * made + 5)
            store.save_decision(decision(at, behavior, posture))
            made += 1
    for i in range(count - made):
        at = start_local + dt.timedelta(seconds=13 * made + 5)
        store.save_decision(decision(at, "IDLE", posture))
        made += 1


def test_local_day_and_block_use_farm_offset():
    store = Store("", "")
    # 20:00 UTC is 01:30 next day in India (+05:30), block 0.
    at = dt.datetime(2026, 12, 28, 20, 0, tzinfo=dt.timezone.utc)
    store.save_decision(decision(at, "EATING", "STANDING"))
    assert store.daily_for(COW, "2026-12-29")["total"] == 1
    blocks = store.blocks_rows(COW, "2026-12-29", "2026-12-30")
    assert len(blocks) == 1
    assert blocks[0]["block"] == 0
    assert blocks[0]["labels"]["EATING"] == 1


def make_history() -> Store:
    """8 clean days with a stable normal pattern, plus today's blocks."""
    store = Store("", "")
    today = tk.local_date()
    for back in range(1, 9):
        day = today - dt.timedelta(days=back)
        for block in range(8):
            # 100 decisions: 30 walking, 30 ruminating, 20 eating, 20 idle
            fill_block(store, day, block, 100,
                       {"WALKING": 30, "RUMINATING": 30, "EATING": 20},
                       posture="LYING" if block == 0 else "STANDING")
    return store


def test_block_baseline_uses_same_clock_block_on_clean_days():
    store = make_history()
    today = tk.local_date()
    base = insights.compute_baseline(store, COW, today)
    assert base["sufficient"] is True
    assert base["clean_days"] == 8
    block_base = insights.compute_block_baseline(store, COW, today, base)
    assert block_base["available"] is True
    for block in range(8):
        entry = block_base["blocks"][str(block)]
        assert entry["ready"] is True
        assert entry["days"] == 8
        assert entry["shares"]["walking_share"] == 0.3
        assert entry["shares"]["ruminating_share"] == 0.3


def test_three_hour_comparison_flags_today_block():
    store = make_history()
    today = tk.local_date()
    block = 2  # 06:00-09:00 local
    # Today: block 2 has double walking (60%), block 3 is normal (30%).
    fill_block(store, today, block, 100,
               {"WALKING": 60, "RUMINATING": 10, "EATING": 10})
    fill_block(store, today, 3, 100,
               {"WALKING": 30, "RUMINATING": 30, "EATING": 20})
    now = dt.datetime(today.year, today.month, today.day, 10, 0, 0,
                      tzinfo=dt.timezone.utc) - tk.offset_delta()
    result = insights.block_comparison(store, COW, now)
    assert result["baseline_ready"] is True
    blocks = {item["block"]: item for item in result["blocks"]}
    assert blocks[block]["indices"]["activity"] == 200.0
    assert blocks[block]["status"] == "high"
    assert blocks[3]["indices"]["activity"] == 100.0
    assert blocks[3]["status"] == "normal"
    assert blocks[7]["status"] == "no_data"


def test_compare_endpoint_returns_daywise_and_profiles(monkeypatch):
    store = make_history()
    today = tk.local_date()
    fill_block(store, today, 0, 100,
               {"WALKING": 40, "RUMINATING": 20, "EATING": 20})
    runtime = SimpleNamespace(
        store=store,
        pipelines={},
        _last_eval={},
        push=SimpleNamespace(notify_events=lambda *a, **k: []),
        evaluate_if_due=lambda *a, **k: None,
    )
    monkeypatch.setattr(main, "runtime", runtime)
    client = TestClient(main.app)

    response = client.get("/api/compare", params={"days": 14})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["today"] == today.isoformat()
    assert len(body["days"]) == 9  # 8 past days + today
    assert len(body["day_profiles"]) == settings.PROFILE_DAYS
    assert len(body["three_hour"]["blocks"]) == 8
    today_row = body["days"][-1]
    assert today_row["date"] == today.isoformat()
    assert today_row["complete"] is False
    assert today_row["shares"]["walking_share"] == 0.4
    assert today_row["indices"]["activity"] == 133.3

    insight = client.get("/api/insights").json()
    assert "three_hour" in insight
    assert len(insight["three_hour"]["blocks"]) == 8
    assert insight["today"] == today.isoformat()


def test_baseline_alert_opens_and_closes():
    store = make_history()
    today = tk.local_date()
    # Today blocks 0 and 1: eating only 5% instead of the normal 20%.
    for block in (0, 1):
        fill_block(store, today, block, 100,
                   {"WALKING": 40, "RUMINATING": 30, "EATING": 5})
    now = dt.datetime(today.year, today.month, today.day, 6, 0, 0,
                      tzinfo=dt.timezone.utc) - tk.offset_delta()
    base = insights.compute_baseline(store, COW, today)
    events = insights.evaluate(store, COW, base, now)
    opened = [e for e in events if e["type"] == "baseline"]
    assert len(opened) == 1
    assert opened[0]["action"] == "open"
    assert opened[0]["severity"] == "high"  # eating is 25% of normal
    assert "Baseline change" in opened[0]["message"]
    assert store.is_open(COW, "baseline") is True

    # Block 2 is normal, so the alert closes.
    fill_block(store, today, 2, 100,
               {"WALKING": 30, "RUMINATING": 30, "EATING": 20})
    later = now + dt.timedelta(hours=3)
    events = insights.evaluate(store, COW, base, later)
    closed = [e for e in events if e["type"] == "baseline"]
    assert closed and closed[0]["action"] == "close"
    assert store.is_open(COW, "baseline") is False
