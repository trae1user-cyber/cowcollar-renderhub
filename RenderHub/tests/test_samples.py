"""Cloud collar samples: real UTC time from t_us and device headers."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import main, settings
from app.pipeline import CowPipeline
from app.predictor import Predictor
from app.store import Store

COW = "cow-001"
MODELS = Path(__file__).resolve().parents[1] / "models"


def make_runtime():
    store = Store("", "")
    predictor = Predictor(MODELS)
    predictor.reload()
    pipelines: dict[str, CowPipeline] = {}

    def pipeline_for(cow_id: str, device_id: str | None = None) -> CowPipeline:
        key = cow_id or settings.COW_ID
        if key not in pipelines:
            pipelines[key] = CowPipeline(key, device_id or settings.DEVICE_ID, predictor, store)
        return pipelines[key]

    return SimpleNamespace(store=store, pipelines=pipelines, predictor=predictor,
                           pipeline_for=pipeline_for, _cache={},
                           evaluate_if_due=lambda *a, **k: None)


def test_late_batch_keeps_real_utc_time_and_device_headers(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "test-key")
    monkeypatch.setattr(main, "runtime", make_runtime())
    client = TestClient(main.app)

    end = dt.datetime.now(dt.timezone.utc).replace(microsecond=0) - dt.timedelta(hours=2)
    end_us = int(end.timestamp() * 1_000_000)
    lines = ["# firmware=collar-cloud-1"]
    for i in range(settings.WINDOW_SAMPLES):
        t_us = end_us - (settings.WINDOW_SAMPLES - 1 - i) * 40_000
        lines.append(f"{i},{t_us},0.0,0.0,1.0,0.0,0.0,0.0,30.0")
    body = "\n".join(lines) + "\n"

    response = client.post("/api/samples", content=body, headers={
        "Content-Type": "text/csv",
        "X-API-Key": "test-key",
        "X-Cow-Id": COW,
        "X-Device-Id": "collar-01",
        "X-Firmware": "collar-cloud-1",
        "X-Rssi": "-61",
        "X-Battery-Mv": "4012",
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["accepted"] == settings.WINDOW_SAMPLES
    assert payload["windows"] == 1
    device = payload["device"]
    assert device["firmware"] == "collar-cloud-1"
    assert device["rssi"] == -61
    assert device["battery_mv"] == 4012
    at = dt.datetime.fromisoformat(payload["last"]["at"])
    assert abs((at - end).total_seconds()) <= 1.0


def test_bad_device_headers_are_ignored(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "test-key")
    monkeypatch.setattr(main, "runtime", make_runtime())
    client = TestClient(main.app)

    now_us = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1_000_000)
    lines = [f"{i},{now_us - (settings.WINDOW_SAMPLES - 1 - i) * 40_000},0,0,1,0,0,0,30"
             for i in range(settings.WINDOW_SAMPLES)]
    response = client.post("/api/samples", content="\n".join(lines) + "\n", headers={
        "Content-Type": "text/csv", "X-API-Key": "test-key",
        "X-Rssi": "abc", "X-Battery-Mv": "99999",
    })
    assert response.status_code == 200
    device = response.json()["device"]
    assert device["firmware"] is None
    assert device["rssi"] is None
    assert device["battery_mv"] is None


def test_dashboard_returns_all_slow_screens_in_one_call(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "test-key")
    runtime = make_runtime()
    monkeypatch.setattr(main, "runtime", runtime)
    client = TestClient(main.app)

    response = client.get("/api/dashboard")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    for key in ("state", "insights", "timeline", "decisions", "compare"):
        assert key in body, key
        assert body[key]["ok"] is True
    assert body["state"]["device"]["device_id"]
    # The second call is served from the cache (same object kept by the runtime).
    assert runtime._cache, "dashboard should fill the cache"
    again = client.get("/api/dashboard")
    assert again.status_code == 200
    assert again.json()["compare"]["today"] == body["compare"]["today"]


def test_resent_chunk_is_ignored_and_not_stored_twice(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "test-key")
    monkeypatch.setattr(main, "runtime", make_runtime())
    client = TestClient(main.app)

    end = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    end_us = int(end.timestamp() * 1_000_000)
    lines = [f"{i},{end_us - (settings.WINDOW_SAMPLES - 1 - i) * 40_000},0,0,1,0,0,0,30"
             for i in range(settings.WINDOW_SAMPLES)]
    body = "\n".join(lines) + "\n"
    headers = {"Content-Type": "text/csv", "X-API-Key": "test-key",
               "X-Cow-Id": COW, "X-Device-Id": "collar-01"}

    first = client.post("/api/samples", content=body, headers=headers).json()
    assert first["windows"] == 1
    assert first["device"]["total"] == settings.WINDOW_SAMPLES

    # The same file arrives again (for example: 200 answer was lost).
    second = client.post("/api/samples", content=body, headers=headers).json()
    assert second["windows"] == 0
    assert second["device"]["total"] == settings.WINDOW_SAMPLES
    assert second["device"]["gaps"] == 0


def _json_batch(start_seq: int, start_us: int, count: int, cow: str = COW,
                device: str = "collar-json") -> dict:
    samples = [
        {"t_us": start_us + i * 40_000, "ax": 0.0, "ay": 0.0, "az": 1.0,
         "gx": 0.0, "gy": 0.0, "gz": 0.0, "temp": 30.0}
        for i in range(count)
    ]
    stamp = dt.datetime.fromtimestamp(start_us / 1_000_000.0, dt.timezone.utc)
    return {
        "cow_id": cow, "device_id": device,
        "sequence": start_seq, "timestamp": stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frequency": 25, "firmware": "collar-cloud-3", "rssi": -62,
        "battery_mv": 4155, "samples": samples,
    }


def test_json_batches_roll_the_window_and_save_device_and_cow(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "test-key")
    monkeypatch.setattr(settings, "DEVICE_API_KEY", "test-key")
    runtime = make_runtime()
    monkeypatch.setattr(main, "runtime", runtime)
    client = TestClient(main.app)
    headers = {"Content-Type": "application/json", "X-API-Key": "test-key"}

    end = dt.datetime.now(dt.timezone.utc).replace(microsecond=0) - dt.timedelta(minutes=1)
    start_us = int((end.timestamp() - 20) * 1_000_000)
    # 6 batches of 50 = 300 samples: window not full yet.
    for b in range(6):
        body = _json_batch(b * 50, start_us + b * 50 * 40_000, 50)
        reply = client.post("/api/samples", json=body, headers=headers)
        assert reply.status_code == 200, reply.text
        assert reply.json()["windows"] == 0

    # Batch 7 fills the 325-sample window -> one decision.
    body = _json_batch(300, start_us + 300 * 40_000, 50)
    reply = client.post("/api/samples", json=body, headers=headers).json()
    assert reply["windows"] == 1
    decision = reply["last"]
    assert decision["behavior"] in settings.BEHAVIORS
    assert decision["posture"] in settings.POSTURES
    for key in ("confidence", "timestamp", "model_version", "at"):
        assert decision.get(key) not in (None, ""), key

    # Batch 8 rolls the window by 50 samples -> one more decision.
    body = _json_batch(350, start_us + 350 * 40_000, 50)
    reply = client.post("/api/samples", json=body, headers=headers).json()
    assert reply["windows"] == 1

    # A resent batch (same sequence and time) changes nothing.
    again = client.post("/api/samples", json=body, headers=headers).json()
    assert again["windows"] == 0
    assert again["device"]["total"] == 400

    # devices and cows collections are filled.
    collar = runtime.store.collar_device("collar-json")
    assert collar["cow_id"] == COW
    assert collar["battery_mv"] == 4155
    assert collar["wifi_signal"] == -62
    assert collar["status"] == "ONLINE"
    assert collar["battery"] == 95
    assert runtime.store.cow(COW)["device_id"] == "collar-json"

    # Path endpoints return the same data as the query endpoints.
    for path in (f"/api/state/{COW}", f"/api/decisions/{COW}",
                 "/api/device/collar-json", f"/api/timeline/{COW}"):
        got = client.get(path)
        assert got.status_code == 200, path
    assert client.get("/api/device/collar-json").json()["online"] is True
    assert len(runtime.store.decisions(COW)) == 2

    # Live signal endpoint: last seconds of raw samples as rows of 7 numbers.
    signal = client.get("/api/signal?seconds=10")
    assert signal.status_code == 200
    payload = signal.json()
    assert payload["ok"] is True and payload["cow_id"] == COW
    assert len(payload["samples"]) > 0
    assert len(payload["samples"][0]) == 7
    assert client.get(f"/api/signal/{COW}").status_code == 200
