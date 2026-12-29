"""Tests for the push registration endpoint and alert notifications.

Run: python -m pytest -q tests       (inside RenderHub/)

Everything uses memory storage and a fake FCM sender, so no Firebase account,
no MongoDB and no network are needed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main, push, settings
from app.store import Store

COW = "cow-001"
TOKEN_A = "fcm-token-aaaaaaaaaaaaaaaaaaaa"
TOKEN_B = "fcm-token-bbbbbbbbbbbbbbbbbbbb"


class FakeSender:
    """Records every send call; can mark some tokens as dead."""

    configured = True

    def __init__(self, drop: list[str] | None = None, error: str = ""):
        self.calls: list[tuple[list[str], dict]] = []
        self.drop = drop or []
        self.error = error

    def send(self, tokens: list[str], note: dict) -> dict:
        self.calls.append((list(tokens), note))
        if self.error:
            raise RuntimeError(self.error)
        return {"sent": len(tokens) - len(self.drop), "failed": len(self.drop),
                "drop": [t for t in tokens if t in self.drop], "error": ""}


def make_store() -> Store:
    return Store("", "")


def fake_runtime(store: Store, sender) -> SimpleNamespace:
    return SimpleNamespace(store=store, push=push.PushNotifier(store, sender))


def client_for(monkeypatch, store: Store, sender) -> TestClient:
    monkeypatch.setattr(settings, "API_KEY", "")
    monkeypatch.setattr(main, "runtime", fake_runtime(store, sender))
    return TestClient(main.app)


# -- registration endpoint ----------------------------------------------------
def test_register_saves_token_and_does_not_duplicate(monkeypatch):
    store = make_store()
    client = client_for(monkeypatch, store, FakeSender())

    body = {"token": TOKEN_A, "platform": "android", "cow_id": COW,
            "device_id": "phone-1", "app_version": "1.0"}
    first = client.post("/api/push/register", json=body)
    assert first.status_code == 200
    assert first.json() == {"ok": True, "registered": True, "cow_id": COW,
                            "devices": 1, "push_configured": True}

    body["app_version"] = "1.1"
    second = client.post("/api/push/register", json=body)
    assert second.status_code == 200
    assert second.json()["devices"] == 1
    assert store.device_tokens(COW) == [TOKEN_A]


def test_register_uses_the_default_cow_when_missing(monkeypatch):
    store = make_store()
    client = client_for(monkeypatch, store, FakeSender())

    response = client.post("/api/push/register", json={"token": TOKEN_A})
    assert response.status_code == 200
    assert response.json()["cow_id"] == settings.COW_ID
    assert store.device_tokens(settings.COW_ID) == [TOKEN_A]


def test_register_rejects_a_bad_token(monkeypatch):
    store = make_store()
    client = client_for(monkeypatch, store, FakeSender())

    for bad in ("", "short", "has space in the token value here", "x" * 5000):
        response = client.post("/api/push/register", json={"token": bad})
        assert response.status_code == 400, bad
        assert response.json()["ok"] is False
    assert store.device_count() == 0

    broken = client.post("/api/push/register", content=b"{not json",
                         headers={"Content-Type": "application/json"})
    assert broken.status_code == 400

    not_object = client.post("/api/push/register", json=[TOKEN_A])
    assert not_object.status_code == 400


def test_status_and_unregister(monkeypatch):
    store = make_store()
    client = client_for(monkeypatch, store, FakeSender())

    assert client.get("/api/push/status").json()["devices"] == 0
    client.post("/api/push/register", json={"token": TOKEN_A, "cow_id": COW})
    client.post("/api/push/register", json={"token": TOKEN_B, "cow_id": COW})

    status = client.get("/api/push/status", params={"cow_id": COW}).json()
    assert status["configured"] is True
    assert status["devices"] == 2
    assert status["types"] == ["heat", "illness", "offline", "baseline"]

    removed = client.post("/api/push/unregister", json={"token": TOKEN_A})
    assert removed.json() == {"ok": True, "removed": True}
    again = client.post("/api/push/unregister", json={"token": TOKEN_A})
    assert again.json() == {"ok": True, "removed": False}
    assert store.device_tokens(COW) == [TOKEN_B]


def test_tokens_for_another_cow_are_not_selected():
    store = make_store()
    store.register_device(TOKEN_A, cow_id=COW)
    store.register_device(TOKEN_B, cow_id="cow-002")
    assert store.device_tokens(COW) == [TOKEN_A]
    assert store.device_tokens("cow-002") == [TOKEN_B]
    assert store.device_count(COW) == 1


# -- notification content -----------------------------------------------------
def test_only_opened_heat_illness_and_offline_alerts_make_a_note():
    heat = push.notification_for(COW, {"action": "open", "type": "heat",
                                       "severity": "high", "message": "Hot",
                                       "id": "a1"})
    assert heat["title"] == "Heat alert - cow-001"
    assert heat["body"] == "Hot"
    assert heat["data"] == {"type": "heat", "severity": "high", "cow_id": COW,
                            "alert_id": "a1", "message": "Hot"}

    illness = push.notification_for(COW, {"action": "open", "type": "illness",
                                          "severity": "medium", "message": "Low"})
    assert illness["title"].startswith("Illness alert")
    assert illness["body"] == "Low"

    offline = push.notification_for(COW, {"action": "open", "type": "offline"})
    assert offline["title"].startswith("Collar offline")
    assert offline["body"] == "Collar offline"

    baseline = push.notification_for(COW, {"action": "open", "type": "baseline",
                                           "severity": "medium", "message": "Eating low"})
    assert baseline["title"] == "Baseline alert - cow-001"
    assert baseline["body"] == "Eating low"

    assert push.notification_for(COW, {"action": "close", "type": "heat"}) is None
    assert push.notification_for(COW, {"action": "open", "type": "other"}) is None
    assert push.notification_for(COW, {"type": "heat"}) is None


# -- notifier -----------------------------------------------------------------
def test_notifier_sends_to_every_device_and_drops_dead_tokens():
    store = make_store()
    store.register_device(TOKEN_A, cow_id=COW)
    store.register_device(TOKEN_B, cow_id=COW)
    sender = FakeSender(drop=[TOKEN_B])
    notifier = push.PushNotifier(store, sender)

    events = [
        {"action": "open", "type": "heat", "severity": "medium", "message": "m", "id": "1"},
        {"action": "close", "type": "heat", "message": "closed"},
        {"action": "open", "type": "offline", "severity": "medium", "message": "quiet"},
    ]
    results = notifier.notify_events(COW, events)

    assert [call[1]["title"] for call in sender.calls] == [
        "Heat alert - cow-001", "Collar offline - cow-001"]
    assert sender.calls[0][0] == [TOKEN_A, TOKEN_B]
    assert results[0]["type"] == "heat"
    assert results[0]["sent"] == 1
    assert results[1]["type"] == "offline"
    assert store.device_tokens(COW) == [TOKEN_A]

    # The next alert goes only to the device that still exists.
    sender.drop = []
    notifier.notify_events(COW, [{"action": "open", "type": "illness",
                                  "message": "sick"}])
    assert sender.calls[-1][0] == [TOKEN_A]


def test_no_registered_devices_does_not_call_the_sender():
    store = make_store()
    sender = FakeSender()
    notifier = push.PushNotifier(store, sender)

    results = notifier.notify_events(COW, [{"action": "open", "type": "heat",
                                            "message": "m"}])
    assert results == [{"type": "heat", "sent": 0, "skipped": True,
                        "error": "no registered devices"}]
    assert sender.calls == []


def test_sender_failure_never_stops_alert_handling():
    store = make_store()
    store.register_device(TOKEN_A, cow_id=COW)
    notifier = push.PushNotifier(store, FakeSender(error="network down"))

    results = notifier.notify_events(COW, [{"action": "open", "type": "heat",
                                            "message": "m"}])
    assert results[0]["sent"] == 0
    assert "network down" in results[0]["error"]
    assert store.device_tokens(COW) == [TOKEN_A]


# -- FCM sender ---------------------------------------------------------------
SERVICE = {"project_id": "cowcollar-demo", "client_email": "push@example.com",
           "private_key": "not-used-in-tests"}


def test_build_message_uses_the_alert_channel_and_string_data():
    message = push.build_message("tok", {
        "title": "Heat alert - cow-001", "body": "Hot",
        "data": {"type": "heat", "severity": "high", "alert_id": "a1"},
    })["message"]
    assert message["token"] == "tok"
    assert message["notification"] == {"title": "Heat alert - cow-001", "body": "Hot"}
    assert message["data"] == {"type": "heat", "severity": "high", "alert_id": "a1"}
    assert message["android"]["priority"] == "HIGH"
    assert message["android"]["notification"]["channel_id"] == push.CHANNEL_ID


def test_fcm_sender_posts_http_v1_and_drops_unregistered_tokens():
    posted = []

    def fake_post(url, body, headers):
        posted.append((url, json.loads(body.decode("utf-8")), headers))
        token = posted[-1][1]["message"]["token"]
        if token == TOKEN_B:
            return 404, '{"error":{"status":"NOT_FOUND","details":[{"errorCode":"UNREGISTERED"}]}}'
        if token == "boom-token-cccccccccccccccccc":
            return 500, '{"error":{"status":"INTERNAL"}}'
        return 200, '{"name":"projects/cowcollar-demo/messages/1"}'

    sender = push.FcmSender(SERVICE, token_provider=lambda: "access-123",
                            http_post=fake_post)
    result = sender.send(
        [TOKEN_A, TOKEN_B, "boom-token-cccccccccccccccccc"],
        {"title": "Heat alert - cow-001", "body": "Hot", "data": {"type": "heat"}},
    )

    assert sender.configured is True
    assert result["sent"] == 1
    assert result["failed"] == 2
    assert result["drop"] == [TOKEN_B]
    assert "HTTP 500" in result["error"]

    url, body, headers = posted[0]
    assert url == "https://fcm.googleapis.com/v1/projects/cowcollar-demo/messages:send"
    assert headers["Authorization"] == "Bearer access-123"
    assert headers["Content-Type"] == "application/json"
    assert body["message"]["token"] == TOKEN_A
    assert body["message"]["data"]["type"] == "heat"


def test_fcm_sender_is_skipped_when_not_configured():
    sender = push.FcmSender(None)
    result = sender.send([TOKEN_A], {"title": "t", "body": "b"})
    assert sender.configured is False
    assert result["skipped"] is True
    assert result["sent"] == 0
    assert "not configured" in result["error"]


def test_fcm_sender_auth_failure_is_reported_not_raised():
    def broken():
        raise RuntimeError("bad key")

    sender = push.FcmSender(SERVICE, token_provider=broken,
                            http_post=lambda *a: (200, "{}"))
    result = sender.send([TOKEN_A], {"title": "t", "body": "b"})
    assert result["sent"] == 0
    assert result["failed"] == 1
    assert "bad key" in result["error"]


def test_load_service_account_accepts_plain_and_base64():
    import base64

    raw = json.dumps(SERVICE)
    assert push.load_service_account(raw)["project_id"] == "cowcollar-demo"
    assert push.load_service_account(base64.b64encode(raw.encode()).decode())["project_id"] == "cowcollar-demo"
    assert push.load_service_account("") is None
    assert push.load_service_account("{broken") is None
    assert push.load_service_account('{"project_id":"x"}') is None


# -- runtime hook -------------------------------------------------------------
def test_evaluate_if_due_pushes_opened_alerts(monkeypatch):
    store = make_store()
    store.register_device(TOKEN_A, cow_id=COW)
    sender = FakeSender()
    runtime = main.Runtime.__new__(main.Runtime)
    runtime.store = store
    runtime.push = push.PushNotifier(store, sender)
    runtime._last_eval = {}
    runtime.pipelines = {}

    event = {"action": "open", "type": "illness", "severity": "high",
             "message": "Low for 6 h", "at": "2026-12-28T10:00:00", "id": "ill-1"}
    monkeypatch.setattr(main.insights, "compute_baseline", lambda *a, **k: {"sufficient": True})
    monkeypatch.setattr(main.insights, "evaluate", lambda *a, **k: [event])

    runtime.evaluate_if_due(COW, force=True)

    assert len(sender.calls) == 1
    tokens, note = sender.calls[0]
    assert tokens == [TOKEN_A]
    assert note["title"] == "Illness alert - cow-001"
    assert note["body"] == "Low for 6 h"
    assert note["data"]["alert_id"] == "ill-1"


def test_evaluate_if_due_stays_quiet_on_close_events(monkeypatch):
    store = make_store()
    store.register_device(TOKEN_A, cow_id=COW)
    sender = FakeSender()
    runtime = main.Runtime.__new__(main.Runtime)
    runtime.store = store
    runtime.push = push.PushNotifier(store, sender)
    runtime._last_eval = {}
    runtime.pipelines = {}

    monkeypatch.setattr(main.insights, "compute_baseline", lambda *a, **k: {})
    monkeypatch.setattr(main.insights, "evaluate", lambda *a, **k: [
        {"action": "close", "type": "heat", "message": "normal", "at": "2026-12-28T10:00:00"}])

    runtime.evaluate_if_due(COW, force=True)
    assert sender.calls == []
