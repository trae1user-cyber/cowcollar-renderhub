"""Push notifications for the phone app (Firebase Cloud Messaging, HTTP v1).

Flow
----
1. The Android app gets an FCM token from Firebase and POSTs it to
   /api/push/register. Tokens are kept in the Store (MongoDB when configured).
2. When insights.evaluate() opens a heat, illness or collar-offline alert,
   PushNotifier sends one notification to every registered device for that cow.
3. Tokens that FCM says are no longer registered are removed from the store.

Setup: put the Firebase service account JSON in FCM_SERVICE_ACCOUNT_JSON on
Render (plain JSON or base64). Without it, alerts still work; push is skipped.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request

from . import settings

#: The alert types that wake the stockman's phone.
ALERT_TYPES = ("heat", "illness", "offline", "baseline")
TITLES = {
    "heat": "Heat alert",
    "illness": "Illness alert",
    "offline": "Collar offline",
    "baseline": "Baseline alert",
}
CHANNEL_ID = "collar_alerts"
FCM_SCOPE = "https://www.googleapis.com/auth/firebase.messaging"
FCM_URL = "https://fcm.googleapis.com/v1/projects/{project}/messages:send"


def notification_for(cow_id: str, event: dict) -> dict | None:
    """Turn one alert event into a notification, or None if it is not sent.

    Only an opened heat, illness or offline alert sends a push. Closing an
    alert stays quiet: the phone shows the new state on its next poll.
    """
    if event.get("action") != "open":
        return None
    kind = str(event.get("type") or "")
    if kind not in ALERT_TYPES:
        return None
    severity = str(event.get("severity") or "medium")
    message = str(event.get("message") or "")
    alert_id = str(event.get("id") or "")
    return {
        "title": f"{TITLES[kind]} - {cow_id}",
        "body": message or TITLES[kind],
        "data": {
            "type": kind,
            "severity": severity,
            "cow_id": str(cow_id),
            "alert_id": alert_id,
            "message": message,
        },
    }


def build_message(token: str, note: dict) -> dict:
    """One FCM HTTP v1 message for one device."""
    return {
        "message": {
            "token": token,
            "notification": {"title": note["title"], "body": note["body"]},
            # Every data value must be a string in FCM.
            "data": {str(k): str(v) for k, v in (note.get("data") or {}).items()},
            "android": {
                "priority": "HIGH",
                "notification": {
                    "channel_id": CHANNEL_ID,
                    "sound": "default",
                },
            },
        }
    }


def load_service_account(raw: str) -> dict | None:
    """Accept the service account JSON as plain text or base64."""
    text = (raw or "").strip()
    if not text:
        return None
    if not text.startswith("{"):
        try:
            text = base64.b64decode(text).decode("utf-8")
        except Exception:  # noqa: BLE001
            return None
    try:
        info = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(info, dict) or not info.get("project_id") or not info.get("client_email"):
        return None
    return info


class FcmSender:
    """Sends push messages through the FCM HTTP v1 API.

    token_provider and http_post can be replaced in tests, so no real Firebase
    account and no network are needed there.
    """

    def __init__(self, service_account: dict | None, token_provider=None, http_post=None):
        self.service_account = service_account or None
        self._token_provider = token_provider
        self._http_post = http_post
        self._token = ""

    @classmethod
    def from_env(cls) -> "FcmSender":
        return cls(load_service_account(settings.FCM_SERVICE_ACCOUNT_JSON))

    @property
    def configured(self) -> bool:
        return bool(self.service_account)

    @property
    def project_id(self) -> str:
        return str((self.service_account or {}).get("project_id") or "")

    def _access_token(self) -> str:
        if self._token:
            return self._token
        if self._token_provider is not None:
            self._token = str(self._token_provider())
            return self._token
        # Imported here so the service runs without the library until push is set up.
        from google.auth.transport.requests import Request
        from google.oauth2 import service_account as sa

        credentials = sa.Credentials.from_service_account_info(
            self.service_account, scopes=[FCM_SCOPE])
        credentials.refresh(Request())
        self._token = credentials.token
        return self._token

    def _post(self, url: str, body: bytes, headers: dict) -> tuple[int, str]:
        if self._http_post is not None:
            return self._http_post(url, body, headers)
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return response.status, response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", errors="replace")

    def send(self, tokens: list[str], note: dict) -> dict:
        """Send one note to many tokens. Returns sent count and tokens to drop."""
        result = {"sent": 0, "failed": 0, "drop": [], "error": "", "skipped": False}
        if not tokens:
            result["skipped"] = True
            return result
        if not self.configured:
            result["skipped"] = True
            result["error"] = "push not configured (FCM_SERVICE_ACCOUNT_JSON is empty)"
            return result
        try:
            access_token = self._access_token()
        except Exception as exc:  # noqa: BLE001 - never break alert evaluation
            result["failed"] = len(tokens)
            result["error"] = f"auth failed: {type(exc).__name__}: {exc}"
            return result
        url = FCM_URL.format(project=self.project_id)
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        }
        errors: list[str] = []
        for token in tokens:
            body = json.dumps(build_message(token, note)).encode("utf-8")
            try:
                code, text = self._post(url, body, headers)
            except Exception as exc:  # noqa: BLE001
                result["failed"] += 1
                errors.append(f"{type(exc).__name__}: {exc}")
                continue
            if 200 <= code < 300:
                result["sent"] += 1
                continue
            result["failed"] += 1
            errors.append(f"HTTP {code}: {text[:120]}")
            if code == 404 or "UNREGISTERED" in text:
                result["drop"].append(token)
        result["error"] = "; ".join(errors)[:300]
        return result


class PushNotifier:
    """Sends opened alerts to the devices registered for a cow."""

    def __init__(self, store, sender: FcmSender) -> None:
        self.store = store
        self.sender = sender

    def notify_events(self, cow_id: str, events: list[dict]) -> list[dict]:
        sent: list[dict] = []
        for event in events or []:
            note = notification_for(cow_id, event)
            if note is None:
                continue
            tokens = self.store.device_tokens(cow_id)
            if not tokens:
                sent.append({"type": event.get("type"), "sent": 0, "skipped": True,
                             "error": "no registered devices"})
                continue
            try:
                result = self.sender.send(tokens, note)
            except Exception as exc:  # noqa: BLE001 - alerts must still be stored
                result = {"sent": 0, "failed": len(tokens), "drop": [],
                          "error": f"{type(exc).__name__}: {exc}"}
            for token in result.get("drop") or []:
                try:
                    self.store.remove_device_token(token)
                except Exception:  # noqa: BLE001
                    pass
            sent.append({"type": event.get("type"), "sent": result.get("sent", 0),
                         "failed": result.get("failed", 0),
                         "error": result.get("error", "")})
        return sent
