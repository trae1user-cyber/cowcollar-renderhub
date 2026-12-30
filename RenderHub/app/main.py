"""RenderHub: the cloud half of the cow collar.

Flow
----
1. The collar POSTs sample batches to /api/samples.
2. Every 325 samples (13 s at 25 Hz) become one window -> features -> model ->
   smoother -> one decision saved in MongoDB.
3. The phone page (served from /) reads /api/state, /api/decisions,
   /api/timeline and /api/insights.
4. `renderupload` POSTs a new model to /api/model/upload; it is kept in MongoDB
   GridFS and loaded at once, without a redeploy.

Run locally:  uvicorn app.main:app --host 127.0.0.1 --port 8000
On Render:    uvicorn app.main:app --host 0.0.0.0 --port $PORT
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import insights, push, settings, timekeys as tk
from .features import FEATURE_NAMES
from .pipeline import CowPipeline
from .predictor import Predictor
from .store import Store

WINDOW_SECONDS = settings.WINDOW_SECONDS


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _iso(moment: dt.datetime | None = None) -> str:
    return (moment or _utcnow()).isoformat(timespec="seconds")


# -- runtime -------------------------------------------------------------------
class Runtime:
    def __init__(self) -> None:
        self.store = Store(settings.MONGODB_URI, settings.MONGODB_DB)
        self.store.ensure_summary_schema()
        self._restore_models()
        self.predictor = Predictor(settings.MODELS_DIR)
        self.predictor._mtime = None
        self.predictor.reload()
        self.pipelines: dict[str, CowPipeline] = {}
        self.push = push.PushNotifier(self.store, push.FcmSender.from_env())
        self._last_eval: dict[str, dt.datetime] = {}
        self._cache: dict[str, tuple[float, object]] = {}

    def _restore_models(self) -> None:
        """Model files: MongoDB GridFS first, repo snapshot as fallback."""
        settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for name in settings.MODEL_FILES:
            data = None
            try:
                data = self.store.get_model(name)
            except Exception as exc:  # noqa: BLE001
                print(f"[model] could not read {name} from storage: {exc}", flush=True)
            if data:
                (settings.MODELS_DIR / name).write_bytes(data)
        for name in settings.MODEL_FILES:
            target = settings.MODELS_DIR / name
            source = settings.BUNDLED_MODELS_DIR / name
            if not target.exists() and source.exists():
                shutil.copyfile(source, target)

    def pipeline_for(self, cow_id: str, device_id: str | None = None) -> CowPipeline:
        key = cow_id or settings.COW_ID
        pipeline = self.pipelines.get(key)
        if pipeline is None:
            pipeline = CowPipeline(key, device_id or settings.DEVICE_ID,
                                   self.predictor, self.store)
            self.pipelines[key] = pipeline
        elif device_id:
            pipeline.device_id = device_id
        return pipeline

    def reload_model(self) -> bool:
        self.predictor._mtime = None
        self.predictor.reload()
        for pipeline in self.pipelines.values():
            pipeline.reset_smoother()
        clear_cache(self)
        return self.predictor.ready

    def evaluate_if_due(self, cow_id: str, force: bool = False) -> dict | None:
        now = _utcnow()
        last = self._last_eval.get(cow_id)
        if not force and last is not None and (now - last).total_seconds() < 60.0:
            return None
        base = insights.compute_baseline(self.store, cow_id, tk.local_date(now))
        events = insights.evaluate(self.store, cow_id, base, now)
        self._last_eval[cow_id] = now
        if events:
            for event in events:
                print(f"[alert] {cow_id} {event['action']} {event['type']}: "
                      f"{event.get('message', '')}", flush=True)
            for result in self.push.notify_events(cow_id, events):
                print(f"[push] {cow_id} {result.get('type')}: sent={result.get('sent')} "
                      f"error={result.get('error')!r}", flush=True)
        return base


runtime: Runtime | None = None


# -- small response cache -----------------------------------------------------
# Baseline and 3-hour summaries read several MongoDB collections. The phone
# polls them often, so keep the answer for a few seconds. New decisions clear
# the cache at once. Tests use fake runtimes without _cache, so it is skipped.
def cached(rt, key: str, ttl: float, build):
    cache = getattr(rt, "_cache", None)
    if cache is not None:
        item = cache.get(key)
        if item is not None and time.monotonic() < item[0]:
            return item[1]
    value = build()
    if cache is not None:
        cache[key] = (time.monotonic() + ttl, value)
    return value


def clear_cache(rt) -> None:
    cache = getattr(rt, "_cache", None)
    if cache is not None:
        cache.clear()


def get_runtime() -> Runtime:
    global runtime
    if runtime is None:
        runtime = Runtime()
    return runtime


@asynccontextmanager
async def lifespan(_: FastAPI):
    rt = get_runtime()
    print(f"[startup] storage={rt.store.mode} model_ready={rt.predictor.ready} "
          f"error={rt.predictor.error!r}", flush=True)
    yield


app = FastAPI(title="CowCollar RenderHub", version="1.0", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=700)


# -- helpers -------------------------------------------------------------------
def check_key(x_api_key: str | None, expected: str = "") -> None:
    """Reject a wrong or missing key. Empty expected falls back to API_KEY."""
    needed = expected or settings.API_KEY
    if needed and x_api_key != needed:
        raise HTTPException(status_code=401, detail="Bad or missing X-API-Key")


def check_app_key(x_api_key: str | None, key: str | None = None) -> None:
    """Phone endpoints. Open unless APP_API_KEY is set on Render."""
    needed = settings.APP_API_KEY
    if needed and x_api_key != needed and key != needed:
        raise HTTPException(status_code=401, detail="Bad or missing X-API-Key")


def require_app(x_api_key: str | None = Header(default=None),
                key: str | None = Query(default=None)) -> None:
    """FastAPI dependency for phone GET routes (skipped on direct calls)."""
    check_app_key(x_api_key, key)


def parse_samples(body: bytes, content_type: str) -> tuple[list[tuple[int, float, list[float]]], dict]:
    """Accept JSON batches or plain CSV lines (the same line the collar prints).

    JSON batch format (2 s batch from the collar):
      {cow_id, device_id, sequence, timestamp, frequency, samples:[{t_us, ax,
       ay, az, gx, gy, gz, temp}, ...]}
    Old formats still work: rows as [seq, t_us, ...] lists, CSV text, or a
    JSON object with "lines" as CSV text.
    """
    rows: list[tuple[int, float, list[float]]] = []
    meta: dict = {}

    def add_line(line: str) -> None:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            return
        try:
            seq = int(float(parts[0]))
            t_ms = float(parts[1]) / 1000.0
            vector = [float(x) for x in parts[2:8]]
        except ValueError:
            return
        rows.append((seq, t_ms, vector))

    text = body.decode("utf-8", errors="replace").strip()
    if not text:
        return rows, meta

    if "json" in content_type.lower() or text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"bad JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        meta = {"cow_id": data.get("cow_id"), "device_id": data.get("device_id"),
                "firmware": data.get("firmware"), "rssi": data.get("rssi"),
                "battery_mv": data.get("battery_mv")}
        try:
            frequency = float(data.get("frequency") or settings.SAMPLE_RATE_HZ)
        except (TypeError, ValueError):
            frequency = float(settings.SAMPLE_RATE_HZ)
        if frequency <= 0:
            frequency = float(settings.SAMPLE_RATE_HZ)
        base_ms: float | None = None
        stamp = data.get("timestamp") or data.get("time")
        if isinstance(stamp, (int, float)):
            base_ms = float(stamp) if float(stamp) > 1.0e11 else float(stamp) * 1000.0
        elif isinstance(stamp, str) and stamp.strip():
            try:
                moment = dt.datetime.fromisoformat(stamp.strip().replace("Z", "+00:00"))
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=dt.timezone.utc)
                base_ms = moment.timestamp() * 1000.0
            except ValueError:
                base_ms = None
        base_seq: int | None = None
        if data.get("sequence") is not None:
            try:
                base_seq = int(float(data["sequence"]))
            except (TypeError, ValueError):
                base_seq = None
        samples = data.get("samples") or data.get("rows") or data.get("lines") or []
        if isinstance(samples, str):
            samples = samples.splitlines()
        for index, item in enumerate(samples):
            if isinstance(item, str):
                add_line(item)
                continue
            if isinstance(item, dict):
                try:
                    vector = [float(item[k]) for k in
                              ("ax", "ay", "az", "gx", "gy", "gz")]
                except (KeyError, TypeError, ValueError):
                    continue
                t_us = item.get("t_us", item.get("timestamp_us"))
                try:
                    if t_us is not None:
                        t_ms = float(t_us) / 1000.0
                    elif base_ms is not None:
                        t_ms = base_ms + index * 1000.0 / frequency
                    else:
                        continue
                except (TypeError, ValueError):
                    continue
                fallback_seq = (base_seq + index) if base_seq is not None else index
                try:
                    seq = int(float(item.get("seq", fallback_seq)))
                except (TypeError, ValueError):
                    seq = fallback_seq
                rows.append((seq, t_ms, vector))
                continue
            if not isinstance(item, (list, tuple)) or len(item) < 8:
                continue
            try:
                seq = int(float(item[0]))
                t_ms = float(item[1]) / 1000.0
                vector = [float(x) for x in item[2:8]]
            except (TypeError, ValueError):
                continue
            rows.append((seq, t_ms, vector))
        return rows, meta

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        add_line(line)
    return rows, meta


def validate_meta(data: bytes) -> str:
    try:
        meta = json.loads(data.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return f"model_meta.json is not valid JSON: {exc}"
    if list(meta.get("features") or []) != list(FEATURE_NAMES):
        return "Model feature list does not match this server. Retrain the model."
    win = meta.get("window") or {}
    if int(win.get("samples", -1)) != int(settings.WINDOW_SAMPLES):
        return (f"Model window has {win.get('samples')} samples, server uses "
                f"{settings.WINDOW_SAMPLES}. Retrain the model.")
    if tuple((meta.get("behavior") or {}).get("labels") or []) != tuple(settings.BEHAVIORS):
        return "Behavior labels mismatch. Retrain the model."
    if tuple((meta.get("posture") or {}).get("labels") or []) != tuple(settings.POSTURES):
        return "Posture labels mismatch. Retrain the model."
    expected = len(FEATURE_NAMES) + (
        len(settings.POSTURES) if settings.USE_POSTURE_CONTEXT else 0)
    if int((meta.get("behavior") or {}).get("inputs", -1)) != expected:
        return f"Behavior model input width must be {expected}. Retrain the model."
    return ""


# -- collar input --------------------------------------------------------------
def _header_int(raw: str | None, low: int, high: int) -> int | None:
    try:
        value = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return None
    return value if low <= value <= high else None


@app.post("/api/samples")
async def post_samples(request: Request,
                       x_api_key: str | None = Header(default=None),
                       x_cow_id: str | None = Header(default=None),
                       x_device_id: str | None = Header(default=None),
                       x_firmware: str | None = Header(default=None),
                       x_rssi: str | None = Header(default=None),
                       x_battery_mv: str | None = Header(default=None)):
    check_key(x_api_key, settings.DEVICE_API_KEY)
    body = await request.body()
    if len(body) > 2_000_000:
        raise HTTPException(status_code=413, detail="batch too large (max 2 MB)")
    rows, meta = parse_samples(body, request.headers.get("content-type", ""))
    if not rows:
        raise HTTPException(status_code=400, detail="no samples in body")
    cow = (x_cow_id or meta.get("cow_id") or settings.COW_ID).strip() or settings.COW_ID
    device = (x_device_id or meta.get("device_id") or settings.DEVICE_ID).strip() or settings.DEVICE_ID
    rt = get_runtime()
    pipeline = rt.pipeline_for(cow, device)
    firmware = (x_firmware or "").strip() or str(meta.get("firmware") or "").strip() or None
    rssi = _header_int(x_rssi, -150, 0)
    if rssi is None:
        rssi = _header_int(meta.get("rssi"), -150, 0)
    battery_mv = _header_int(x_battery_mv, 0, 6000)
    if battery_mv is None:
        battery_mv = _header_int(meta.get("battery_mv"), 0, 6000)
    pipeline.note_device(firmware=firmware, rssi=rssi, battery_mv=battery_mv)
    # The last row's t_ms anchors the batch time, so stored batches uploaded
    # later get their real time in the database.
    decisions = pipeline.add_many(rows, end_t_ms=rows[-1][1])
    if decisions:
        clear_cache(rt)
        rt.evaluate_if_due(cow)
    return {
        "ok": True,
        "accepted": len(rows),
        "windows": len(decisions),
        "last": decisions[-1] if decisions else None,
        "device": pipeline.device_state(),
    }


# -- model upload --------------------------------------------------------------
@app.post("/api/model/upload")
async def upload_model(request: Request,
                       file: str = Query(..., description="file name"),
                       x_api_key: str | None = Header(default=None)):
    check_key(x_api_key, settings.ADMIN_API_KEY)
    if file not in settings.MODEL_FILES:
        raise HTTPException(status_code=400,
                            detail=f"file must be one of {list(settings.MODEL_FILES)}")
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    if len(data) > 60 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="file larger than 60 MB")
    if file == "model_meta.json":
        problem = validate_meta(data)
        if problem:
            raise HTTPException(status_code=400, detail=problem)

    rt = get_runtime()
    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = settings.MODELS_DIR / file
    temp = target.with_suffix(target.suffix + ".part")
    temp.write_bytes(data)
    os.replace(temp, target)
    try:
        rt.store.put_model(file, data)
    except Exception as exc:  # noqa: BLE001 - the running model still works
        print(f"[model] could not store {file} in MongoDB: {exc}", flush=True)

    reloaded = None
    if all((settings.MODELS_DIR / name).exists() for name in settings.MODEL_FILES):
        reloaded = rt.reload_model()
    return {
        "ok": True if reloaded is None or reloaded else False,
        "file": file,
        "bytes": len(data),
        "reloaded": reloaded,
        "model": rt.predictor.info(),
        "storage": rt.store.mode,
    }


@app.post("/api/model/reload")
def reload_model(x_api_key: str | None = Header(default=None)):
    check_key(x_api_key, settings.ADMIN_API_KEY)
    rt = get_runtime()
    ok = rt.reload_model()
    return {"ok": ok, "error": rt.predictor.error, "model": rt.predictor.info()}


# -- phone push registration ---------------------------------------------------
def _device_token(raw: object) -> str:
    token = str(raw or "").strip()
    if len(token) < 20 or len(token) > 4096 or any(ch.isspace() for ch in token):
        raise HTTPException(status_code=400, detail="bad or empty push token")
    return token


@app.post("/api/push/register")
async def push_register(request: Request):
    """The Android app saves its FCM token here after startup."""
    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"bad JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")
    token = _device_token(body.get("token"))
    cow = str(body.get("cow_id") or settings.COW_ID).strip() or settings.COW_ID
    rt = get_runtime()
    rt.store.register_device(
        token=token,
        platform=str(body.get("platform") or "android")[:20],
        cow_id=cow,
        device_id=str(body.get("device_id") or "")[:60],
        app_version=str(body.get("app_version") or "")[:30],
    )
    return {"ok": True, "registered": True, "cow_id": cow,
            "devices": rt.store.device_count(cow),
            "push_configured": bool(getattr(rt, "push", None) and rt.push.sender.configured)}


@app.post("/api/push/unregister")
async def push_unregister(request: Request):
    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"bad JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")
    token = _device_token(body.get("token"))
    rt = get_runtime()
    removed = rt.store.remove_device_token(token)
    return {"ok": True, "removed": removed}


@app.get("/api/push/status")
def push_status(cow_id: str | None = None):
    rt = get_runtime()
    cow = (cow_id or settings.COW_ID).strip() or settings.COW_ID
    sender = getattr(getattr(rt, "push", None), "sender", None)
    return {"ok": True, "cow_id": cow,
            "configured": bool(sender and sender.configured),
            "devices": rt.store.device_count(cow),
            "types": list(push.ALERT_TYPES)}


# -- what the phone app reads --------------------------------------------------
@app.get("/api/state")
def state(cow_id: str | None = None, _: None = Depends(require_app)):
    rt = get_runtime()
    cow = (cow_id or settings.COW_ID).strip() or settings.COW_ID
    now = _utcnow()
    pipeline = rt.pipeline_for(cow)
    device = pipeline.device_state()
    today = tk.local_day(now)
    row = rt.store.daily_for(cow, today) or {}
    labels = row.get("labels") or {}
    total = int(row.get("total") or 0)
    today_block = {
        "date": today,
        "total": total,
        "seconds": total * WINDOW_SECONDS,
        "labels": {
            label: {
                "decisions": int(labels.get(label, 0) or 0),
                "seconds": int(labels.get(label, 0) or 0) * WINDOW_SECONDS,
                "share": round(float(labels.get(label, 0) or 0) / total, 4) if total else 0.0,
            }
            for label in settings.BEHAVIORS
        },
    }
    current = pipeline.last_decision
    if current is None:
        current = rt.store.last_decision(cow)
    alerts = [a for a in rt.store.alerts(cow, limit=10) if a.get("status") == "open"]
    return {
        "ok": True,
        "cow_id": cow,
        "now": now.isoformat(timespec="seconds"),
        "local_offset_minutes": tk.offset_minutes(),
        "device": device,
        "current": current,
        "today": today_block,
        "model": rt.predictor.info(),
        "storage": {"mode": rt.store.mode, "error": rt.store.error},
        "alerts": alerts,
        "window_seconds": WINDOW_SECONDS,
    }


@app.get("/api/state/{cow_id}")
def state_cow(cow_id: str, _: None = Depends(require_app)):
    return state(cow_id=cow_id)


@app.get("/api/decisions")
def decisions(cow_id: str | None = None,
              hours: float = Query(24.0, ge=0.1, le=24 * 60),
              limit: int = Query(50, ge=1, le=1000),
              _: None = Depends(require_app)):
    rt = get_runtime()
    cow = (cow_id or settings.COW_ID).strip() or settings.COW_ID
    since = _iso(_utcnow() - dt.timedelta(hours=hours))
    return {"ok": True, "cow_id": cow, "since": since,
            "decisions": rt.store.decisions(cow, since=since, limit=limit)}


@app.get("/api/decisions/{cow_id}")
def decisions_cow(cow_id: str,
                  hours: float = Query(24.0, ge=0.1, le=24 * 60),
                  limit: int = Query(50, ge=1, le=1000),
                  _: None = Depends(require_app)):
    return decisions(cow_id=cow_id, hours=hours, limit=limit)


@app.get("/api/timeline")
def timeline(cow_id: str | None = None,
             hours: int = Query(24, ge=1, le=24 * 21),
             _: None = Depends(require_app)):
    rt = get_runtime()
    cow = (cow_id or settings.COW_ID).strip() or settings.COW_ID

    def build():
        now = _utcnow()
        base = insights.compute_baseline(rt.store, cow, tk.local_date(now))
        rows = insights.hourly_metrics(rt.store, cow, base, now, hours=hours)
        return {"ok": True, "cow_id": cow, "hours": hours,
                "now": now.isoformat(timespec="seconds"), "rows": rows}

    return cached(rt, f"timeline:{cow}:{hours}", 15.0, build)


@app.get("/api/timeline/{cow_id}")
def timeline_cow(cow_id: str, hours: int = Query(24, ge=1, le=24 * 21),
                 _: None = Depends(require_app)):
    return timeline(cow_id=cow_id, hours=hours)


@app.get("/api/days")
def days(cow_id: str | None = None,
         days: int = Query(14, ge=1, le=60),
         _: None = Depends(require_app)):
    """Daily rows for comparisons: today, yesterday, averages, baseline."""
    rt = get_runtime()
    cow = (cow_id or settings.COW_ID).strip() or settings.COW_ID
    now = _utcnow()
    today = tk.local_date(now)
    start = today - dt.timedelta(days=days)
    rows = rt.store.daily_rows(cow, start.isoformat(), (today + dt.timedelta(days=1)).isoformat())
    base = insights.compute_baseline(rt.store, cow, today)
    out = []
    for row in rows:
        shares = insights.daily_shares(row)
        total = int(row.get("total") or 0)
        labels = row.get("labels") or {}
        out.append({
            "date": row["date"],
            "total": total,
            "seconds": total * WINDOW_SECONDS,
            "labels": {label: int(labels.get(label, 0) or 0) for label in settings.BEHAVIORS},
            "shares": shares,
            "indices": insights.indices_for_shares(shares, base),
            "complete": row["date"] < today.isoformat(),
        })
    return {"ok": True, "cow_id": cow, "now": _iso(now), "today": today.isoformat(),
            "local_offset_minutes": tk.offset_minutes(),
            "baseline": base, "days": out}


@app.get("/api/days/{cow_id}")
def days_cow(cow_id: str, days: int = Query(14, ge=1, le=60),
             _: None = Depends(require_app)):
    return days(cow_id=cow_id, days=days)


@app.get("/api/compare")
def compare(cow_id: str | None = None,
            days: int = Query(14, ge=1, le=60),
            _: None = Depends(require_app)):
    """Day-wise graphs + 3-hour block baseline comparison from Render."""
    rt = get_runtime()
    cow = (cow_id or settings.COW_ID).strip() or settings.COW_ID
    return cached(rt, f"compare:{cow}:{days}", 30.0,
                  lambda: {"ok": True, **insights.compare(rt.store, cow, days=days)})


@app.get("/api/insights")
def insight_summary(cow_id: str | None = None, _: None = Depends(require_app)):
    rt = get_runtime()
    cow = (cow_id or settings.COW_ID).strip() or settings.COW_ID
    rt.evaluate_if_due(cow)
    return cached(rt, f"insights:{cow}", 10.0,
                  lambda: {"ok": True, **insights.summary(rt.store, cow)})


@app.get("/api/dashboard")
def dashboard(cow_id: str | None = None,
              days: int = Query(14, ge=1, le=60),
              _: None = Depends(require_app)):
    """Everything the slow app screens need, in one request.

    One HTTPS round trip instead of four makes the phone app much faster on a
    weak mobile link and on a cold Render start.
    """
    rt = get_runtime()
    cow = (cow_id or settings.COW_ID).strip() or settings.COW_ID
    rt.evaluate_if_due(cow)
    return {
        "ok": True,
        "cow_id": cow,
        "now": _iso(),
        "state": state(cow_id=cow),
        "insights": insight_summary(cow_id=cow),
        "timeline": timeline(cow_id=cow, hours=24),
        "decisions": decisions(cow_id=cow, hours=24.0, limit=150),
        "compare": compare(cow_id=cow, days=days),
    }


@app.get("/api/signal")
def signal_live(cow_id: str | None = None,
                seconds: float = Query(10.0, ge=1.0, le=15.0),
                _: None = Depends(require_app)):
    """Last few seconds of raw samples for the live signal graphs."""
    rt = get_runtime()
    cow = (cow_id or settings.COW_ID).strip() or settings.COW_ID
    pipeline = rt.pipeline_for(cow)
    state_now = pipeline.device_state()
    samples = pipeline.recent_samples(seconds)
    return {"ok": True, "cow_id": cow, "device_id": pipeline.device_id,
            "hz": state_now.get("hz"), "online": state_now.get("online"),
            "window_seconds": seconds,
            "samples": samples}


@app.get("/api/signal/{cow_id}")
def signal_cow(cow_id: str, seconds: float = Query(10.0, ge=1.0, le=15.0),
               _: None = Depends(require_app)):
    return signal_live(cow_id=cow_id, seconds=seconds)


@app.get("/api/device/{device_id}")
def device_status(device_id: str, _: None = Depends(require_app)):
    """Collar health: battery, Wi-Fi signal, status and last_seen."""
    rt = get_runtime()
    doc = rt.store.collar_device(device_id) or {}
    for pipeline in getattr(rt, "pipelines", {}).values():
        if pipeline.device_id == device_id:
            live = pipeline.device_state()
            merged = {**doc, **live}
            merged["status"] = "ONLINE" if live.get("online") else "OFFLINE"
            return {"ok": True, **merged}
    if not doc:
        raise HTTPException(status_code=404, detail=f"unknown device {device_id}")
    seen = tk.parse_iso(doc.get("last_seen"))
    online = False
    if seen is not None:
        online = (_utcnow() - seen).total_seconds() <= settings.DEVICE_OFFLINE_SECONDS
    return {"ok": True, **doc, "online": online,
            "status": "ONLINE" if online else "OFFLINE"}


@app.get("/api/health")
def health():
    rt = get_runtime()
    return {
        "ok": True,
        "service": "cowcollar-renderhub",
        "storage": rt.store.mode,
        "storage_error": rt.store.error,
        "model_ready": rt.predictor.ready,
        "model_error": rt.predictor.error,
        "model": rt.predictor.info(),
        "cow_id": settings.COW_ID,
        "window_samples": settings.WINDOW_SAMPLES,
        "sample_rate_hz": settings.SAMPLE_RATE_HZ,
        "api_key_set": bool(settings.API_KEY),
        "local_utc_offset_minutes": tk.offset_minutes(),
        "retention_days": settings.DATA_RETENTION_DAYS,
        "data": rt.store.stats(),
    }


# -- phone page (PWA) ----------------------------------------------------------
STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
    "/sw.js": ("sw.js", "application/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}


def _make_static(filename: str, media_type: str):
    def serve():
        path = settings.WEB_DIR / filename
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"missing {filename}")
        return FileResponse(path, media_type=media_type)

    return serve


for _route, (_filename, _media) in STATIC_ROUTES.items():
    app.get(_route, include_in_schema=False)(_make_static(_filename, _media))


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code,
                        content={"ok": False, "error": exc.detail})
