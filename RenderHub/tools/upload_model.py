#!/usr/bin/env python3
"""renderupload: send the model in RenderHub/models to Render and load it there.

RenderHub is self-contained: it does not read any other project folder.
To change the model, copy the three trained files into RenderHub/models
(or pass --src FOLDER), then run this tool.

What it does
------------
1. Takes behavior_model.joblib, posture_model.joblib and model_meta.json from
   RenderHub/models (or --src FOLDER).
2. POSTs each file to RENDER_URL/api/model/upload with the X-API-Key header.
   The Render service stores them in MongoDB GridFS and reloads the predictor
   at once. No git push, no redeploy, no restart.

Settings: RENDER_URL and API_KEY in RenderHub/.env (or environment variables,
or --url / --key).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

HUB = Path(__file__).resolve().parent.parent
FILES = ("behavior_model.joblib", "posture_model.joblib", "model_meta.json")
DEFAULT_SRC = HUB / "models"


def read_dotenv() -> dict[str, str]:
    values: dict[str, str] = {}
    path = HUB / ".env"
    if not path.exists():
        return values
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, value = line.partition("=")
            if sep and key.strip():
                values[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    return values


def call(method: str, url: str, data: bytes | None, key: str, timeout: float,
         content_type: str = "application/octet-stream") -> tuple[int, dict | str]:
    headers = {"X-API-Key": key, "Content-Type": content_type, "Accept": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            status = response.status
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        return 0, f"cannot reach {url}: {exc.reason}"
    except TimeoutError:
        return 0, f"timed out after {timeout:.0f} s ({url})"
    try:
        return status, json.loads(body)
    except json.JSONDecodeError:
        return status, body


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload the current cow collar model to Render.")
    parser.add_argument("--url", default="", help="Render service URL, e.g. https://name.onrender.com")
    parser.add_argument("--key", default="", help="API_KEY value set on Render")
    parser.add_argument("--src", default=str(DEFAULT_SRC), help="folder with the model files")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="seconds to wait per request (free Render can be asleep)")
    args = parser.parse_args()

    env = read_dotenv()
    url = (args.url or os.environ.get("RENDER_URL") or env.get("RENDER_URL") or "").strip().rstrip("/")
    key = (args.key or os.environ.get("API_KEY") or env.get("API_KEY") or "").strip()
    src = Path(args.src)

    if not url:
        print("RENDER_URL is not set.")
        print(f"Add this line to {HUB / '.env'} (or set the environment variable):")
        print("  RENDER_URL=https://your-service-name.onrender.com")
        return 1
    if not key:
        print("API_KEY is not set.")
        print(f"Add the same API key you set on Render to {HUB / '.env'}:")
        print("  API_KEY=your-secret-key")
        return 1

    missing = [name for name in FILES if not (src / name).exists()]
    if missing:
        print(f"Missing model files in {src}: {', '.join(missing)}")
        print(f"Copy the three trained model files into {DEFAULT_SRC}, then run renderupload again.")
        return 1

    meta = json.loads((src / "model_meta.json").read_text(encoding="utf-8"))
    print(f"Source : {src}")
    print(f"Model  : saved {meta.get('saved_at', '?')} | windows {meta.get('windows', '?')} "
          f"| behavior acc {(meta.get('behavior', {}).get('scores') or {}).get('accuracy')}")
    print(f"Target : {url}")

    # 1. keep the RenderHub/models snapshot in sync (no other folder is used)
    snapshot = HUB / "models"
    snapshot.mkdir(parents=True, exist_ok=True)
    if src.resolve() != snapshot.resolve():
        for name in FILES:
            shutil.copyfile(src / name, snapshot / name)
        print("Copied model files to RenderHub/models/")

    # 2. upload (meta last: the server checks it before loading)
    for name in FILES:
        data = (src / name).read_bytes()
        endpoint = f"{url}/api/model/upload?file={name}"
        print(f"Upload {name} ({len(data) / 1024:.0f} KB) ...", end=" ", flush=True)
        status, body = call("POST", endpoint, data, key, args.timeout)
        if status == 0:
            print("FAILED")
            print(f"  {body}")
            print("  If the service is asleep on the free plan, open the URL in a browser first,")
            print("  wait ~30 s until it wakes, then run renderupload again.")
            return 1
        if status != 200:
            print(f"FAILED (HTTP {status})")
            print(f"  {body}")
            return 1
        payload = body if isinstance(body, dict) else {}
        if payload.get("ok") is False:
            print("uploaded, but the model did not load")
            print(f"  {json.dumps(payload.get('model', {}), indent=2)}")
            return 1
        print("ok")

    # 3. reload + report
    print("Reload model ...", end=" ", flush=True)
    status, body = call("POST", f"{url}/api/model/reload", b"", key, args.timeout,
                        content_type="application/json")
    if status != 200 or not isinstance(body, dict) or not body.get("ok"):
        print(f"FAILED (HTTP {status})")
        print(f"  {body}")
        return 1
    print("ok")

    info = body.get("model", {})
    print()
    print("Model is live on Render:")
    print(f"  trained_at   : {info.get('trained_at')}")
    print(f"  accuracy     : {info.get('accuracy')} (smoothed {info.get('accuracy_smoothed')})")
    print(f"  posture acc  : {info.get('posture_accuracy')}")
    print(f"  trust        : {info.get('trust')}")
    print(f"  recordings   : {info.get('recording_count')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
