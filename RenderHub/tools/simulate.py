#!/usr/bin/env python3
"""Replay a v2 recording to RenderHub as if the collar sent it.

Sends the same JSON batch format the cloud collar sends: one batch every
2 seconds (50 samples at 25 Hz), so RenderHub makes a rolling-window decision
per batch after the first 13 s.

  python tools/simulate.py ../CowCollar_v2/data/RUMINATING/a10_RUMINATING.csv --speed 0
  python tools/simulate.py ../CowCollar_v2/data/RUMINATING/a10_RUMINATING.csv --speed 4
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_rows(path: Path) -> list[dict]:
    """CSV lines -> sample dicts. Line: seq,t_us,ax,ay,az,gx,gy,gz,temp."""
    rows: list[dict] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().startswith("seq,"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            seq = int(float(parts[0]))
            t_us = int(float(parts[1]))
            values = [float(x) for x in parts[2:8]]
            temp = float(parts[8]) if len(parts) > 8 else 0.0
        except ValueError:
            continue
        rows.append({"seq": seq, "t_us": t_us,
                     "ax": values[0], "ay": values[1], "az": values[2],
                     "gx": values[3], "gy": values[4], "gz": values[5],
                     "temp": temp})
    return rows


def stamp(t_us: int) -> str:
    moment = dt.datetime.fromtimestamp(t_us / 1_000_000.0, dt.timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    parser = argparse.ArgumentParser(description="Send a recording to RenderHub.")
    parser.add_argument("csv", help="recording CSV from CowCollar_v2/data")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="RenderHub base URL")
    parser.add_argument("--key", default="", help="API_KEY if the server has one")
    parser.add_argument("--cow", default="cow-001")
    parser.add_argument("--device", default="sim-01")
    parser.add_argument("--batch", type=int, default=50, help="samples per POST (50 = 2 s)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="replay speed; 0 = as fast as possible")
    parser.add_argument("--hz", type=float, default=25.0, help="collar sample rate")
    parser.add_argument("--rssi", type=int, default=-60, help="simulated Wi-Fi signal")
    args = parser.parse_args()

    rows = read_rows(Path(args.csv))
    if not rows:
        print("No samples in file.")
        return 1
    print(f"{len(rows)} samples from {args.csv} -> {args.url} (speed {args.speed})")

    url = args.url.rstrip("/") + "/api/samples"
    sent = 0
    decisions = 0
    last = None
    for start in range(0, len(rows), args.batch):
        chunk = rows[start:start + args.batch]
        body = json.dumps({
            "cow_id": args.cow,
            "device_id": args.device,
            "sequence": chunk[0]["seq"],
            "timestamp": stamp(chunk[0]["t_us"]),
            "frequency": args.hz,
            "firmware": "sim-1",
            "rssi": args.rssi,
            "battery_mv": None,
            "samples": chunk,
        }).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST", headers={
            "Content-Type": "application/json",
            "X-API-Key": args.key,
            "X-Cow-Id": args.cow,
            "X-Device-Id": args.device,
        })
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            print(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}")
            return 1
        except urllib.error.URLError as exc:
            print(f"Cannot reach {url}: {exc.reason}")
            return 1
        sent += payload.get("accepted", 0)
        decisions += payload.get("windows", 0)
        if payload.get("last"):
            last = payload["last"]
            print(f"  [{start + len(chunk)}/{len(rows)}] {last['behavior']}/{last['posture']} "
                  f"({last['behavior_conf'] * 100:.0f}%) raw={last['behavior_raw']} "
                  f"model={last.get('model_version')}")
        if args.speed > 0:
            time.sleep(len(chunk) / max(args.hz * args.speed, 0.1))

    print(f"Done: sent {sent} samples, {decisions} decisions.")
    if last is None and sent >= 325:
        print("No decision was made. Check /api/health (model ready?) and the server log.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
