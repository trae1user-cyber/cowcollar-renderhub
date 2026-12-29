#!/usr/bin/env python3
"""Replay a v2 recording to RenderHub as if the collar sent it.

Use it to test the whole chain (samples -> windows -> model -> database -> page)
without the collar:

  python tools/simulate.py ../CowCollar_v2/data/RUMINATING/a10_RUMINATING.csv --speed 0
  python tools/simulate.py ../CowCollar_v2/data/RUMINATING/a10_RUMINATING.csv --speed 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_lines(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().startswith("seq,"):
            continue
        lines.append(line)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Send a recording to RenderHub.")
    parser.add_argument("csv", help="recording CSV from CowCollar_v2/data")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="RenderHub base URL")
    parser.add_argument("--key", default="", help="API_KEY if the server has one")
    parser.add_argument("--cow", default="cow-001")
    parser.add_argument("--device", default="sim-01")
    parser.add_argument("--batch", type=int, default=25, help="samples per POST")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="replay speed; 0 = as fast as possible")
    parser.add_argument("--hz", type=float, default=25.0, help="collar sample rate")
    args = parser.parse_args()

    lines = read_lines(Path(args.csv))
    if not lines:
        print("No samples in file.")
        return 1
    print(f"{len(lines)} samples from {args.csv} -> {args.url} (speed {args.speed})")

    url = args.url.rstrip("/") + "/api/samples"
    sent = 0
    decisions = 0
    last = None
    for start in range(0, len(lines), args.batch):
        chunk = lines[start:start + args.batch]
        body = ("\n".join(chunk) + "\n").encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST", headers={
            "Content-Type": "text/csv",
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
            print(f"  [{start + len(chunk)}/{len(lines)}] {last['behavior']}/{last['posture']} "
                  f"({last['behavior_conf'] * 100:.0f}%) raw={last['behavior_raw']}")
        if args.speed > 0:
            time.sleep(len(chunk) / max(args.hz * args.speed, 0.1))

    print(f"Done: sent {sent} samples, {decisions} new decisions.")
    if last is None and sent >= 325:
        print("No decision was made. Check /api/health (model ready?) and the server log.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
