#!/usr/bin/env python3
"""Build a dummy still/moving model for RenderHub (demo only).

The collar is either STILL or MOVING:
  * STILL  -> behavior IDLE, posture LYING or STANDING (resting)
  * MOVING -> behavior WALKING, posture STANDING

MPU data is synthetic: constant gravity + small noise for still, and
oscillating acceleration/gyro for moving. This model is for wiring RenderHub,
MongoDB and the Android app together. It is NOT a trained CowCollar model.

It writes only into RenderHub/models. CowCollar_v2 and CowCollar_v3 are never
touched. Running `renderupload` (or POST /api/model/upload) with a real v3
model replaces all three files and the server reloads the real model at once.

Run from RenderHub:
    python tools/train_dummy.py
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

HUB = Path(__file__).resolve().parent.parent
if str(HUB) not in sys.path:
    sys.path.insert(0, str(HUB))

from app import settings  # noqa: E402
from app.features import FEATURE_NAMES, feature_vector  # noqa: E402

FS = settings.SAMPLE_RATE_HZ
N = settings.WINDOW_SAMPLES
BEHAVIORS = list(settings.BEHAVIORS)
POSTURES = list(settings.POSTURES)
OUT = HUB / "models"


def _orientation(rng: np.random.Generator, upright: bool) -> np.ndarray:
    """Unit gravity vector. Standing is mostly +z, lying is mostly -y."""
    if upright:
        base = np.array([0.0, 0.0, 1.0])
    else:
        base = np.array([0.0, -1.0, 0.0])
    tilt = rng.normal(0.0, 0.10, size=3)
    vector = base + tilt
    return vector / np.linalg.norm(vector)


def still_window(rng: np.random.Generator, upright: bool) -> np.ndarray:
    """Collar is still: gravity plus small sensor noise."""
    g = _orientation(rng, upright)
    acc = g[None, :] + rng.normal(0.0, 0.0035, size=(N, 3))
    # A tiny slow sway, like a cow breathing while resting.
    t = np.arange(N, dtype=np.float64) / FS
    sway = 0.0025 * np.sin(2.0 * np.pi * rng.uniform(0.15, 0.35) * t + rng.uniform(0, 6.28))
    acc[:, 0] += sway
    gyr = rng.normal(0.0, 0.08, size=(N, 3))
    return np.hstack([acc, gyr])


def moving_window(rng: np.random.Generator) -> np.ndarray:
    """Collar is moving: upright posture with clear movement on all axes."""
    g = _orientation(rng, True)
    t = np.arange(N, dtype=np.float64) / FS
    acc = np.tile(g, (N, 1)) + rng.normal(0.0, 0.02, size=(N, 3))
    gyr = rng.normal(0.0, 4.0, size=(N, 3))
    # A few movement bursts with different frequencies and directions.
    for _ in range(int(rng.integers(2, 5))):
        freq = rng.uniform(0.6, 2.4)
        amp = rng.uniform(0.12, 0.55)
        axis = rng.integers(0, 3)
        phase = rng.uniform(0, 2 * np.pi)
        envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.1, 0.5) * t + rng.uniform(0, 6.28))
        acc[:, axis] += amp * envelope * np.sin(2.0 * np.pi * freq * t + phase)
        gyr[:, (axis + 1) % 3] += rng.uniform(40.0, 140.0) * envelope * np.sin(
            2.0 * np.pi * freq * t + phase + 0.8)
    return np.hstack([acc, gyr])


def build_dataset(rng: np.random.Generator, count: int):
    X, behavior, posture, moving_flags = [], [], [], []
    for i in range(count):
        moving = i % 2 == 1
        if moving:
            block = moving_window(rng)
            behavior.append(BEHAVIORS.index("WALKING"))
            posture.append(POSTURES.index("STANDING"))
        else:
            # Half of the still windows are lying, half standing still.
            upright = (i // 2) % 2 == 1
            block = still_window(rng, upright)
            behavior.append(BEHAVIORS.index("IDLE"))
            posture.append(POSTURES.index("STANDING" if upright else "LYING"))
        X.append(feature_vector(block)[0])
        moving_flags.append(moving)
    return (np.array(X, dtype=np.float64), np.array(behavior, dtype=int),
            np.array(posture, dtype=int), np.array(moving_flags))


def main() -> int:
    rng = np.random.default_rng(20261229)
    X, y_behavior, y_posture, moving = build_dataset(rng, 400)

    # Posture model: features only.
    split = 320
    idx = rng.permutation(len(X))
    train, test = idx[:split], idx[split:]
    posture_model = RandomForestClassifier(
        n_estimators=120, max_depth=10, random_state=11, n_jobs=-1,
        class_weight="balanced_subsample")
    posture_model.fit(X[train], y_posture[train])
    posture_test = posture_model.predict_proba(X[test])
    posture_acc = float(np.mean(posture_model.predict(X[test]) == y_posture[test]))

    # Behavior inputs are features plus posture probabilities, like training.
    def behavior_inputs(features: np.ndarray, probs: np.ndarray) -> np.ndarray:
        return np.hstack([features, probs])

    all_posture = posture_model.predict_proba(X)
    train_probs = np.zeros((len(train), 3), dtype=np.float64)
    for col, cls in enumerate(posture_model.classes_):
        train_probs[:, int(cls)] = posture_test[:, col] if False else 0.0
    # In-sample posture probabilities for training windows (shape fixed).
    train_probs = posture_model.predict_proba(X[train])
    full_train_probs = np.zeros((len(train), len(POSTURES)), dtype=np.float64)
    for col, cls in enumerate(posture_model.classes_):
        full_train_probs[:, int(cls)] = train_probs[:, col]

    behavior_model = RandomForestClassifier(
        n_estimators=160, max_depth=10, random_state=7, n_jobs=-1,
        class_weight="balanced_subsample")
    behavior_model.fit(behavior_inputs(X[train], full_train_probs), y_behavior[train])

    def full_probs(raw: np.ndarray, width: int) -> np.ndarray:
        out = np.zeros((len(raw), width), dtype=np.float64)
        for col, cls in enumerate(posture_model.classes_):
            out[:, int(cls)] = raw[:, col]
        return out

    test_posture_full = full_probs(posture_test, len(POSTURES))
    pred_b = behavior_model.predict(behavior_inputs(X[test], test_posture_full))
    behavior_acc = float(np.mean(pred_b == y_behavior[test]))
    still_recall = float(np.mean(pred_b[~moving[test]] == BEHAVIORS.index("IDLE")))
    moving_recall = float(np.mean(pred_b[moving[test]] == BEHAVIORS.index("WALKING")))

    # Final models on all windows.
    posture_model.fit(X, y_posture)
    all_probs_raw = posture_model.predict_proba(X)
    all_probs = full_probs(all_probs_raw, len(POSTURES))
    behavior_model.fit(behavior_inputs(X, all_probs), y_behavior)

    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(behavior_model, OUT / "behavior_model.joblib")
    joblib.dump(posture_model, OUT / "posture_model.joblib")

    saved_at = dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")
    meta = {
        "saved_at": saved_at,
        "dummy": True,
        "dummy_kind": "still-moving",
        "note": ("DUMMY MODEL: still -> IDLE, moving -> WALKING. "
                 "For wiring RenderHub, MongoDB and the app only. "
                 "Upload a real CowCollar_v3 model with renderupload to replace it."),
        "recordings": 2,
        "windows": int(len(X)),
        "features": list(FEATURE_NAMES),
        "posture_context": True,
        "window": {
            "seconds": settings.WINDOW_SECONDS,
            "samples": int(N),
            "sample_rate_hz": int(FS),
            "step_samples": int(N // 2),
        },
        "behavior": {
            "labels": BEHAVIORS,
            "inputs": len(FEATURE_NAMES) + len(POSTURES),
            "summary": {
                "EATING": {"windows": 0, "seconds": 0},
                "RUMINATING": {"windows": 0, "seconds": 0},
                "DRINKING": {"windows": 0, "seconds": 0},
                "WALKING": {"windows": int(np.sum(moving)), "seconds": int(np.sum(moving)) * 13},
                "IDLE": {"windows": int(np.sum(~moving)), "seconds": int(np.sum(~moving)) * 13},
                "OTHER": {"windows": 0, "seconds": 0},
            },
            "scores": {
                "accuracy": round(behavior_acc, 4),
                "accuracy_smoothed": round(behavior_acc, 4),
                "macro_f1": None,
                "still_recall": round(still_recall, 4),
                "moving_recall": round(moving_recall, 4),
            },
            "trust": "dummy",
            "trust_notes": [
                "Dummy still/moving model trained on synthetic MPU data.",
                "Replace with a real CowCollar_v3 model when recordings are ready.",
            ],
            "model_file": "behavior_model.joblib",
        },
        "posture": {
            "labels": POSTURES,
            "inputs": len(FEATURE_NAMES),
            "summary": {
                "LYING": {"windows": int(np.sum(y_posture == 0)), "seconds": int(np.sum(y_posture == 0)) * 13},
                "STANDING": {"windows": int(np.sum(y_posture == 1)), "seconds": int(np.sum(y_posture == 1)) * 13},
                "UNKNOWN": {"windows": 0, "seconds": 0},
            },
            "scores": {"accuracy": round(posture_acc, 4)},
            "trust": "dummy",
            "trust_notes": ["Dummy posture model on synthetic gravity directions."],
            "model_file": "posture_model.joblib",
        },
    }
    (OUT / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Wrote dummy model to {OUT}")
    print(f"  windows        : {len(X)} (still {int(np.sum(~moving))}, moving {int(np.sum(moving))})")
    print(f"  behavior acc   : {behavior_acc:.3f}  still {still_recall:.3f}  moving {moving_recall:.3f}")
    print(f"  posture acc    : {posture_acc:.3f}")
    print("  Replace later  : run renderupload with the real CowCollar_v3 model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
