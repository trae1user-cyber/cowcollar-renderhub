"""The bundled dummy model: still -> IDLE, moving -> WALKING.

These tests read RenderHub/models (the repo snapshot). A real v3 model also
passes the load test; the prediction test only runs while the dummy is there.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app import settings
from app.main import validate_meta
from app.predictor import Predictor
from app.smoothing import Smoother
from tools.train_dummy import moving_window, still_window

MODELS = Path(__file__).resolve().parents[1] / "models"


def test_bundled_model_is_valid():
    meta = json.loads((MODELS / "model_meta.json").read_text(encoding="utf-8"))
    assert validate_meta((MODELS / "model_meta.json").read_bytes()) == ""
    predictor = Predictor(MODELS)
    predictor.reload()
    assert predictor.ready, predictor.error
    assert predictor.meta.get("window", {}).get("samples") == settings.WINDOW_SAMPLES
    assert predictor.meta.get("behavior", {}).get("labels") == list(settings.BEHAVIORS)
    assert "dummy" in predictor.info()


def test_dummy_still_and_moving_labels():
    predictor = Predictor(MODELS)
    predictor.reload()
    if not predictor.meta.get("dummy"):
        return  # a real model is bundled; nothing dummy to check
    rng = np.random.default_rng(7)
    smoother = Smoother()
    for _ in range(6):
        decision = predictor.predict(still_window(rng, upright=False))
        assert decision.behavior == "IDLE", decision.behavior
        smoothed = smoother.update(decision)
    assert smoothed.behavior == "IDLE"
    assert smoothed.posture == "LYING"
    for _ in range(6):
        decision = predictor.predict(moving_window(rng))
        assert decision.behavior == "WALKING", decision.behavior
        smoothed = smoother.update(decision)
    assert smoothed.behavior == "WALKING"
    assert smoothed.posture == "STANDING"
    assert predictor.info().get("dummy") is True
