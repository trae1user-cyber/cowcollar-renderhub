"""Loading the trained behavior+posture models and asking them about one window.

The posture model is asked first. Its probabilities are then appended to the
window features before the behavior model sees them, exactly as during training
(see `train.py`). The expected input width is checked on load, so an old model
file is reported instead of being silently mis-fed.

Nothing here smooths or gates: one window in, one honest opinion out. Smoothing
across windows lives in `smoothing.py`, so training can score the very same rule.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from . import settings
from .features import FEATURE_NAMES, feature_vector


class ModelMissing(RuntimeError):
    pass


class ModelMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class Decision:
    behavior: str
    behavior_confidence: float
    behavior_probabilities: dict[str, float]
    posture: str
    posture_confidence: float
    posture_probabilities: dict[str, float]
    # backward-compat
    label: str
    confidence: float
    probabilities: dict[str, float]


class Predictor:
    def __init__(self, models_dir: Path | str | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir else settings.MODELS_DIR
        self.meta_path = self.models_dir / "model_meta.json"
        self.behavior_path = self.models_dir / "behavior_model.joblib"
        self.posture_path = self.models_dir / "posture_model.joblib"
        self.meta: dict = {}
        self.behavior_model = None
        self.posture_model = None
        self.error = ""
        self.loaded_at: float | None = None
        self._mtime: tuple[float, float, float] | None = None

    def _current_mtime(self) -> tuple[float, float, float] | None:
        try:
            return (self.meta_path.stat().st_mtime,
                    self.behavior_path.stat().st_mtime,
                    self.posture_path.stat().st_mtime)
        except OSError:
            return None

    def changed(self) -> bool:
        return self._current_mtime() != self._mtime

    def reload(self) -> bool:
        mt = self._current_mtime()
        if mt == self._mtime and self.behavior_model is not None and self.posture_model is not None:
            return False
        self._mtime = mt
        self.meta = {}
        self.behavior_model = None
        self.posture_model = None
        self.error = ""
        self.loaded_at = None
        try:
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.error = "No trained model found yet. Record data and run Train Model.bat."
            return True
        except Exception as exc:  # noqa: BLE001
            self.error = f"Could not read model metadata: {exc}"
            return True

        try:
            features = self.meta.get("features")
            if list(features) != list(FEATURE_NAMES):
                raise ModelMismatch("Model feature list does not match this code version. "
                                    "Retrain the model.")
            win = self.meta.get("window", {})
            if int(win.get("samples", -1)) != int(settings.WINDOW_SAMPLES):
                raise ModelMismatch("Model window size does not match settings. "
                                    "Retrain the model.")
            if bool(self.meta.get("posture_context")) != bool(settings.USE_POSTURE_CONTEXT):
                raise ModelMismatch("Model posture context does not match this code version. "
                                    "Retrain the model.")
            b_labels = tuple(self.meta.get("behavior", {}).get("labels", []))
            p_labels = tuple(self.meta.get("posture", {}).get("labels", []))
            if b_labels != tuple(settings.BEHAVIORS):
                raise ModelMismatch("Behavior labels mismatch. Retrain the model.")
            if p_labels != tuple(settings.POSTURES):
                raise ModelMismatch("Posture labels mismatch. Retrain the model.")
            expected_inputs = len(FEATURE_NAMES) + (
                len(settings.POSTURES) if settings.USE_POSTURE_CONTEXT else 0)
            if int(self.meta.get("behavior", {}).get("inputs", -1)) != expected_inputs:
                raise ModelMismatch("Behavior model input width mismatch. Retrain the model.")
            self.behavior_model = joblib.load(self.behavior_path)
            self.posture_model = joblib.load(self.posture_path)
            width = int(getattr(self.behavior_model, "n_features_in_", expected_inputs))
            if width != expected_inputs:
                raise ModelMismatch("Behavior model file does not match its metadata. "
                                    "Retrain the model.")
            self.loaded_at = mt[0] if mt else None
            self.error = ""
        except Exception as exc:  # noqa: BLE001
            self.behavior_model = None
            self.posture_model = None
            self.error = str(exc)
        return True

    @property
    def ready(self) -> bool:
        return self.behavior_model is not None and self.posture_model is not None and not self.error

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(settings.BEHAVIORS)

    @property
    def behaviors(self) -> tuple[str, ...]:
        return tuple(settings.BEHAVIORS)

    @property
    def postures(self) -> tuple[str, ...]:
        return tuple(settings.POSTURES)

    @staticmethod
    def _probabilities(model, width: int, X: np.ndarray) -> np.ndarray:
        """Model probabilities in the app's fixed label order, rows summing to 1."""
        raw = model.predict_proba(X)
        out = np.zeros((X.shape[0], width), dtype=np.float64)
        for column, cls in enumerate(getattr(model, "classes_", [])):
            index = int(cls)
            if 0 <= index < width:
                out[:, index] = raw[:, column]
        totals = out.sum(axis=1, keepdims=True)
        totals[totals <= 0] = 1.0
        return out / totals

    def predict(self, block: np.ndarray) -> Decision:
        if not self.ready:
            raise ModelMissing(self.error or "Model not ready.")
        X = feature_vector(block)
        posture_probabilities = self._probabilities(
            self.posture_model, len(settings.POSTURES), X)
        behavior_inputs = (np.hstack([X, posture_probabilities])
                           if settings.USE_POSTURE_CONTEXT else X)
        behavior_probabilities = self._probabilities(
            self.behavior_model, len(settings.BEHAVIORS), behavior_inputs)

        behavior_index = int(np.argmax(behavior_probabilities[0]))
        posture_index = int(np.argmax(posture_probabilities[0]))
        behavior = settings.BEHAVIORS[behavior_index]
        posture = settings.POSTURES[posture_index]
        bconf = float(behavior_probabilities[0, behavior_index])
        pconf = float(posture_probabilities[0, posture_index])
        behavior_map = {label: float(value) for label, value
                        in zip(settings.BEHAVIORS, behavior_probabilities[0])}
        posture_map = {label: float(value) for label, value
                       in zip(settings.POSTURES, posture_probabilities[0])}

        return Decision(
            behavior=behavior,
            behavior_confidence=bconf,
            behavior_probabilities=behavior_map,
            posture=posture,
            posture_confidence=pconf,
            posture_probabilities=posture_map,
            label=behavior,
            confidence=bconf,
            probabilities=behavior_map,
        )

    def info(self) -> dict:
        if not self.meta:
            try:
                self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.meta = {}
        b = self.meta.get("behavior", {})
        p = self.meta.get("posture", {})
        scores = b.get("scores") or {}
        return {
            "ready": self.ready,
            "error": self.error,
            "trained_at": self.meta.get("saved_at"),
            "accuracy": scores.get("accuracy"),
            "accuracy_smoothed": scores.get("accuracy_smoothed"),
            "macro_f1": scores.get("macro_f1"),
            "behavior_accuracy": scores.get("accuracy"),
            "posture_accuracy": (p.get("scores") or {}).get("accuracy"),
            "trust": b.get("trust"),
            "behavior_trust": b.get("trust"),
            "posture_trust": p.get("trust"),
            "labels": list(settings.BEHAVIORS),
            "behaviors": list(settings.BEHAVIORS),
            "postures": list(settings.POSTURES),
            "window_seconds": settings.WINDOW_SECONDS,
            "recording_count": self.meta.get("recordings"),
            "dummy": bool(self.meta.get("dummy")),
            "dummy_kind": self.meta.get("dummy_kind"),
            "note": self.meta.get("note"),
            "file": self.behavior_path.name,
        }
