"""Turning one window of movement into numbers a tree can split on.

This version separates **gravity/posture** from **dynamic motion** and adds
rhythm features so the model relies on more than a few axis statistics:

* **gravity/inclination** -- low-pass accel approximates gravity; pitch/roll and
  gravity axis ratios distinguish lying vs standing.
* **dynamic motion** -- accel minus gravity, jerk, SMA, gyro energy: locomotion
  and active behaviour.
* **rhythm/spectral** -- dominant frequency, band power, spectral entropy,
  autocorrelation peak: chewing/rumination/walking periodicity.
* **per-axis stats** -- robust summaries for all 6 channels.

Every feature is computed from one contiguous window. No label, no future data.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from . import settings

AXES = ("ax", "ay", "az", "gx", "gy", "gz")


def _safe(name: str, value: float) -> float:
    value = float(value)
    return 0.0 if not np.isfinite(value) else value


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        return np.array([0.0, 0.0, 1.0])
    return vector / norm


def _gravity_split(acc: np.ndarray, gyr: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Separate gravity from movement with a complementary filter.

    The gyro says how the collar turned; the accelerometer says which way is
    down. Neither is trusted alone: integrating the gyro drifts, and the
    accelerometer cannot tell gravity from the cow's own movement. Blending them
    keeps "down" steady through a head turn -- which is exactly the motion that
    used to look like a change of posture.

    Returns (gravity estimate in g, dynamic movement = accel - gravity).
    """
    n = acc.shape[0]
    dt = 1.0 / max(float(fs), 1e-6)
    estimate = _unit(acc[0])
    grav = np.empty_like(acc)

    for index in range(n):
        # predict: turn the estimate by this sample's rotation (small angle)
        omega = np.deg2rad(np.clip(gyr[index], -500.0, 500.0)) * dt
        estimate = _unit(estimate + np.cross(omega, estimate))

        # correct: believe the accelerometer in proportion to how still it looks
        speed = float(np.linalg.norm(acc[index]))
        trust = 1.0 - min(1.0, abs(speed - 1.0) / settings.GRAVITY_TRUST_SCALE)
        if trust > 0.0:
            estimate = _unit(estimate + settings.GRAVITY_ALPHA * trust
                             * (_unit(acc[index]) - estimate))
        grav[index] = estimate

    return grav, acc - grav


def _axis_stats(prefix: str, axis: np.ndarray, out: "OrderedDict[str, float]") -> None:
    out[f"{prefix}_mean"] = _safe(prefix, np.mean(axis))
    out[f"{prefix}_std"] = _safe(prefix, np.std(axis))
    out[f"{prefix}_min"] = _safe(prefix, np.min(axis))
    out[f"{prefix}_max"] = _safe(prefix, np.max(axis))
    out[f"{prefix}_median"] = _safe(prefix, np.median(axis))
    out[f"{prefix}_q25"] = _safe(prefix, np.percentile(axis, 25))
    out[f"{prefix}_q75"] = _safe(prefix, np.percentile(axis, 75))
    out[f"{prefix}_rms"] = _safe(prefix, np.sqrt(np.mean(axis * axis)))
    mad = float(np.mean(np.abs(axis - np.mean(axis))))
    out[f"{prefix}_mad"] = _safe(prefix, mad)
    # energy/jerk
    out[f"{prefix}_energy"] = _safe(prefix, np.mean(axis * axis))
    diff = np.diff(axis)
    out[f"{prefix}_jerk"] = _safe(prefix, np.mean(np.abs(diff)) if len(diff) else 0.0)


def _dominant_and_entropy(values: np.ndarray, fs: float) -> tuple[float, float]:
    centered = values - np.mean(values)
    if len(centered) < 8:
        return 0.0, 0.0
    spectrum = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / fs)
    if len(spectrum) <= 1:
        return 0.0, 0.0
    spectrum = spectrum[1:]
    freqs = freqs[1:]
    total = float(np.sum(spectrum))
    if total <= 1e-12:
        return 0.0, 0.0
    peak = int(np.argmax(spectrum))
    dom = float(freqs[peak])
    p = spectrum / total
    ent = float(-np.sum(p * np.log2(p + 1e-12)) / np.log2(len(p)))
    return dom, ent


def _band_ratios(prefix: str, values: np.ndarray, fs: float,
                 out: "OrderedDict[str, float]") -> None:
    centered = values - np.mean(values)
    if len(centered) < 8:
        for name in ("0_2-1", "1-3", "3-6", "6-12"):
            out[f"{prefix}_band_{name}"] = 0.0
        out[f"{prefix}_dominant_hz"] = 0.0
        out[f"{prefix}_spec_entropy"] = 0.0
        return
    spectrum = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / fs)
    total = float(np.sum(spectrum[1:]))
    if total <= 1e-12:
        total = 1.0
    bands = {
        "0_2-1": (0.2, 1.0),
        "1-3": (1.0, 3.0),
        "3-6": (3.0, 6.0),
        "6-12": (6.0, min(12.5, fs / 2.0)),
    }
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        out[f"{prefix}_band_{name}"] = _safe(prefix, float(np.sum(spectrum[mask])) / total)
    dom, ent = _dominant_and_entropy(values, fs)
    out[f"{prefix}_dominant_hz"] = _safe(prefix, dom)
    out[f"{prefix}_spec_entropy"] = _safe(prefix, ent)


def _autocorr_features(prefix: str, values: np.ndarray, fs: float,
                       out: "OrderedDict[str, float]") -> None:
    x = values - np.mean(values)
    var = float(np.dot(x, x))
    if var <= 1e-12 or len(x) < 8:
        out[f"{prefix}_ac_peak"] = 0.0
        out[f"{prefix}_ac_lag_s"] = 0.0
        return
    # autocorrelation via fft
    n = len(x)
    fft = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(fft * np.conj(fft))[:n]
    ac = ac / var
    # search lags corresponding to ~0.3s..2.5s (chewing/walking range)
    lo = max(1, int(fs * 0.3))
    hi = min(n - 1, int(fs * 2.5))
    if hi <= lo:
        out[f"{prefix}_ac_peak"] = 0.0
        out[f"{prefix}_ac_lag_s"] = 0.0
        return
    seg = ac[lo:hi + 1]
    idx = int(np.argmax(seg))
    out[f"{prefix}_ac_peak"] = _safe(prefix, float(seg[idx]))
    out[f"{prefix}_ac_lag_s"] = _safe(prefix, float((lo + idx) / fs))


def feature_map(block: np.ndarray, sample_rate_hz: float = settings.SAMPLE_RATE_HZ) -> "OrderedDict[str, float]":
    """Compute the feature table for a (samples, 6) window."""
    b = np.asarray(block, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 6:
        raise ValueError(f"window must be (n, 6), got {b.shape!r}")
    if b.shape[0] < 8:
        raise ValueError("window is too short to summarise")

    ax, ay, az, gx, gy, gz = (b[:, i] for i in range(6))
    acc = b[:, 0:3]
    gyr = b[:, 3:6]

    grav, dyn = _gravity_split(acc, gyr, sample_rate_hz)
    dax, day, daz = dyn[:, 0], dyn[:, 1], dyn[:, 2]
    acc_mag = np.linalg.norm(acc, axis=1)
    dyn_mag = np.linalg.norm(dyn, axis=1)
    gyr_mag = np.linalg.norm(gyr, axis=1)
    grav_mag = np.linalg.norm(grav, axis=1)

    out: "OrderedDict[str, float]" = OrderedDict()

    # Raw axis stats
    for name, axis in zip(AXES, (ax, ay, az, gx, gy, gz)):
        _axis_stats(name, axis, out)

    # Gravity/posture features
    for name, axis in zip(("grav_ax", "grav_ay", "grav_az"), (grav[:, 0], grav[:, 1], grav[:, 2])):
        _axis_stats(name, axis, out)
    out["grav_mag_mean"] = _safe("grav_mag", np.mean(grav_mag))
    out["grav_mag_std"] = _safe("grav_mag", np.std(grav_mag))
    # inclination: angle between gravity vector and up (0,0,1) in sensor frame
    gnorm = np.maximum(grav_mag, 1e-6)
    cos_inc = np.clip(grav[:, 2] / gnorm, -1.0, 1.0)
    inc = np.degrees(np.arccos(cos_inc))
    out["inclination_mean"] = _safe("incl", np.mean(inc))
    out["inclination_std"] = _safe("incl", np.std(inc))
    # pitch/roll from mean gravity
    mgx, mgy, mgz = np.mean(grav, axis=0)
    out["pitch_mean"] = _safe("pitch", np.degrees(np.arctan2(-mgx, np.sqrt(mgy * mgy + mgz * mgz))))
    out["roll_mean"] = _safe("roll", np.degrees(np.arctan2(mgy, mgz)))

    # How well the gyro/accelerometer blend agreed, and how fast "down" moved.
    # A cow that turns its head while ruminating moves gravity briefly; these two
    # features let the model see a turn as motion, not as a new posture.
    acc_unit = acc / np.maximum(acc_mag, 1e-6)[:, None]
    grav_unit = grav / np.maximum(grav_mag, 1e-6)[:, None]
    agreement = np.sum(acc_unit * grav_unit, axis=1)
    out["grav_agreement_mean"] = _safe("agree", np.mean(agreement))
    out["grav_agreement_std"] = _safe("agree", np.std(agreement))
    tilt_rate = np.abs(np.diff(inc)) * sample_rate_hz
    out["tilt_rate_mean"] = _safe("tilt", np.mean(tilt_rate) if tilt_rate.size else 0.0)
    out["tilt_rate_max"] = _safe("tilt", np.max(tilt_rate) if tilt_rate.size else 0.0)

    # Movement relative to gravity: "how much is this cow doing" independent of
    # which axis happens to point down with this collar's fit.
    grav_scale = max(float(np.mean(grav_mag)), 1e-6)
    out["dyn_to_grav_ratio"] = _safe("ratio", float(np.sqrt(np.mean(dyn_mag * dyn_mag))) / grav_scale)
    out["acc_mag_dev_mean"] = _safe("dev", float(np.mean(np.abs(acc_mag - 1.0))))

    # Dynamic motion features
    for name, axis in zip(("dyn_ax", "dyn_ay", "dyn_az"), (dax, day, daz)):
        _axis_stats(name, axis, out)
    _axis_stats("acc_mag", acc_mag, out)
    _axis_stats("dyn_mag", dyn_mag, out)
    _axis_stats("gyr_mag", gyr_mag, out)

    # SMA / motion intensity
    out["sma"] = _safe("sma", np.mean(np.abs(acc[:, 0]) + np.abs(acc[:, 1]) + np.abs(acc[:, 2])))
    out["dyn_sma"] = _safe("dyn_sma", np.mean(np.abs(dyn[:, 0]) + np.abs(dyn[:, 1]) + np.abs(dyn[:, 2])))

    # Correlations
    for a_name, a in [("ax", ax), ("ay", ay), ("az", az), ("gx", gx), ("gy", gy), ("gz", gz)]:
        for b_name, bv in [("ax", ax), ("ay", ay), ("az", az), ("gx", gx), ("gy", gy), ("gz", gz)]:
            if a_name >= b_name:
                continue
            if np.std(a) < 1e-12 or np.std(bv) < 1e-12:
                corr = 0.0
            else:
                corr = float(np.corrcoef(a, bv)[0, 1])
            out[f"corr_{a_name}_{b_name}"] = _safe("corr", corr)

    # Spectral/rhythm features on dynamic/gravity-relevant signals
    for name, sig in [("dyn_mag", dyn_mag), ("acc_mag", acc_mag), ("gyr_mag", gyr_mag), ("dyn_ax", dax), ("dyn_ay", day), ("dyn_az", daz)]:
        _band_ratios(name, sig, sample_rate_hz, out)
        _autocorr_features(name, sig, sample_rate_hz, out)

    return out


def feature_vector(block: np.ndarray, sample_rate_hz: float = settings.SAMPLE_RATE_HZ) -> np.ndarray:
    return np.array(list(feature_map(block, sample_rate_hz).values()), dtype=np.float64).reshape(1, -1)


FEATURE_NAMES = list(feature_map(np.zeros((settings.WINDOW_SAMPLES, 6), dtype=np.float64)).keys())
