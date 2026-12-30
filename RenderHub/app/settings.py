"""Settings for the RenderHub service (the part that runs on Render).

Values come from Render environment variables, or from RenderHub/.env when the
service is started on the laptop for a local test. The model constants MUST
match CowCollar_v3, because the same feature code and the same smoothing code
run here.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
#: Model snapshot kept in the repo. Used only as a fallback when MongoDB has no
#: uploaded model yet. `renderupload` refreshes this folder too.
BUNDLED_MODELS_DIR = ROOT / "models"


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key:
            continue
        values[key] = value.strip().strip('"').strip("'")
    return values


_DOTENV = _read_dotenv(ROOT / ".env")


def get(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or value == "":
        value = _DOTENV.get(name)
    return default if value is None or value == "" else value


# -- where the service writes runtime files ----------------------------------
# Render gives a writable temporary folder. Models uploaded by `renderupload`
# are copied here from MongoDB at start, so a restart on Render keeps them.
RUNTIME_DIR = Path(get("RUNTIME_DIR", str(Path(tempfile.gettempdir()) / "cowcollar_renderhub")))
MODELS_DIR = RUNTIME_DIR / "models"
MODEL_FILES = ("behavior_model.joblib", "posture_model.joblib", "model_meta.json")

# -- storage ------------------------------------------------------------------
#: MongoDB Atlas connection string. Empty = in-memory storage (local demo only).
MONGODB_URI = get("MONGODB_URI", "").strip()
MONGODB_DB = get("MONGODB_DB", "cowcollar").strip()

# -- access -------------------------------------------------------------------
#: Shared secret. Every POST (samples, model upload) must send it in X-API-Key.
#: Empty = no check (local test only).
API_KEY = get("API_KEY", "").strip()
#: Collar devices (POST /api/samples) use this key. Empty = use API_KEY.
DEVICE_API_KEY = get("DEVICE_API_KEY", "").strip()
#: Model upload and reload (admin) use this key. Empty = use API_KEY.
ADMIN_API_KEY = get("ADMIN_API_KEY", "").strip()
#: Phone app GET endpoints use this key in X-API-Key (or ?key=).
#: Empty = phone endpoints are open (the current setup; the app sends no key).
APP_API_KEY = get("APP_API_KEY", "").strip()

# -- push notifications (Android app) ----------------------------------------
#: Firebase service account JSON, plain or base64. Empty = push is skipped;
#: alerts still open and show in the app on its next refresh.
FCM_SERVICE_ACCOUNT_JSON = get("FCM_SERVICE_ACCOUNT_JSON", "").strip()

# -- identity -----------------------------------------------------------------
COW_ID = get("COW_ID", "cow-001").strip()
DEVICE_ID = get("DEVICE_ID", "collar-01").strip()

# -- the behaviours (same as CowCollar_v3) -----------------------------------
BEHAVIORS = ("EATING", "RUMINATING", "DRINKING", "WALKING", "IDLE", "OTHER")
POSTURES = ("LYING", "STANDING", "UNKNOWN")

# -- one decision window (same as CowCollar_v3) ------------------------------
SAMPLE_RATE_HZ = int(get("SAMPLE_RATE_HZ", "25"))
WINDOW_SECONDS = 13
WINDOW_SAMPLES = SAMPLE_RATE_HZ * WINDOW_SECONDS
USE_POSTURE_CONTEXT = True
#: Rolling window: after this many new samples, predict again on the active
#: window. 25 = once per second at 25 Hz. A 2 s collar batch (50 samples)
#: makes one decision per batch.
PREDICT_EVERY_SAMPLES = int(get("PREDICT_EVERY_SAMPLES", "25"))
#: A collar with no new samples for this many seconds is shown as OFFLINE.
DEVICE_OFFLINE_SECONDS = float(get("DEVICE_OFFLINE_SECONDS", "30"))

# -- gravity / movement split (must match training) --------------------------
GRAVITY_ALPHA = 0.04
GRAVITY_TRUST_SCALE = 0.6

# -- smoothing (must match CowCollar_v3 settings) ----------------------------
SMOOTH_VOTES = int(get("SMOOTH_VOTES", "5"))
SMOOTH_SWITCH_VOTES = int(get("SMOOTH_SWITCH_VOTES", "2"))
MIN_BEHAVIOR_CONFIDENCE = float(get("MIN_BEHAVIOR_CONFIDENCE", "0.45"))
MIN_POSTURE_CONFIDENCE = float(get("MIN_POSTURE_CONFIDENCE", "0.55"))

# -- holes in the stream ------------------------------------------------------
MAX_SAMPLE_GAP_S = 0.25

# -- health signals (same rules as CowCollar_v4) -----------------------------
BASELINE_LOOKBACK_DAYS = 21
CONTAMINATION_MAD_K = 2.5
MIN_ABSOLUTE_SPREAD = 0.03
MIN_CLEAN_DAYS = 7
RECENT_WEIGHT = 0.5

HEAT_ACTIVITY_INDEX = 140.0
HEAT_RUMINATION_INDEX = 85.0
HEAT_MIN_HOURS = 4
HEAT_CONFIRM_HOURS = 2
CYCLE_MIN_DAYS = 18

ILLNESS_ACTIVITY_INDEX = 65.0
ILLNESS_RUMINATION_INDEX = 70.0
ILLNESS_MIN_HOURS = 6

OFFLINE_HOURS = 2.0
OFFLINE_MIN_HISTORY = 50

NORMAL_LOW = 90.0
NORMAL_HIGH = 110.0
HYSTERESIS_HOURS = 2

MIN_DECISIONS_PER_HOUR = 40

# -- baseline-change alert (3-hour block vs past clean days) -----------------
#: Eating or rumination index below this in a finished 3-hour block is "low".
BASELINE_ALERT_LOW_INDEX = float(get("BASELINE_ALERT_LOW_INDEX", "65"))
#: This many finished blocks in a row must be low before the alert opens.
BASELINE_ALERT_BLOCKS = int(get("BASELINE_ALERT_BLOCKS", "2"))

# -- local time (days and 3-hour blocks) --------------------------------------
#: India Standard Time (+05:30). Change with LOCAL_UTC_OFFSET_MINUTES on Render.
LOCAL_UTC_OFFSET_MINUTES = int(get("LOCAL_UTC_OFFSET_MINUTES", "330"))

# -- 3-hour baseline comparison -----------------------------------------------
#: A 3-hour block needs at least this many decisions to be used in a baseline.
MIN_BLOCK_DECISIONS = int(get("MIN_BLOCK_DECISIONS", "100"))
#: Days with the same clock block needed before that block is "ready".
MIN_BLOCK_DAYS = int(get("MIN_BLOCK_DAYS", "3"))
#: Days shown as lines in the eye-sight day profile chart.
PROFILE_DAYS = int(get("PROFILE_DAYS", "7"))

# -- data management in MongoDB -----------------------------------------------
#: Raw window decisions older than this are removed by a MongoDB TTL index.
#: Daily and 3-hour summaries are small and stay forever.
DATA_RETENTION_DAYS = int(get("DATA_RETENTION_DAYS", "180"))
ALERT_RETENTION_DAYS = int(get("ALERT_RETENTION_DAYS", "365"))
DEVICE_RETENTION_DAYS = int(get("DEVICE_RETENTION_DAYS", "400"))

#: True when a window the collar sent in a gap-free batch can be trusted even
#: when this server was asleep in between requests. Kept for documentation.
