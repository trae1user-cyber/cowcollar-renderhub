# RenderHub

The cloud half of the cow collar. It runs on Render and does five jobs:

1. Receives collar samples over HTTPS (`POST /api/samples`).
2. Keeps a rolling 325-sample window (13 s at 25 Hz) per collar and makes a new decision on each 2 s batch.
3. Saves each decision in MongoDB Atlas.
4. Computes baseline, heat, illness, collar-offline and baseline-change alerts from the stored data.
5. Serves a phone page (installable web app) that looks like a smart-band app.

`v2` (recorder) and `v3` (training) stay on the PC. Only the trained model is
sent here, with the `renderupload` shortcut.

## Folders

```
RenderHub/
  app/           FastAPI service (features, smoothing, model, windows, store, insights)
  web/           phone page: index.html, app.js, style.css, manifest, sw.js, icon
  models/        current model snapshot (refreshed by renderupload)
  tools/
    upload_model.py   what renderupload runs
    simulate.py       replay a v2 recording to test the chain
  renderupload.bat / renderupload.sh
  render.yaml    Render Blueprint
  requirements.txt
  .env.example
```

## 1. MongoDB Atlas

1. Create a free M0 cluster (for example AWS Singapore).
2. Database Access: create a user with a strong password.
3. Network Access: allow `0.0.0.0/0` (Render free has no fixed IP). The API
   key and database password protect the data.
4. Copy the connection string (`mongodb+srv://user:pass@.../cowcollar`).

## 2. Deploy to Render

1. Push this project to GitHub (private repo is fine).
2. Render: **New > Blueprint**, pick the repo, set Blueprint path
   `RenderHub/render.yaml`.
3. Fill the two secret variables when Render asks:
   - `MONGODB_URI` = your Atlas connection string
   - `API_KEY` = any long random string (the collar and renderupload send it)
4. Deploy. Open `https://<your-service>.onrender.com/api/health`:
   it must show `"ok": true`, `"storage": "mongodb"`, `"model_ready": true`.
   The repo snapshot in `RenderHub/models/` is used until the first upload.

Manual service without Blueprint: New > Web Service, root directory `RenderHub`,
build `pip install -r requirements.txt`, start
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`.

## Dummy model for demo wiring

`RenderHub/models/` currently holds a dummy model (still -> IDLE, moving ->
WALKING). It is trained on synthetic MPU data by `python tools/train_dummy.py`
and lives only in RenderHub; CowCollar_v2 and CowCollar_v3 are not changed. The
`/api/health` output shows `"model": {"dummy": true, ...}` and the Android app
shows "Dummy still/moving (demo)" on the Device tab.

The first real `renderupload` replaces all three files, stores them in MongoDB
GridFS, reloads the server at once and removes the dummy marker. No code change
is needed.

## 3. Upload the current model: `renderupload`

1. Copy `RenderHub/.env.example` to `RenderHub/.env` and fill:
   ```
   RENDER_URL=https://<your-service>.onrender.com
   API_KEY=<same key as on Render>
   ```
2. Copy `behavior_model.joblib`, `posture_model.joblib` and `model_meta.json`
   into `RenderHub/models`. RenderHub is self-contained and reads no other
   project folder.
3. Run `renderupload.bat` (double-click, or type it in a terminal inside
   `RenderHub`). On macOS/Linux: `sh renderupload.sh`. Use `--src FOLDER` to
   take the files from another folder.

What it does: takes the three files from `RenderHub/models`, then POSTs them
to `/api/model/upload`. The server checks the metadata, stores the files in
MongoDB GridFS, reloads the model at once, and prints the new accuracy.
No redeploy and no restart. A restart later loads the same model from MongoDB.

If the free service was asleep, the first request can time out. Open the URL in
a browser, wait ~30 s, then run `renderupload` again.

## 4. Send collar data

The collar must POST sample batches to:

```
POST https://<your-service>.onrender.com/api/samples
X-API-Key: <API_KEY>
X-Cow-Id: cow-001
X-Device-Id: collar-01
X-Firmware: collar-cloud-1      (optional, Device tab)
X-Rssi: -61                     (optional, Wi-Fi dBm)
X-Battery-Mv: 4012              (optional, battery mV)
Content-Type: text/csv

811,1705419186,0.8604,0.2205,0.2612,0.21,-3.83,-6.06,48.54
812,1705459186,0.9639,0.2844,0.4199,-0.20,-4.12,2.50,48.57
```

Same line the collar prints over TCP: `seq,t_us,ax,ay,az,gx,gy,gz,temp`.
JSON is accepted too:
`{"cow_id":"cow-001","samples":[[seq,t_us,ax,ay,az,gx,gy,gz,temp], ...]}`.

`firmware/CowCollar_Cloud` does this. It uses NTP UTC time, logs samples to its
own flash, and POSTs them to `/api/samples` every 3 s over HTTPS with the API
key. If Render is asleep or the network is down, it keeps the files and retries
(60 s timeout for a cold start). See `firmware/README.md`.
`firmware/CowCollar_Batch` is the low-power variant that uploads only when
flash is nearly full; `firmware/CowCollar_WiFi` is still the TCP server on port
5000 for recording with v2 at home.

When `t_us` is real UTC time in microseconds (the cloud sketch uses NTP), the
server stamps each decision with that time, so a batch that arrives hours after
it was recorded is saved at its real hour in MongoDB. Firmware, Wi-Fi signal and
battery from the headers above appear on the Android app Device tab.

Note: while the collar only logs on flash, it sends nothing for up to ~20
minutes. The phone shows the collar as offline during that time, and the
collar-offline alert (2 h) may open if the gap is longer.

Test without the collar (local server first):

```
cd RenderHub
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
python tools/simulate.py ../CowCollar_v2/data/RUMINATING/a10_RUMINATING.csv --speed 0
```

## 5. Phone app

Open `https://<your-service>.onrender.com` on the phone:

- Android Chrome: menu > **Add to Home screen / Install app**.
- iPhone Safari: Share > **Add to Home Screen**.

It then opens full screen like an app. Four tabs: **Today** (current behaviour
ring, today's time per behaviour, health signals), **Timeline** (24 h strip and
recent decisions), **Alerts**, **Device** (collar link, sample rate, model info).

## Android app

Native app in `CowCollarAndroid/` (Kotlin + Compose). Install the APK from
`CowCollarAndroid/app/build/outputs/apk/debug/app-debug.apk`. The Render URL
is fixed inside the APK; there is no setup screen. See `CowCollarAndroid/README.md`.

## Day-wise graphs and 3-hour baseline comparison

All comparison work is done on Render and read by the app from `/api/compare`:

- **Day-wise activity**: walking share for each local day, with the cow's
  normal day as a dashed line.
- **Day-wise behaviours**: 100% stacked bars (EATING, RUMINATING, IDLE, WALKING,
  DRINKING, OTHER) for each local day.
- **Today vs earlier days**: 8 lines of 3-hours (today bold, earlier days faint)
  plus the dashed normal line.
- **3-hour baseline check**: each 3-hour block of today is compared with the
  same clock block on this cow's clean days (last 21 days). `100` = normal.
  Alerts still use the hourly rules; the 3-hour view is for faster checking.

Days and blocks use farm local time (`LOCAL_UTC_OFFSET_MINUTES`, default
`330` = India +05:30). Change that value on Render if the farm is elsewhere.

## Baseline-change alerts

Besides the heat, illness and collar-offline rules, RenderHub opens a
`baseline` alert when eating or rumination is below 65% of normal in 2 finished
3-hour blocks in a row. Normal means the same clock block on this cow's clean
days. The alert needs the daily baseline (7 clean days) and block baselines
(3 days per block). It closes when the latest finished block is back to normal
(90% or more). Change `BASELINE_ALERT_LOW_INDEX` and `BASELINE_ALERT_BLOCKS` on
Render if needed.

Open alerts go to the phone in two ways:
- Firebase push (FCM) to registered devices when `FCM_SERVICE_ACCOUNT_JSON` is
  set on Render. `/api/push/status` shows `configured`, device count and alert
  types.
- The Android app also shows a phone notification for each new open alert it
  sees on `/api/state`. This works without Firebase while the app is running.

## Keep the Render service awake

Free Render sleeps after ~15 minutes without traffic, and the first request
then takes 30-60 s. `.github/workflows/keepalive.yml` in the repo root pings
`/api/health` every 10 minutes with GitHub Actions, so the service stays warm.
Run it once by hand from the GitHub **Actions** tab (workflow **Keep RenderHub
awake** > Run workflow) to check it works.

Notes:
- GitHub pauses scheduled workflows after 60 days without repo activity. Push a
  commit or use another uptime ping if the service sleeps again.
- One always-on free service uses about 744 of the 750 free instance hours per
  month. Check other free services in the same workspace.
- The Android app retries once and waits up to 60 s on each request, so a cold
  start still loads.

## Data management in MongoDB

Database `cowcollar` has these collections:

| Collection | Content | Kept |
|---|---|---|
| `decisions` | raw 13 s window decisions | 180 days (TTL index on `expire_at`) |
| `daily` | per local day counts per behaviour/posture | forever |
| `blocks` | per local day and 3-hour block counts | forever |
| `alerts` | heat, illness, offline alerts | 365 days (TTL) |
| `devices` | collar health: battery, Wi-Fi signal, status, last_seen | latest copy per collar |
| `cows` | cow profiles: name, breed, age, device_id | forever |
| `push_tokens` | phone push tokens | 400 days without refresh (TTL) |
| `models.files/chunks` | uploaded model files (GridFS) | latest copy |
| `_meta` | summary schema version | forever |

Indexes are created on start: `decisions (cow_id, at)`, `(cow_id, local_day)`,
`(cow_id, behavior)`, `daily (cow_id, date)`, `blocks (cow_id, date, block)`,
alerts and devices indexes. On first start after this update, old decisions are
tagged with `local_day`/`local_block` and the derived `daily` and `blocks`
collections are rebuilt once. Change retention with `DATA_RETENTION_DAYS`,
`ALERT_RETENTION_DAYS`, `DEVICE_RETENTION_DAYS` on Render. `/api/health` has a
`data` block with document counts.

## API

| Method | Path | Use |
|---|---|---|
| POST | `/api/samples` | collar sends samples (needs `X-API-Key`) |
| POST | `/api/model/upload?file=...` | renderupload sends a model file (needs `X-API-Key`) |
| POST | `/api/model/reload` | reload model from disk/MongoDB (needs `X-API-Key`) |
| GET | `/api/state` | current behaviour, today counts, device state |
| GET | `/api/decisions?hours=24&limit=50` | decision history |
| GET | `/api/timeline?hours=24` | one row per hour (UTC) |
| GET | `/api/insights` | baseline, today indices, 3-hour blocks, alerts |
| GET | `/api/days?days=14` | daily history with shares and indices |
| GET | `/api/compare?days=14` | day-wise graphs, day profiles, 3-hour baseline comparison (Android app) |
| GET | `/api/dashboard?days=14` | state + insights + timeline + decisions + compare in one request (Android app) |
| GET | `/api/health` | service status, model status, storage mode, data counts |

## Good to know

- Free Render sleeps after ~15 min without traffic. The keep-alive workflow
  pings it every 10 minutes; the Android app also retries on a cold start. The
  collar should still retry, or use a paid always-on plan.
- No `MONGODB_URI` = memory storage, for local tests only. Data is lost on stop.
- The model is "partial" until DRINKING, WALKING and OTHER recordings exist.
  Train in v3, then run `renderupload` again.
- `RUNTIME` folder (`/tmp/cowcollar_renderhub` on Render) holds copies of the
  model files during a run. MongoDB GridFS is the durable copy.
