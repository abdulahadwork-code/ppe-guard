# 🦺 PPE Guard — Real-time PPE Compliance Detection

Computer-vision system that watches construction-site / factory cameras, checks every worker for the
required personal protective equipment (hard hat, hi-vis vest, gloves, goggles, mask, boots) and raises
**debounced real-time alerts** (in-app, e-mail, Slack, Telegram, webhook) with snapshots, an incident log
and a compliance analytics dashboard.

Built with **YOLO11 (Ultralytics) + ByteTrack + Streamlit + SQLite**.

---

## Features

| Area | What you get |
|---|---|
| **Detection** | YOLO11 PPE detector; works with any PPE model — class names like `Hardhat`, `NO-Hardhat`, `helmet`, `no_helmet`, `head`, `Safety Vest` are normalised automatically |
| **Compliance logic** | PPE boxes are matched to each worker's *body region* (helmet ↔ head, vest ↔ torso, boots ↔ feet), so a helmet held in a hand doesn't count and one helmet can't cover two workers. Explicit "no-helmet" detections override weak positives. Far-away workers are marked *too far to judge* instead of producing false alarms |
| **Tracking** | ByteTrack gives each worker a persistent ID (`T12`) across frames |
| **Alerting** | A violation must persist for N seconds (gap-tolerant) before alerting; per-worker cooldown; global rate limit. One worker without a helmet = **one** alert, not thousands |
| **Notifications** | E-mail (SMTP + snapshot attachment), Slack, Telegram (photo), generic JSON webhook — async with retries |
| **Sources** | Configured cameras, webcam index, RTSP/HTTP streams (auto-reconnect, low-latency reader), video files, **browser webcam via WebRTC** (works on remote deployments), image/video uploads |
| **UI** | Live Monitor · Analyze Media (batch images, full video → annotated MP4 + CSV) · Dashboard (trends, compliance rate, heat-map) · Incident log (filter, acknowledge, export, snapshots) · Settings (rules, alerts, cameras, notification tests, model info) |
| **Ops** | Headless 24/7 monitor service, YAML config + env overrides, secrets only via env, rotating logs, data retention, Docker + compose with health-check, unit tests |

## Architecture

```
            ┌──────────── Streamlit UI (app.py, ui/pages/*) ────────────┐
 camera ──► │ VideoSource ─► YoloDetector ─► ComplianceEngine ─► AlertManager │──► IncidentStore (SQLite + snapshots)
 RTSP/file  │   (thread,       (YOLO11 +       (body-region      (persistence,  │──► NotificationDispatcher
 webcam     │   reconnect)     ByteTrack)       matching)         cooldown)     │      (email/slack/telegram/webhook)
            └───────────── same pipeline runs headless: ppe_guard/monitor.py ─┘
```

```
ppe_guard/        core library (no Streamlit dependency)
  config.py       typed settings (YAML + env, secrets never persisted)
  classes.py      canonical PPE taxonomy + label normalisation
  detector.py     YOLO wrapper (thread-safe, tracking, demo fallback)
  compliance.py   worker ↔ PPE association, per-item status
  alerts.py       debounce / cooldown / rate limit
  notifiers.py    email, Slack, Telegram, webhook
  storage.py      SQLite incidents + compliance stats
  pipeline.py     FrameProcessor: the per-frame pipeline
  video.py        threaded capture with reconnect
  monitor.py      headless multi-camera service
ui/               Streamlit pages + shared components
scripts/train.py  train / fine-tune and install the model
tests/            pytest suite (logic is tested without a GPU or model)
```

## Quick start

```bash
python -m venv .venv
```
```bash
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
```
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
```bash
pip install -r requirements.txt
```
```bash
streamlit run app.py
```

Open http://localhost:8501. Without trained weights the app starts in **demo mode** (detects people only
and tells you so) — train the model next.

## Train the model

The default dataset is Ultralytics' **Construction-PPE** (helmet, vest, gloves, boots, goggles, person and the
matching `no_*` classes). It downloads automatically.

```bash
python scripts/train.py --model yolo11n.pt --epochs 100
```

(If the dataset is already in `datasets/construction-ppe`, pass `--data datasets/construction-ppe-local.yaml`.)

The best checkpoint is copied to `models/ppe_best.pt` (the default `model.weights`) together with
`models/ppe_best.metrics.json` (mAP, precision, recall, per-class AP).

**No GPU?** Training on a laptop CPU takes ~2½ days. Use Google Colab (free T4 GPU, ~1 hour):
upload `colab/PPE_Guard_Train.ipynb` to Colab, select a T4 GPU, run the cells and upload
`colab/ppe-guard-colab.zip` when asked. Put the downloaded `ppe_best.pt` in `models/`.

**Current model:** YOLO11n, 100 epochs on Colab — mAP50 0.768, mAP50-95 0.547; end-to-end it catches
~90% of violations with ~85% of alerts being real. Details in [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md).

**Run in VS Code:** open the folder, select the `.venv` interpreter, then *Run and Debug →
"Run PPE Guard (Streamlit app)"* (F5).

*Faster CPU inference:* `python scripts/train.py ... --export openvino` (or `onnx`) and point
*Settings → Model weights* at the exported model. Raise *Process every Nth frame* on slow machines.

**Your own data:** any YOLO-format dataset works (`--data path/to/data.yaml`); label names are normalised,
e.g. Roboflow's *Construction Site Safety* (`Hardhat`, `NO-Hardhat`, `Safety Vest`…) works unchanged.

## Configuration

`config/settings.yaml` (editable in the UI) — every key can be overridden with an env var
`PPE_<SECTION>__<KEY>`, e.g. `PPE_MODEL__DEVICE=cuda:0`. Secrets go in `.env` (see `.env.example`):

| Secret | Env var |
|---|---|
| SMTP password | `PPE_NOTIFY__SMTP_PASSWORD` |
| Slack webhook | `PPE_NOTIFY__SLACK_WEBHOOK_URL` |
| Generic webhook | `PPE_NOTIFY__WEBHOOK_URL` |
| Telegram bot token | `PPE_NOTIFY__TELEGRAM_BOT_TOKEN` |

Key tuning knobs:

* `compliance.required_ppe` — default rules; override per camera (`streams.cameras[].required_ppe`).
* `alerts.persistence_seconds` / `cooldown_seconds` — sensitivity vs. noise.
* `compliance.min_person_height_px` — ignore workers too far away to judge reliably.
* `compliance.missing_is_violation` — if off, only explicit "no-X" detections count (fewer false alarms).

## Running 24/7 (headless)

Add cameras in *Settings → Cameras*, enable them, then:

```bash
python -m ppe_guard.monitor
```

It processes every enabled camera in parallel, reconnects dropped streams, logs incidents, sends
notifications and purges old data. The dashboard reads the same database.

### Docker

```bash
docker compose up -d --build
```

Runs `ui` (port 8501) and `monitor` against shared `./data`, `./models`, `./config` volumes.

## Tests

```bash
pytest
```

Covers label normalisation, worker↔PPE association edge cases, alert debouncing/cooldown/rate limiting,
the end-to-end pipeline (with a scripted detector), storage and config round-trips.

## Limitations & production notes

* Accuracy depends on the trained model: validate on footage from *your* site and fine-tune with a few
  hundred labelled frames from your cameras for best results.
* For many cameras use a GPU host (or OpenVINO on Intel CPUs) and the headless monitor; the Streamlit
  live page is designed for operators watching one stream at a time.
* Browser-webcam mode over the internet may need a TURN server behind strict NATs (edit `rtc_configuration`
  in `ui/pages/live.py`).
* Put the UI behind authentication (reverse proxy / SSO) before exposing it beyond your network.
* PPE detection is a safety *aid*: it doesn't replace supervisors or site safety procedures.
