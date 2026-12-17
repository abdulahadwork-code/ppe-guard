# PPE Guard — Project & Interview Guide

Everything you need to explain, defend and demo this project.

---

## 1. The 30-second pitch

> "PPE Guard is a real-time computer-vision system that watches construction-site or factory cameras,
> checks every worker for required safety gear — hard hat and hi-vis vest by default — and raises alerts
> when someone is non-compliant. I fine-tuned a YOLO11 detector on a construction PPE dataset
> (mAP50 0.77), added tracking so each worker keeps an ID across frames, and built a rule engine that
> matches gear to the right body part and debounces alerts so one violation produces one alert, not
> thousands. It has a Streamlit dashboard for live monitoring, media audits, analytics and an incident
> log, sends e-mail/Slack/Telegram/webhook notifications, and also runs headless 24/7 in Docker."

## 2. The problem it solves

* Construction is one of the most dangerous industries; head injuries and being struck by objects are
  leading causes of injury and death. Hard hats and hi-vis vests prevent many of them.
* Supervisors can't watch every worker all the time. Cameras already exist on most sites.
* **Goal:** turn existing cameras into an automatic safety assistant that flags missing PPE in real
  time and produces an auditable record (who/where/when + snapshot) for safety officers.

## 3. What it does (features)

| Feature | Detail |
|---|---|
| Detects | Person, hard hat, vest, gloves, boots, goggles, and their "missing" versions (`no_helmet`…) |
| Rules | Configurable required PPE, globally or per camera/zone |
| Live monitoring | Webcam, RTSP/IP cameras, video files, browser webcam (WebRTC) |
| Alerts | On-screen toast + sound, saved incident with snapshot, e-mail, Slack, Telegram, webhook |
| Media audit | Batch photo analysis, full video → annotated MP4 + CSV report |
| Analytics | Violations over time, by PPE item, by camera, compliance-rate trend, weekday×hour heat-map |
| Incident log | Filter, view snapshot, acknowledge with note, delete, export CSV |
| Ops | Headless multi-camera service, Docker Compose, YAML config + env-var secrets, logs, data retention |

## 4. Tech stack — and why each choice

| Layer | Choice | Why |
|---|---|---|
| Detector | **YOLO11n** (Ultralytics) | State-of-the-art real-time detector; "n" (nano, 2.6M params) runs ~5–7 FPS on a laptop CPU |
| Tracking | **ByteTrack** | Gives each worker a stable ID; uses low-confidence boxes too, so it survives brief occlusion |
| Vision I/O | OpenCV | Camera/RTSP capture, drawing, JPEG encoding |
| UI | **Streamlit** (+ streamlit-webrtc) | Fast to build a professional data app in pure Python; WebRTC streams a browser webcam |
| Charts | Plotly | Interactive charts |
| Storage | **SQLite (WAL mode)** | Zero-ops, file-based; WAL allows 1 writer + many readers (monitor writes, dashboard reads) |
| Config | pydantic-settings + YAML | Typed, validated config; env vars override YAML; secrets only from env |
| Video export | imageio-ffmpeg | Writes browser-playable H.264 MP4 |
| Training | Google Colab T4 GPU | Free GPU; ~1 h vs ~58 h on my CPU |
| Packaging | Docker Compose | `ui` and `monitor` services sharing one data volume |
| Testing | pytest (54 tests) | Logic is tested without a GPU via a scripted fake detector |

## 5. Architecture

```
camera / RTSP / file / browser
        │
        ▼
VideoSource ──► YoloDetector ──► ComplianceEngine ──► AlertManager ──► IncidentStore (SQLite + JPEG)
(threaded,      (YOLO11 +        (PPE ↔ body-region    (persistence,     │
 reconnect,      ByteTrack)       matching, verdicts)   cooldown,        └─► NotificationDispatcher
 latest frame)                                           rate limit)          (thread pool + retries:
        │                                                                      email/Slack/Telegram/webhook)
        └────────────► annotate.draw ──► Streamlit UI  (or headless monitor.py)
```

* `ppe_guard/` is a plain Python library with **no Streamlit dependency**, so the same pipeline runs in
  the UI, in the headless service and in tests.
* `FrameProcessor` (`pipeline.py`) is the per-frame orchestrator: detect → evaluate → debounce →
  persist/notify → annotate.

### File map

| File | Responsibility |
|---|---|
| `ppe_guard/config.py` | Typed settings, YAML/env layering, secret stripping on save |
| `ppe_guard/classes.py` | Canonical PPE vocabulary; maps any dataset's label names to it |
| `ppe_guard/detector.py` | YOLO wrapper: device selection, warm-up, thread lock, tracking, demo fallback |
| `ppe_guard/compliance.py` | Worker ↔ PPE association and per-item verdicts |
| `ppe_guard/alerts.py` | Debounce/cooldown state machine + rate limiter |
| `ppe_guard/notifiers.py` | E-mail, Slack, Telegram, webhook senders with retry |
| `ppe_guard/storage.py` | SQLite incidents + aggregated compliance stats |
| `ppe_guard/pipeline.py` | `FrameProcessor` – the full per-frame pipeline |
| `ppe_guard/video.py` | Threaded capture, reconnect, "latest frame only" for live feeds |
| `ppe_guard/monitor.py` | Headless 24/7 multi-camera service |
| `ui/pages/*.py` | Live Monitor, Analyze Media, Dashboard, Incidents, Settings |
| `scripts/train.py` | Train → validate → install model + metrics JSON (+ optional ONNX export) |
| `colab/` | Ready-to-run Colab notebook + code zip for GPU training |

## 6. How the core logic works (the interesting part)

### 6.1 Label normalisation
Datasets name classes differently (`Hardhat`, `helmet`, `NO-Hardhat`, `no_helmet`, `head`…).
`classes.normalize_label` maps every name to a canonical label: *person*, *positive item*
(e.g. helmet), *negative item* (no_helmet) or *other*. So any PPE model can be dropped in.

### 6.2 Matching PPE to workers (body regions)
A detected hard hat must be **on someone's head**, not just somewhere in the picture.
Each person box is split into regions — head (top ~35%), torso (15–80%), feet (bottom ~35%), etc.
For every PPE box we compute **coverage = (area of PPE box inside the region) / (area of PPE box)**
for each worker, and assign it to the single worker with the highest coverage (≥ 0.3).
This means:
* a hard hat **held in a hand** doesn't count (it's at hip height, not in the head region);
* one hard hat **can't satisfy two overlapping workers**.

### 6.3 Per-item verdict
For each worker and required item:
* `missing` if there's a `no_<item>` box that's at least as confident as any `<item>` box;
* `ok` if the item is detected on them;
* if **nothing** is detected for that item: `missing` (configurable: "undetected counts as violation");
* `unknown` if the worker is smaller than `min_person_height_px` (too far to judge reliably);
* `unsupported` if the loaded model has no classes for that item (check skipped, never a false alarm).

Why "undetected = missing"? The `no_helmet` class is the weakest (mAP 0.40), but the `helmet` class
is strong (0.85 on the confusion matrix). Using *absence of a helmet* as evidence catches violations
the `no_helmet` detector misses — this is why end-to-end recall is ~90%.

### 6.4 Tracking
`model.track(..., tracker="bytetrack.yaml", persist=True)` gives each person a track ID (`T12`).
Each stream gets its **own model instance** because tracker state lives inside the model.

### 6.5 Alert debouncing (state machine per worker × item)
* **Persistence:** violation must be seen continuously for 1.5 s before alerting
  (filters single-frame false positives).
* **Gap tolerance:** gaps < 1 s (occlusion, a missed frame) don't reset the timer.
* **Cooldown:** after an alert, the same worker+item can't alert again for 60 s — and the cooldown
  survives brief occlusion, so re-appearing doesn't re-alert.
* **Global rate limit:** max N notifications/minute (protects inboxes if something goes wrong).
* For single images (no tracking) alerts are immediate.
* The clock is injectable → fully unit-tested with a fake clock.

### 6.6 Real-time engineering
* Live sources use a **reader thread that keeps only the newest frame**, so slow inference never
  builds up lag (you always process "now", not 30 s ago). Files are read sequentially instead.
* Automatic **reconnect with backoff** for dropped RTSP streams.
* Model **warm-up** at load so the first frame isn't slow (was 14 s → 0.2 s).
* Notifications are sent from a **thread pool with retries** so a slow SMTP server never blocks video.
* Display is throttled (max FPS) and frames are downscaled for the browser.
* For replayed files, alert timing uses **video time**, not wall-clock, so results are the same on
  fast or slow hardware.

## 7. Data & training

* **Dataset:** Ultralytics *Construction-PPE* — 1,000 images (800 train / 200 val), 12 classes:
  helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest.
* **Model:** YOLO11n pre-trained on COCO → **transfer learning** (fine-tuning) on the PPE data.
* **Training config:** 100 epochs, image size 640, batch 32, cosine LR schedule, early-stopping
  patience 25, mosaic augmentation turned off for the last 10 epochs (`close_mosaic=10`) so the model
  finishes on realistic images. Default Ultralytics augmentations (mosaic, HSV jitter, flips, scale).
* **Hardware:** Colab T4 GPU, ~1 hour. (Benchmarked my laptop CPU: ~35 min/epoch → ~58 h. That's why
  GPU training.)

## 8. Results

### Detection metrics (200 validation images)
| Metric | Value |
|---|---|
| mAP50 | **0.768** |
| mAP50-95 | 0.547 |
| Precision | 0.864 |
| Recall | 0.708 |

Per class (mAP50-95): Person 0.77 · vest 0.74 · helmet 0.66 · goggles 0.63 · gloves 0.63 · forklift 0.61 ·
boots 0.58 · no_boots 0.56 · no_vest 0.48 · no_helmet 0.40 · no_gloves 0.40 · no_goggle 0.11.

Training curves: train and val losses both decrease steadily (**no overfitting**); mAP plateaus around
epoch 70–100, so more epochs wouldn't help — a bigger model or more data would.

Confusion matrix: positive classes are strong (vest 0.93, person 0.95, helmet 0.85); the "no_*"
classes are often missed as background (24–30%), and 12% of `no_vest` is confused with `vest`
(bright orange/red jackets look like hi-vis).

### End-to-end (what matters to the business)
I compared the app's **per-worker verdict** against verdicts computed from the human labels:

| | Value |
|---|---|
| Workers detected | 89% |
| Violations caught (recall) | **90%** |
| Alerts that are real (precision) | **84.5%** (with min worker height 100 px) |
| Workers judged (rest "too far") | 82% |

I swept the min-height threshold: 0 px → 81% precision; 100 px → 84.5%; 180 px → 92% but only 65% of
workers judged. 100 px was the best trade-off. In video, the 1.5 s persistence rule removes more
flickering false positives on top of this.

**Speed:** ~130–250 ms/frame on an i5-6200U CPU (~5–7 FPS); a GPU gives 50–100+ FPS.

## 9. How to run it in VS Code

**One-time setup**
1. Open VS Code → *File → Open Folder* → `C:\Users\1\Desktop\MY PROJECTS\ppe-guard`.
2. Install the recommended extensions when prompted (Python, Python Debugger).
3. *Ctrl+Shift+P* → **Python: Select Interpreter** → choose `.venv\Scripts\python.exe`
   (already the default via `.vscode/settings.json`).
4. If `.venv` is missing (e.g. fresh clone), open a terminal (*Ctrl+`*) and run:
   ```
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt pytest
   ```

**Run the app** — either:
* *Run and Debug* panel (Ctrl+Shift+D) → **"Run PPE Guard (Streamlit app)"** → ▶ (F5), or
* terminal: `streamlit run app.py`

Then open http://localhost:8501.

**Other launch configs:** "Headless monitor" (24/7 service for cameras in Settings) and
"Run tests (pytest)". Tests also show in the *Testing* panel (flask icon).

**Demo script for an interview (3 minutes)**
1. **Live Monitor** → *Webcam / RTSP URL* → `0` (your webcam) → Start. Take a hat off/on.
   Or use `data/site_clip.mp4` → a worker without PPE triggers a toast + sound + alert in the feed.
2. **Incidents** → select the row → snapshot, acknowledge with a note, export CSV.
3. **Dashboard** → trend charts, compliance rate, heat-map.
4. **Analyze Media** → upload a site photo or video → per-worker table, annotated download.
5. **Settings** → change required PPE / thresholds; *System* tab shows what the model can detect.

## 10. Likely interview questions — with answers

### Computer vision / ML
**Q: Why YOLO instead of Faster R-CNN or a transformer like DETR?**
YOLO is a one-stage detector optimised for real-time speed with good accuracy; Faster R-CNN is
two-stage and slower; DETR-style models need more compute and data. For live video on modest hardware,
YOLO11n is the right trade-off.

**Q: Why the nano model?**
It has to run on CPU-only hardware at a usable frame rate. YOLO11s would add roughly 5–8 mAP points but
halve CPU FPS. On a GPU server I'd use s or m.

**Q: Explain mAP50 vs mAP50-95.**
AP is the area under the precision-recall curve for one class; mAP averages over classes. mAP50 counts a
detection correct if its box overlaps the ground truth with IoU ≥ 0.5. mAP50-95 averages over IoU
thresholds 0.5–0.95, so it also rewards precise box placement — it's stricter.

**Q: What is IoU? NMS?**
IoU = intersection area / union area of two boxes. Non-Maximum Suppression removes duplicate boxes for
the same object: keep the highest-confidence box, drop others overlapping it above an IoU threshold
(I use 0.5).

**Q: Precision vs recall — which matters more here?**
Recall (catching violations) matters for safety; precision matters for trust — if most alerts are false,
supervisors start ignoring them ("alert fatigue"). I tuned for ~90% recall and ~85% precision, and the
persistence rule improves precision further in video.

**Q: Why are the "no_*" classes weaker?**
They're visually diverse (any head without a helmet, any clothing without a vest), smaller, rarer and
partly confused with background or similar objects (orange jackets vs vests). That's why I don't rely
on them alone — the absence of a strong positive detection is also evidence.

**Q: How did you handle a helmet that's carried, not worn?**
Body-region matching: the hard hat must lie in the head region of the person box. A hand-held helmet is
in the torso/hip area, so it doesn't count. There's a unit test for exactly this.

**Q: What is transfer learning and why use it?**
Start from weights pre-trained on COCO (which already learned edges, shapes, people) and fine-tune on
1,000 PPE images. Training from scratch would need far more data and time.

**Q: What augmentations were used and why turn mosaic off at the end?**
Mosaic (4 images stitched), HSV colour jitter, flips, scaling — they improve generalisation to lighting,
viewpoints and scale. Mosaic produces unrealistic images, so it's disabled for the last 10 epochs to let
the model settle on natural images.

**Q: How do you know it's not overfitting?**
Validation loss keeps decreasing alongside training loss, and validation mAP plateaus rather than
dropping. I also evaluated on held-out images the model never trained on.

**Q: How would you improve accuracy?**
(1) Collect and label a few hundred frames from the *actual* site cameras (domain adaptation — the
biggest win); (2) larger model (YOLO11s/m); (3) higher input resolution (960) for distant workers or
tiled inference (SAHI); (4) more "no_*" examples / class re-weighting; (5) hard-negative mining from
false alerts that operators mark in the incident log.

**Q: How does tracking work? Why ByteTrack?**
It predicts each track's next position with a Kalman filter and matches new detections by IoU using the
Hungarian algorithm. ByteTrack's trick is a second matching pass with low-confidence detections, which
keeps IDs through partial occlusion. Without tracking I couldn't debounce per worker.

**Q: Limitations?**
Small/distant workers, heavy occlusion, night/low light, unusual PPE colours, camera angles very
different from the training data, ID switches in dense crowds. It's a safety *aid*, not a replacement
for supervisors.

### System design / engineering
**Q: How do you avoid alert spam?**
Persistence + gap tolerance + per-worker cooldown + global rate limit. One worker without a helmet for
10 minutes produces one alert (maybe one more per cooldown), not one per frame.

**Q: How do you keep latency low on live streams?**
A capture thread overwrites a single "latest frame" slot; the processing loop always grabs the newest
one. If inference is slower than the camera, old frames are dropped instead of queueing up.

**Q: How would you scale to 50 cameras?**
Run the headless monitor on GPU servers, batch frames from multiple streams per inference, export to
TensorRT/ONNX/OpenVINO, shard cameras across workers, move from SQLite to PostgreSQL, put a message
queue (Redis/Kafka) between detection and alerting, store snapshots in object storage (S3), and keep
the dashboard read-only on top. Possibly edge devices (Jetson) per site sending only events.

**Q: Why SQLite? When would you switch?**
Zero setup and enough for one site; WAL mode handles concurrent readers. Switch to PostgreSQL for
multiple servers/sites, many concurrent writers, or central reporting.

**Q: Why is the core library separate from Streamlit?**
Separation of concerns: the same pipeline runs in the UI, the headless service and tests. It also makes
it easy to swap the frontend (e.g. FastAPI + React) later.

**Q: Thread safety?**
The shared model for image analysis is guarded by a lock; each live stream gets its own model instance
(tracker state is per instance); SQLite uses a connection per operation plus a write lock;
notifications run in a thread pool.

**Q: How are secrets handled?**
Passwords, tokens and webhook URLs come only from environment variables / `.env`; the settings save
function strips them so they never land in the YAML or git.

**Q: How did you test it?**
54 pytest tests: label mapping, body-region association edge cases (hand-held helmet, overlapping
workers, tiny workers, orphan "no_helmet" boxes), alert timing with a fake clock, rate limiting, the
full pipeline with a scripted detector, SQLite CRUD/retention, config round-trip and env overrides, and
notifier payloads/retries with mocked HTTP. Plus end-to-end evaluation of the trained model and manual
browser testing of every page.

**Q: What happens if a camera disconnects?**
The reader detects failed reads, releases the capture and retries with a delay until it reconnects;
the UI shows "reconnecting". The headless service restarts a stream on any processing error.

**Q: How is it deployed?**
`docker compose up -d` starts two containers — `ui` (Streamlit, health-checked) and `monitor`
(headless) — sharing `data/`, `models/` and `config/` volumes. For production I'd add authentication
(reverse proxy / SSO) and HTTPS.

### Product / ethics
**Q: Privacy concerns?**
It processes video of employees, so: inform workers and follow local law (e.g. GDPR), store only
violation snapshots (not continuous video), enforce retention (30 days default, auto-purge), restrict
dashboard access, and possibly blur faces in stored snapshots. The goal is safety coaching, not
surveillance of individuals — it tracks anonymous IDs, not identities.

**Q: How would you measure business impact?**
Compliance-rate trend per zone, number and time-to-acknowledge of incidents, repeat-violation hotspots
(heat-map), and ultimately reduction in recorded safety incidents.

**Q: What was the hardest part?**
Turning raw detections into reliable decisions: associating gear with the right worker, deciding what
"missing" means when the model is unsure, and debouncing alerts so they're actionable. Detection
accuracy alone (mAP) didn't tell me how good the alerts would be, so I built an end-to-end evaluation
and tuned the minimum-worker-size threshold from data.

**Q: What would you do next?**
Fine-tune on site footage; zone polygons (only require helmets inside marked danger areas); user
accounts/roles; mobile push notifications; face blurring; GPU/edge deployment; a feedback button
("false alarm") that feeds a retraining dataset.

## 11. Key numbers to remember

| | |
|---|---|
| Dataset | 1,000 images, 12 classes (800/200 split) |
| Model | YOLO11n, 2.6M params, 640 px, 100 epochs on Colab T4 (~1 h) |
| mAP50 / mAP50-95 | 0.768 / 0.547 |
| Precision / Recall (boxes) | 0.86 / 0.71 |
| Violations caught / alerts real | 90% / 84.5% |
| CPU speed | ~5–7 FPS (i5-6200U) |
| Alert rule | 1.5 s persistence, 1 s gap tolerance, 60 s cooldown |
| Tests | 54 passing |
