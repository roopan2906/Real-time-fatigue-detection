# 🎯 AURA — Real-Time Driver Fatigue Detection

Detects driver drowsiness from a webcam or video file: **MediaPipe Face Mesh → geometric
eye/posture features → temporal windows → a LightGBM risk score → a LinUCB contextual bandit
that picks the wellness tip most likely to help this driver**, served over FastAPI with a
Streamlit dashboard and Docker Compose.

> **Read [What is real and what is simulated](#what-is-real-and-what-is-simulated) before
> quoting any number in this repo.** The pipeline, the features and the maths are real; the
> *drivers* are synthetic, because this sandbox has no webcam and no downloadable fatigue
> dataset. Nothing here has been validated on a human subject.

---

## Results (measured, not aspirational)

Subject-wise holdout on **two drivers the model has never seen**, 644 label-decidable windows,
operating threshold 0.52 (Youden J from CV):

| metric | value | target | met |
|---|---|---|---|
| **F1** | **0.951** | ≥ 0.92 | ✅ |
| **Precision** | **0.907** | ≥ 0.85 | ✅ |
| **Recall** | **1.000** | ≈ 1.00 | ✅ |
| **ROC-AUC** | **0.9998** | ≥ 0.90 | ✅ |
| Accuracy | 0.950 | — | |
| Log-loss | 0.108 | — | |

Confusion on the holdout: **TN 300 · FP 32 · FN 0 · TP 312**. Zero false negatives is the
right shape for a safety alarm — the cost of a missed microsleep is a crash, the cost of a
false alarm is a stop.

Supporting measurements, all from `models/metrics_summary.json`:

| evaluation | F1 | ROC-AUC | note |
|---|---|---|---|
| 5-fold CV, subject-aware | 0.885 ± 0.107 | 0.977 ± 0.033 | per-fold spread is large: a fold can be a whole awkward person |
| **Holdout, decidable windows** | **0.951** | 0.9998 | headline |
| Holdout, **all** windows | 0.927 | 0.995 | includes transition frames where the *label* is ambiguous — the honest worst case |
| vs. hand-coded EAR rule | 0.669 → 0.951 | 0.535 → 1.000 | **+0.282 F1**, and the rule only reaches recall 1.0 by firing on 309/332 alert windows |
| Ear-only features | 0.533 | 0.768 | ablation |
| No temporal features | 0.554 | 0.816 | ablation — PERCLOS/blink-rate carry the signal, not single-frame EAR |

Held-out **video-synthesised** windows score F1 0.950 and **simulated** windows 0.960, so the
model is not leaning on one data source.

**Latency** on this 2-core CPU sandbox, no GPU (360 frames of `demo_clip.mp4`):

| stage | median | p95 | throughput |
|---|---|---|---|
| MediaPipe Face Mesh + features | ~9.6 ms | ~11 ms | ~100 fps |
| end-to-end (mesh + features + window + LightGBM) | **12.45 ms** | 15.68 ms | **80.3 fps** |
| LightGBM alone | 1.67 ms | 1.99 ms | 600 fps |

A 25 fps camera therefore needs ~35% of one core.

**LinUCB** over 3000 simulated rounds: cumulative regret **74.1**, regret/round falling from
**0.0519** (first decile) to **0.0172** (last) — sub-linear, i.e. the policy is converging —
with 55% of pulls landing on the two genuinely best arms for this driver model (`walk`,
`caffeine`).

---

## Quickstart

```bash
make venv install  # .venv + pinned requirements
make demo-data     # render labelled clips + simulated sessions -> data/labels/features.csv
make train         # LightGBM + subject-wise evaluation -> models/
make evaluate      # evaluation/evaluation_report.md + evaluation/results/*.png
make test          # 61 pytest cases
make notebook      # regenerate the executed notebook (pulls requirements-dev.txt)
make demo          # train + evaluate + test + notebook, in order
```

Serve it:

```bash
make api                     # uvicorn on :8000
make ui                      # streamlit on :8501
docker compose up --build    # mongo + api + dashboard (see the Docker note below)
```

Point the dashboard at a running API instead of running inference in-process:
`API_URL=http://localhost:8000` + the sidebar engine switch. No address is hardcoded in the UI.

| endpoint | what it does |
|---|---|
| `POST /detect` | one frame → risk score + band + features. Accepts multipart **or** JSON `{"image_b64": …}` |
| `POST /stream` | upload a video → full timeline, events, tips, summary |
| `GET /video/{name}` | run the pipeline over a clip that ships in `data/videos` |
| `POST /recommend`, `POST /feedback`, `GET /tips`, `GET /bandit` | the contextual bandit |
| `GET /events`, `GET /events/{sid}`, `DELETE /events/{sid}` | persisted episode log |
| `GET /health`, `/` | readiness, backend status, endpoint inventory |

Interactive walkthrough of every stage, with executed outputs:
[`notebooks/fatigue_walkthrough.ipynb`](notebooks/fatigue_walkthrough.ipynb)
(regenerate with `python tools/build_notebook.py`).

---

## How detection actually works

```
frame ──► MediaPipe Face Mesh ──► 478 landmarks
                                      │
                    geometric features (per frame)
                    EAR · MAR · inter-ocular distance · pitch/yaw/roll
                                      │
                    TemporalFeatureTracker  (one per session)
                    • 6 s rolling window
                    • hysteresis blink / microsleep detection
                    • PERCLOS, blink rate, ear_min
                    • SELF-CALIBRATION: REAR = EAR / this driver's own open-eye baseline
                                      │
                    8-dim vector ──► LightGBM ──► P(drowsy)
                                      │
                    score EMA ──► band (low/medium/high)
                                      │        │
              sustained 3 s in "high" ┘        └─ 60 s cooldown ─► one event ─► Mongo/SQLite
                                      │
                    LinUCB(context: risk, perclos, blink rate, eye openness,
                           pitch, time of day, session length) ─► wellness tip
```

### Two decisions that carry most of the accuracy

**1. REAR, not EAR.** Resting eye openness varies by roughly 2× between people (EAR 0.24 vs
0.38 for the same "eyes open" state), so an absolute EAR threshold cannot transfer from one
driver to the next — and a model trained on raw EAR memorises *who* the driver was. The
tracker normalises by the session's own baseline:

```
REAR = smoothed EAR / p90(EAR over this session's first seconds)     # ~1.0 open, ~0.35 shut
pitch = raw pitch − this driver's upright pitch baseline
```

This is why the unseen-subject holdout works at all. The absolute-EAR baseline rule scores
AUC 0.535 on the same data: it is not a weaker classifier, it is a threshold on a
person-dependent quantity.

**2. Subject-disjoint evaluation.** `StratifiedGroupKFold` grouped on `subject`, plus two
people never seen during training. Random CV on windowed video is meaningless — adjacent
windows of the same person leak, and that is exactly how a fatigue model gets an accidental
0.99.

### A third decision that matters for safety

Relative calibration has a blind spot: a driver whose eyes have been shut *since the first
frame* has no open-eye baseline, so REAR reads ~1.0 ("open") and the model stays quiet. That
is a miss on the most dangerous case. So `FatigueDetector` runs an **absolute-closure
override**: raw EAR below the physical closure threshold for `sustained_high_seconds` forces
the band to high and raises an event with `trigger="absolute_closure"`, regardless of the
model. Events are labelled by which rule fired, so you can audit how often the net is used.

Cold start had the mirror-image bug and was fixed: the baseline originally seeded at `1.0`,
which made REAR ≈ raw EAR ≈ 0.35 for a *wide-open* eye — every new driver looked drowsy for
the first second and could raise a false alarm before calibration. The provisional baseline is
now the running maximum of the session's own EAR, so a session starts at REAR ≈ 1.0.

---

## Labelling protocol

A 6 s window that straddles an alert→drowsy transition has **no correct label**, so the
builder does not invent one:

```
label = 1  if the window's drowsy share >= 0.60
        0  if the drowsy share <= 0.40
        (decidable = 0, excluded from training and from the headline metric)  otherwise
```

`LABEL_CLEAR_FRACTION` changes the band. Of 2166 generated windows, **2020 (93.3%) are
decidable** and 146 are excluded. The excluded ones are not hidden: the same model scored on
*all* 689 holdout windows is reported as the stress metric (F1 0.927), and that is the number
a live stream actually experiences — alarms go off during transitions, not after them.

Renderer episodes are at least 9 s long for this reason. With 1–2 s episodes every window
straddled a transition and the "model" was being scored on label noise.

---

## What is real and what is simulated

Everything in the first column is genuine; the second column lists what this sandbox could not
provide and what was substituted. Each substitution is also a decision you may want to reverse
before shipping.

| component | real | substituted here |
|---|---|---|
| Face mesh | MediaPipe Face Mesh, 478 landmarks, run on real photo frames in §1 of the notebook | — |
| Video input | any file/camera through OpenCV | **no webcam in the sandbox**: `src/video_synth.py` renders synthetic drivers with per-frame ground truth; `app/streamlit_app.py` probes the camera and says so instead of showing a black box |
| Training data | same feature code, same windowing, same labels | **no public fatigue dataset** (KD, NUBSE, YawNet need downloads/credentials): `data/labels/features.csv` is generated, 9 synthetic subjects. Four stock face photos (`data/images/person-frontal-*`) verify MediaPipe on real faces; the `subject*_{alert,drowsy,asleep}.jpg` files are renderer keyframes |
| Labels | derived from the renderer's own state schedule | the states themselves are simulated, so *class boundaries are as good as the simulator's realism* |
| Classifier | LightGBM, imputer+scaler pipeline, saved as one artefact | — |
| Bandit | LinUCB, disjoint ridge, closed-form updates | **tip rewards are simulated** from a per-tip affinity vector (`src/recommendations.py`) — that is what makes regret measurable. In production, `report_feedback()` takes implicit feedback (did risk fall after the tip?) and regret becomes unobservable |
| Storage | event schema + query layer | **no MongoDB in the sandbox**: `EventLogger` falls back to SQLite automatically (`DB_BACKEND`), and the fallback is reported by `/health` |
| Deployment | `api/Dockerfile`, `app/Dockerfile`, `docker-compose.yml` (mongo:7 healthcheck → api → dashboard) | **no Docker daemon here**: the images and compose file are written and reviewed but were never built in this environment |
| Hardware | CPU inference throughout | no GPU; `docker compose up` would still need `libgl1`/`libgomp` (installed in the images) |

### Library substitutions forced by this environment

These are documented because they will bite on a fresh install:

- **`mediapipe==0.10.21`** — pinned. Newer releases (0.10.30+, 1.x) removed the legacy
  `mp.solutions.face_mesh` API this project is built on. Installed `--no-deps` so it does not
  fight the OpenCV pin.
- **`opencv-contrib-python-headless`** — the non-headless wheel needs `libGL.so.1`, which
  `python:3.11-slim` does not have. Both images also get `libgomp1` (LightGBM) and
  `libgl1`.
- **`sklearn==1.5.2`** — `SimpleImputer` has no `add_indicators`, and `RandomizedSearchCV`
  cannot pass `groups` to its splitter. So the hyper-parameter search is a hand-rolled
  randomised search over `StratifiedGroupKFold`, and `cv_folds` is clamped to the number of
  subject groups (an empty fold otherwise makes `SimpleImputer` raise "Found array with 0
  sample(s)").
- **No display** → `matplotlib.use("Agg")`, but only outside a Jupyter kernel
  (`JPY_PARENT_PID`), otherwise notebook figures silently vanish.
- **`solvePnP`** returns NaN on an un-textured synthetic mesh, so `SETTINGS.pose_method`
  defaults to `geometric` and `head_pose(method="auto")` falls back instead of propagating NaN
  into the feature vector.

---

## API contract details worth knowing

- **No model → no predictions.** If `models/fatigue_lgbm.pkl` is missing, `/detect` returns 503
  rather than a random score. The API image trains on first boot if the weights are absent.
- **NaN never crosses the boundary.** A single frame is not a window, so `blink_rate` and
  `perclos` are genuinely unknown: `api/schemas.sanitize` maps non-finite floats to `null`.
  A client can then tell "not enough history" from "zero blinks", which a silent `0.0` could not.
- **Uploads are capped** (`MAX_UPLOAD_MB`, default 64) and checked before decoding.
- **base64 is decoded strictly** (`validate=True`): the permissive mode silently drops invalid
  characters, so garbage becomes empty bytes and fails deeper inside OpenCV.
- Blocking OpenCV/LightGBM work runs in a threadpool; `X-Content-Type-Options: nosniff` and
  configurable CORS are applied by middleware.

---

## Configuration

Every tunable lives in `src/config.py::Settings` as an environment-overridable field — the
same object configures the builder, the trainer, the API and the UI. Copy `.env.example` and
edit; the interesting ones:

| variable | default | effect |
|---|---|---|
| `WINDOW_SECONDS` | 6.0 | temporal window |
| `EAR_CLOSED_THRESHOLD` / `EAR_OPEN_THRESHOLD` | 0.20 / 0.26 | raw-EAR hysteresis (blink vs microsleep) |
| `REAR_CLOSED_THRESHOLD` / `REAR_OPEN_THRESHOLD` | 0.65 / 0.78 | baseline-normalised hysteresis |
| `LABEL_CLEAR_FRACTION` | 0.60 | how dominated a window must be to be labelled |
| `RISK_BAND_LOW` / `RISK_BAND_HIGH` | 0.34 / 0.67 | band edges |
| `SUSTAINED_HIGH_SECONDS` / `EVENT_COOLDOWN_SECONDS` | 3.0 / 20.0 | alarm policy |
| `POSE_METHOD` | `geometric` | `geometric` \| `solvepnp` |
| `MONGO_URI` | empty | empty ⇒ SQLite fallback |
| `LINUCB_ALPHA` / `BANDIT_ROUNDS` | 1.0 / 3000 | exploration weight / warm start |
| `MAX_UPLOAD_MB` | 64 | upload guard |

---

## Project layout

```
src/
  config.py            one Settings dataclass + landmark index groups + FEATURES spec
  face_mesh.py         MediaPipe Face Mesh wrapper -> FaceResult (478x3 normalised) or None
  features.py          EAR/MAR/PERCLOS/pose + detect_blinks + TemporalFeatureTracker (REAR)
  video_synth.py       render synthetic drivers + ground-truth schedules
  dataset_builder.py   real pipeline over clips/simulations -> labelled window rows
  train.py             subject-aware search/CV/holdout -> models/
  fatigue_detector.py  runtime glue: bands, smoothing, episodes, absolute-closure net
  recommendations.py   LinUCB + tip pool + context encoding + simulated rewards
  event_logger.py      Mongo -> SQLite -> in-memory fallback chain
  evaluate.py          report + figures, all numbers read from artefacts
api/                   FastAPI app + Pydantic v2 schemas + Dockerfile
app/                   Streamlit dashboard (in-process or API engine) + Dockerfile
tests/test_pipeline.py 61 tests: geometry, windowing, calibration, dataset, training,
                       artefact thresholds, detector bands/isolation/cooldown, LinUCB,
                       event store, every API route via TestClient, @slow stream/CLI
tools/                 build_notebook.py (generates + executes the notebook), smoke_ui.py
docker-compose.yml     mongo:7 → api:8000 → dashboard:8501
notebooks/             fatigue_walkthrough.ipynb (executed outputs)
evaluation/            generated report + figures
```

## Tests

```bash
make test                                     # 61 passed
.venv/bin/python -m pytest -q -m slow          # + full-video stream and CLI paths
.venv/bin/python tools/smoke_ui.py             # drives the dashboard headlessly (0 exceptions)
```

Unit tests build their own tiny datasets in `tmp_path` and never depend on `data/`; the
shipped-artefact tests assert that `models/metrics_summary.json` still meets the targets, so a
regression in training fails CI rather than silently shipping a worse model.

## Known limitations

1. **Synthetic drivers.** Transfer to real faces, real lighting, glasses, beards and dark skin
   tones is untested. The renderer varies ipd / face position / eye baseline / noise but is
   still one generative family.
2. **Two holdout subjects** is the minimum that answers "does it generalise to a new person"
   and the maximum the data allows. The CV interval (± 0.107 F1) is the honest uncertainty.
3. **PERCLOS dominates** (72% of LightGBM gain). A driver wearing sunglasses or looking away
   loses the strongest channel; `face_lost_timeout` and the `face_detected` flag exist so the UI
   can say "I can't see you" instead of reporting low risk.
4. **Simulated tip rewards.** The bandit's convergence is real; whether a 2-minute walk beats
   water for humans is not something this repo can claim.
5. **Calibration window.** A driver who is already drowsy at frame 0 calibrates their baseline
   to a half-shut eye. The absolute-closure net catches the extreme case; the gradual case is a
   genuine miss until the driver opens their eyes.
6. Not medical advice, not a substitute for not driving while tired.

## License

Upstream components keep their own licenses: MediaPipe (Apache-2.0), OpenCV (Apache-2.0),
LightGBM (MIT), scikit-learn (BSD-3), FastAPI/Streamlit (MIT).

Two things in `data/images` are **not** ours and need attention before redistribution:

- `person-frontal-face-webcam-portrait-neut-1..4.jpg` are third-party stock preview images
  pulled during development. They exist only so `notebooks/fatigue_walkthrough.ipynb` §1 can
  show MediaPipe finding 478 landmarks on a *real* human face rather than a render. They are
  preview-licensed, not free-licensed — **delete them and supply your own consented faces**
  (`rm data/images/person-frontal-*.jpg && make dataset` still works: the renderer does not use them).
- `subject*_alert/_drowsy/_asleep.jpg` are keyframes written by `src/video_synth.py`, i.e.
  generated here, of synthetic faces.

No real human subject data was collected for this project, and none of it should be treated as
validated on real drivers.
