#!/usr/bin/env python3
"""Generate and execute ``notebooks/fatigue_walkthrough.ipynb``.

The notebook is *generated*, never hand-written, so it cannot drift from the
source tree: this script owns the cell list, ``nbformat`` guarantees valid JSON,
and ``nbclient`` runs every cell in a real kernel so the stored outputs are the
genuine ones (shipped weights, shipped dataset, this sandbox's 2 CPU cores).

Every API used below was checked against the modules themselves — e.g.
``FaceMeshExtractor.detect`` returns a ``FaceResult`` (or ``None``), and
``TemporalFeatureTracker.update`` takes a ``FrameFeatures``, not a raw vector.

Usage::

    .venv/bin/python tools/build_notebook.py            # generate + execute
    .venv/bin/python tools/build_notebook.py --check    # compile cells only
    .venv/bin/python tools/build_notebook.py --no-exec  # write without running
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "fatigue_walkthrough.ipynb"
KERNEL = "aura"


# --------------------------------------------------------------------------- #
# cells.  Each is one raw triple-quoted string — exactly what you would type.  #
# --------------------------------------------------------------------------- #
BOOTSTRAP = r"""
%matplotlib inline
import sys, pathlib, warnings
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
print("project root:", ROOT)
# %pip install -r ../requirements.txt      # uncomment on a fresh environment
""".strip()

S0 = r"""
import numpy as np, pandas as pd, cv2, json, time, joblib
from src.config import SETTINGS, FEATURES, LEFT_EYE, RIGHT_EYE, MOUTH
from src.train import LABELS_CSV

print("feature vector   %d dims: %s" % (FEATURES.n_features, list(FEATURES.names)))
print("window           %.1fs @ %g fps = %d frames"
      % (SETTINGS.window_seconds, SETTINGS.fps, int(SETTINGS.window_seconds * SETTINGS.fps)))
print("closure hysteresis  close below REAR %.2f, re-open above %.2f (raw EAR thresholds "
      "%.2f / %.2f)"
      % (SETTINGS.rear_closed_threshold, SETTINGS.rear_open_threshold,
         SETTINGS.ear_closed_threshold, SETTINGS.ear_open_threshold))
cf = SETTINGS.label_clear_fraction
print("label rule       drowsy share >= %.2f -> 1 | <= %.2f -> 0 | else ambiguous" % (cf, 1 - cf))
print("risk bands       low < %.2f <= medium < %.2f <= high" % (SETTINGS.risk_band_low, SETTINGS.risk_band_high))
print("event policy     high for %.1fs -> event, cooldown %.1fs"
      % (SETTINGS.sustained_high_seconds, SETTINGS.event_cooldown_seconds))
print("pose method      %s" % SETTINGS.pose_method)
print("artefacts        %s | %s | %s"
      % (SETTINGS.model_path.name, SETTINGS.scaler_path.name, SETTINGS.metrics_path.name))
print("storage          backend=%s sqlite=%s bandit=%s"
      % (SETTINGS.db_backend, SETTINGS.sqlite_path.name, SETTINGS.bandit_state_path.name))
print("dataset          %s" % LABELS_CSV.relative_to(ROOT))
""".strip()

S1A = r"""
from src.face_mesh import FaceMeshExtractor

ext = FaceMeshExtractor(refine_landmarks=True)
print("backend:", ext.backend)

img, shot = None, None
for p in sorted(SETTINGS.images_dir.glob("*.jpg")):
    candidate = cv2.imread(str(p))
    if candidate is None:
        continue
    res = ext.detect(candidate)
    if res is not None and np.isfinite(res.landmarks).all():
        img, shot = candidate, (p, res)
        break
assert shot, "no image with a usable face"
p, res = shot
h, w = img.shape[:2]

print("source image:  %s (%dx%d)" % (p.name, w, h))
print("landmarks:     %s  normalised [x, y, z] in [0, 1]" % (res.landmarks.shape,))
print("bbox:          %s px | area %.0f px^2 | score %.2f | backend %s"
      % (res.bbox, res.area, res.score, res.backend))
print("eye/mouth:     %d left-eye, %d right-eye, %d mouth indices"
      % (len(LEFT_EYE), len(RIGHT_EYE), len(MOUTH)))
print("extractor stats:", ext.stats)
""".strip()

S1B = r"""
# draw the mesh, then highlight exactly the points the feature code reads
annotated = ext.draw(img, res, show_mesh=True)
vis = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB).copy()
for group, colour in ((LEFT_EYE, (255, 60, 60)), (RIGHT_EYE, (60, 160, 255)), (MOUTH, (0, 230, 120))):
    for x, y in res.points(group):
        cv2.circle(vis, (int(x * w), int(y * h)), 2, colour, -1)
cv2.putText(vis, "%d landmarks  %.1f ms" % (res.landmarks.shape[0], ext.stats["last_latency_ms"]),
            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 120), 2, cv2.LINE_AA)

import base64
from IPython.display import Image, display
_, enc = cv2.imencode(".png", cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2)))
b64 = base64.b64encode(enc.tobytes()).decode()      # reused by the API cells below
display(Image(data=enc.tobytes(), width=460))
""".strip()

S1C = r"""
# timing: MediaPipe cost + the geometric features it feeds
from src.features import compute_frame_features

lat = []
for _ in range(60):
    t0 = time.perf_counter()
    r = ext.detect(img)
    lat.append((time.perf_counter() - t0) * 1000)
lat = np.array(lat)
f0 = compute_frame_features(res.landmarks, t=0.0, image_size=(w, h))
print("face mesh on a %dx%d frame: mean %.2f ms | p50 %.2f | p95 %.2f -> %.0f fps headroom"
      % (w, h, lat.mean(), np.median(lat), np.percentile(lat, 95), 1000 / lat.mean()))
print("frame features:", json.dumps(f0.as_dict(), indent=2))
""".strip()

S1D = r"""
# the end-to-end budget, measured on a real clip by the evaluation module
from src.evaluate import benchmark_pipeline

pipe = benchmark_pipeline(SETTINGS.videos_dir / "demo_clip.mp4", joblib.load(SETTINGS.model_path),
                          max_frames=360)
pd.Series({k: v for k, v in pipe.items() if not isinstance(v, list)}).to_frame("value").T
""".strip()

S2A = r"""
from src.features import (eye_aspect_ratio, mouth_aspect_ratio, perclos, detect_blinks,
                          exponential_moving_average, blink_rate_per_minute)

rng = np.random.default_rng(7)
# 1.6s open, 1.6s shut (a blink), open, then 1.2s shut (a microsleep), open
ear_curve = np.concatenate([[0.32] * 40, [0.10] * 40, [0.32] * 15, [0.075] * 30, [0.32] * 40])
ear_curve = ear_curve + rng.normal(0, 0.008, ear_curve.size)
ts = np.arange(ear_curve.size) / SETTINGS.fps
sm = exponential_moving_average(ear_curve, alpha=SETTINGS.ema_alpha)

blinks, microsleeps = detect_blinks(sm, ts)
print("blinks:      %d  %s" % (len(blinks), [(round(b.start_t, 2), round(b.end_t, 2)) for b in blinks]))
print("microsleeps: %d  %s" % (len(microsleeps),
                               [(round(b.start_t, 2), round(b.end_t, 2), round(b.duration_ms)) for b in microsleeps]))
print("raw-ear PERCLOS over the closed run: %.2f" % perclos(sm[55:125], timestamps=ts[55:125]))
print("blink rate: %.1f / min" % blink_rate_per_minute(blinks, elapsed_seconds=ear_curve.size / SETTINGS.fps))
print()
print("eye_aspect_ratio of this frame's left eye: %.3f" % eye_aspect_ratio(res.points(LEFT_EYE)))
print("mouth_aspect_ratio of this frame:          %.3f" % mouth_aspect_ratio(res.landmarks))
""".strip()

S2B = r"""
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.2), constrained_layout=True)
ax[0].plot(ts, sm, lw=1.4, color="#00c896")
ax[0].axhline(SETTINGS.ear_closed_threshold, ls="--", color="#e8564f", lw=1,
              label="close threshold %.2f" % SETTINGS.ear_closed_threshold)
ax[0].axhline(SETTINGS.ear_open_threshold, ls=":", color="#8b96a5", lw=1,
              label="re-open threshold %.2f" % SETTINGS.ear_open_threshold)
for b in blinks:
    ax[0].axvspan(b.start_t, b.end_t, color="#24405e", alpha=0.8)
for b in microsleeps:
    ax[0].axvspan(b.start_t, b.end_t, color="#e8564f", alpha=0.5)
ax[0].set_title("smoothed EAR - blue = blink, red = microsleep")
ax[0].set_xlabel("seconds")
ax[0].legend(fontsize=7)

pitch_curve = 6 + 26 / (1 + np.exp(-(np.arange(sm.size) - 70) / 12))
ax[1].plot(ts, pitch_curve, color="#2f81f7", label="head pitch (deg)")
ax[1].plot(ts, sm * 100, color="#00c896", ls=":", label="EAR x100")
ax[1].set_title("two independent channels: posture lags eyelid closure")
ax[1].set_xlabel("seconds")
ax[1].legend(fontsize=8)
plt.show()
print("Hysteresis is why this works: without a separate re-open threshold, a slow eyelid roll")
print("that hovers on the boundary would be counted as a dozen blinks.")
""".strip()

S2C = r"""
from src.features import head_pose, head_pose_geometric, head_pose_solvepnp

print("geometric pitch/yaw/roll:", np.round(head_pose_geometric(res.landmarks), 2).tolist())
print("solvePnP  pitch/yaw/roll:", np.round(head_pose_solvepnp(res.landmarks, (w, h)), 2).tolist())
print("head_pose(method='auto'): ", np.round(head_pose(res.landmarks, (w, h), method="auto"), 2).tolist())
print()
print("The geometric estimator is the default (SETTINGS.pose_method='%s'): it needs no camera" % SETTINGS.pose_method)
print("intrinsics and never fails. solvePnP is kept as a cross-check, but cv2.solvePnPRansac")
print("can legitimately return no pose for a flat synthetic mesh - a detector must not inherit")
print("that fragility, so a failure returns NaN and is excluded rather than propagated.")
""".strip()

S3A = r"""
from src.features import TemporalFeatureTracker
from src.dataset_builder import SyntheticFace

print("Two problems, one fix:")
print("  1. EAR 0.20 is a blink *or* a microsleep -> you need a window, not a frame.")
print("  2. resting EAR varies ~2x between people -> an absolute threshold cannot transfer.")
print()
print("TemporalFeatureTracker answers both by self-calibrating to the session:")
print("  REAR = smoothed EAR / p%.0f EAR over the first %.1fs"
      % (100 * SETTINGS.ear_baseline_quantile, SETTINGS.baseline_sample_seconds))
print()

for who, eye_open in (("narrow-eyed driver", 0.24), ("wide-eyed driver", 0.38)):
    tr = TemporalFeatureTracker()
    face = SyntheticFace(rng=np.random.default_rng(4), eye_baseline=eye_open)
    for i in range(200):                      # 8 s of talking, eyes open
        tr.update(compute_frame_features(face.render(ear=eye_open, noise=0.002), t=i / SETTINGS.fps))
    half_shut = eye_open * 0.45
    rear_at_half_shut = half_shut / tr.ear_baseline
    print("%-19s raw EAR %.2f open -> baseline %.3f | same face at %.2f raw gives REAR %.2f"
          % (who, eye_open, tr.ear_baseline, half_shut, rear_at_half_shut))
print("=> two different faces, one comparable fatigue signal.")
""".strip()

S3B = r"""
tr = TemporalFeatureTracker()
face = SyntheticFace(rng=np.random.default_rng(11))
for i in range(200):
    tr.update(compute_frame_features(face.render(ear=0.34, pitch=2, noise=0.002), t=i / SETTINGS.fps))
print("after 8 s of alert driving:", json.dumps({k: round(v, 4) for k, v in tr.diagnostics().items()}))
print("calibrated:", tr.calibrated, "| window:", FEATURES.to_dict(np.round(tr.window_vector(), 4)))

for i in range(200, 240):                    # 1.6 s with the eye shut
    tr.update(compute_frame_features(face.render(ear=0.06, pitch=9, noise=0.002), t=i / SETTINGS.fps))
v = tr.window_vector()
print()
print("after 1.6 s of closure -> perclos %.2f | ear_min %.2f | microsleeps %d | longest %.0f ms"
      % (v[3], v[1], len(tr.microsleeps),
         max([b.duration_ms for b in tr.microsleeps], default=0)))
print()
print("session summary (this dict is what /stream returns as feature_summary):")
json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in tr.summary().items()}, indent=2) and None
for k, val in tr.summary().items():
    print("   %-22s %s" % (k, round(val, 4) if isinstance(val, float) else val))
""".strip()

S4A = r"""
from src.dataset_builder import build_rows, report_balance, SimulatedSession, SIM_STATE_PARAMS

df = pd.read_csv(LABELS_CSV)
print("%d windows | %d subjects | %d sessions | %d sources"
      % (len(df), df["subject"].nunique(), df["session"].nunique(), df["source"].nunique()))
print()
df.head()
""".strip()

S4B = r"""
print("label-decidable: %d / %d windows (%.1f%%)"
      % (int(df["decidable"].sum()), len(df), 100 * df["decidable"].mean()))
print("the rest straddle an alert->drowsy transition, where no label is correct.")
print()
pd.crosstab(df["source"], df["label"], margins=True)
""".strip()

S4C = r"""
metrics = json.loads(SETTINGS.metrics_path.read_text())
print("labelling rule (recorded by the trainer, not folklore):")
print("  ", metrics["dataset"]["labelling_rule"])
print()
print("window-level feature means, decidable windows only:")
df[df["decidable"] == 1].groupby("label")[list(FEATURES.names)].mean().round(3).T
""".strip()

S4D = r"""
# what a rendered clip actually is: an explicit ground-truth schedule
sched = pd.read_csv(SETTINGS.videos_dir / "demo_clip_schedule.csv")
print("demo_clip.mp4 segments (state is known per frame, so the window label is derived, not guessed):")
display(sched.head(12))
print()
print("Simulated sessions are cheaper and add *people* (the holdout must be person-disjoint):")
sim = SimulatedSession(subject="nb-demo", seconds=30, fps=SETTINGS.fps,
                       rng=np.random.default_rng(1), fatigue_onset=0.3, drowsy_duty=0.5)
states = pd.Series([sim.state_at(t / SETTINGS.fps) for t in range(int(30 * SETTINGS.fps))])
print("  ", states.value_counts().to_dict(), "| cycle", sim.cycle_seconds, "s")
print("  state parameters:", json.dumps(SIM_STATE_PARAMS["alert"], indent=None)[:180], "...")
""".strip()

S4E = r"""
import matplotlib.pyplot as plt

dec = df[df["decidable"] == 1]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.3), constrained_layout=True)
for a, col in zip(ax, ("perclos", "blink_rate", "pitch")):
    for lab, colour in ((0, "#00c896"), (1, "#e8564f")):
        a.hist(dec.loc[dec["label"] == lab, col], bins=25, alpha=0.6, color=colour,
               label=["alert", "drowsy"][lab])
    a.set_title(col)
    a.legend(fontsize=8)
ax[0].set_ylabel("windows")
plt.show()
print("Separability comes from the temporal features (perclos, blink_rate) plus posture.")
print("Note the long left tail of blink_rate for drowsy windows - that is the signal, not noise.")
""".strip()

S5A = r"""
pipeline = joblib.load(SETTINGS.model_path)
print("fatigue_lgbm.pkl is the complete pipeline, so a deployment cannot forget the scaler:")
print(pipeline)
print()
print("best params:", json.dumps(metrics["search"]["best_params"]))
print("deployed threshold: %.2f" % metrics["evaluation"]["threshold"])
print("trained in %.1fs | algorithm %s | window %.1fs | pose %s"
      % (metrics["training"]["seconds"], metrics["training"]["algorithm"],
         metrics["training"]["window_seconds"], metrics["training"]["pose_method"]))
print("artefact note:", metrics["artifacts"]["note"])
""".strip()

S5B = r"""
from src.train import load_dataset

df_all = load_dataset()
hold = list(metrics["evaluation"]["holdout_subjects"])
train_subj = sorted(set(df_all["subject"]) - set(hold))
print("split strategy:  %s" % metrics["holdout"]["strategy"])
print("train subjects:  %s  (%d windows)" % (train_subj, len(df_all[df_all["subject"].isin(train_subj)])))
print("holdout subjects:%s  (%d windows, %d decidable)"
      % (hold, metrics["holdout"]["test_rows"],
         int(df_all[(df_all["subject"].isin(hold)) & (df_all["decidable"] == 1)].shape[0])))
print("labelling:       %s" % metrics["dataset"]["labelling_rule"])
""".strip()

S5C = r"""
ho = metrics["holdout"]["metrics"]
cm = ho["confusion"]
cv = metrics["cv"]
st = metrics["holdout"]["stress_metrics_all_windows"]

rows = []
for name, m in (("5-fold subject-aware CV", {k: v["mean"] for k, v in cv.items() if isinstance(v, dict)}),
                ("holdout - unseen people (decidable)", ho),
                ("holdout - ALL windows (stress)", st)):
    rows.append({"evaluation": name, "accuracy": round(m["accuracy"], 3),
                 "precision": round(m["precision"], 3), "recall": round(m["recall"], 3),
                 "F1": round(m["f1"], 3), "ROC-AUC": round(m["roc_auc"], 3),
                 "log_loss": round(m["log_loss"], 3)})
res = pd.DataFrame(rows).set_index("evaluation")
res.columns = pd.MultiIndex.from_product([res.columns, [""]]) if False else res.columns
res
""".strip()

S5D = r"""
print("CV spread across folds (one fold can be a hard subject pair):")
for k, v in metrics["cv"].items():
    if isinstance(v, dict):
        print("   %-12s %.3f +/- %.3f" % (k, v["mean"], v["std"]))
print()
print("The headline is the *holdout*, not the CV mean: a 2-person holdout is the only")
print("measurement that cannot leak. And the stress row is the honest one to quote to a")
print("stakeholder, because a real alarm has to fire during the transition, not after it.")
print()
print("   headline  F1 %.3f  ROC-AUC %.3f   (%d windows, %d unseen people)"
      % (ho["f1"], ho["roc_auc"], metrics["holdout"]["test_rows"],
         len(metrics["evaluation"]["holdout_subjects"])))
print("   stress    F1 %.3f  ROC-AUC %.3f   (%d windows including transitions)"
      % (st["f1"], st["roc_auc"], st["rows"]))
print()
print("confusion (headline): TN %d FP %d FN %d TP %d" % (cm["tn"], cm["fp"], cm["fn"], cm["tp"]))
print("per source:", {k: round(v["f1"], 3) for k, v in metrics["holdout"]["by_source"].items()},
      "-> the model is not relying on one data source")
""".strip()

S5E = r"""
from src.train import choose_holdout_subjects, cross_validate, build_pipeline, score, BASELINE_EAR_THRESHOLD

print("Why subject-disjoint, and why the split is chosen rather than random:")
picked = choose_holdout_subjects(df_all, n_groups=2, seed=SETTINGS.seed)
print("   deterministic pick with seed=%d -> %s" % (SETTINGS.seed, picked))
for s in picked:
    g = df_all[df_all["subject"] == s]
    print("      %-9s %4d windows | %5.1f%% drowsy | %5.1f%% decidable | raw EAR p50 %.3f"
          % (s, len(g), 100 * g["label"].mean(), 100 * g["decidable"].mean(), g["ear_raw"].median()))
""".strip()

S5F = r"""
from src.train import baseline_predict
from src.features import TemporalFeatureTracker as _T

bl = metrics["baseline_threshold_rule"]
b = bl["metrics"]
print("baseline rule:", bl["description"])
print("   rule-based  F1 %.3f  precision %.3f  recall %.3f  AUC %.3f"
      % (b["f1"], b["precision"], b["recall"], b["roc_auc"]))
print("   LightGBM    F1 %.3f  precision %.3f  recall %.3f  AUC %.3f"
      % (ho["f1"], ho["precision"], ho["recall"], ho["roc_auc"]))
print("   delta        %+.3f F1   %+.3f AUC (and %+.3f F1 on the stress set)"
      % (bl["delta_f1"], bl["delta_roc_auc"], bl["stress_delta_f1"]))
print()
print("The rule reaches recall %.2f by flagging almost everything (precision %.2f): a single"
      % (b["recall"], b["precision"]))
print("low-EAR frame is enough, so it cannot tell a 120 ms blink from a 2 s eyelid droop.")
print("Absolute EAR is also person-dependent - it is the same failure the REAR calibration fixes.")
""".strip()

S5G = r"""
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.calibration import calibration_curve

X_te = df_all[df_all["subject"].isin(metrics["evaluation"]["holdout_subjects"])][list(FEATURES.names)]
y_te = df_all[df_all["subject"].isin(metrics["evaluation"]["holdout_subjects"])]["label"].to_numpy(int)
proba = pipeline.predict_proba(X_te)[:, 1]

fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), constrained_layout=True)
pd.Series(metrics["feature_importance_gain"], dtype=float).sort_values().plot.barh(ax=ax[0], color="#00c896")
ax[0].set_title("LightGBM gain by feature")

fpr, tpr, _ = roc_curve(y_te, proba)
ax[1].plot(fpr, tpr, color="#2f81f7", lw=2, label="AUC %.3f" % auc(fpr, tpr))
ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
ax[1].set_xlabel("false positive rate"); ax[1].set_ylabel("true positive rate")
ax[1].set_title("ROC - unseen people"); ax[1].legend()

frac_pos, mean_pred = calibration_curve(y_te, proba, n_bins=10, strategy="quantile")
ax[2].plot(mean_pred, frac_pos, "o-", color="#2f81f7", label="model")
ax[2].plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
ax[2].set_xlabel("predicted P(drowsy)"); ax[2].set_ylabel("observed rate")
ax[2].set_title("reliability - unseen people"); ax[2].legend(fontsize=8)
plt.show()
print("Reliability matters more than AUC for an alerting product: if the model says 0.8,")
print("it had better be wrong about 20%% of the time. Precision/recall alone cannot see that.")
""".strip()

S5H = r"""
abl = metrics["ablation"]
rows = [{"feature set": "full (%d)" % FEATURES.n_features, "F1": round(ho["f1"], 3),
         "ROC-AUC": round(ho["roc_auc"], 3)},
        {"feature set": "EAR only (%d)" % 1, "F1": round(abl["ear_only"]["f1"], 3),
         "ROC-AUC": round(abl["ear_only"]["roc_auc"], 3)},
        {"feature set": "no temporal (%d)" % 5, "F1": round(abl["no_temporal"]["f1"], 3),
         "ROC-AUC": round(abl["no_temporal"]["roc_auc"], 3)}]
pd.DataFrame(rows).set_index("feature set")
""".strip()

S6A = r"""
from src.fatigue_detector import FatigueDetector

det = FatigueDetector(auto_webhook=False)
print(json.dumps(det.stats, indent=2))

cap = cv2.VideoCapture(str(SETTINGS.videos_dir / "demo_clip.mp4"))
fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
sid, frames, events, ticks = "nb-live", [], [], []
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t0 = time.perf_counter()
    d = det.process_frame(frame, t=i / fps, session_id=sid)
    ticks.append((time.perf_counter() - t0) * 1000)
    frames.append((i / fps, d.risk_score, d.smoothed_score, d.risk_band, d.sustained_seconds,
                   d.face_detected, d.latency_ms, d.event))
    i += 1
cap.release()
det.forget_session(sid)

tl = pd.DataFrame(frames, columns=["t", "risk", "smoothed", "band", "held", "face", "latency_ms", "event"])
events = [e for e in tl["event"] if e]
print("frames %d | %.1f s of video in %.2f s -> median %.1f ms/frame | mean smoothed risk %.3f"
      % (len(tl), tl.t.max(), sum(ticks) / 1000, np.median(ticks), tl.smoothed.mean()))
print("band counts:", tl.band.value_counts().to_dict())
print("events logged: %d" % len(events))
print(tl[["t", "risk", "smoothed", "band", "held", "latency_ms"]].describe().loc[["mean", "50%", "max"]].round(3))
""".strip()

S6B = r"""
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(11.5, 3.8), constrained_layout=True)
ax.plot(tl.t, tl.risk, lw=0.9, color="#8b96a5", label="frame score")
ax.plot(tl.t, tl.smoothed, lw=1.8, color="#e8564f", label="smoothed score")
ax.axhline(SETTINGS.risk_band_high, ls="--", color="#8b96a5", lw=1,
           label="high band %.2f" % SETTINGS.risk_band_high)
ax.fill_between(tl.t, 0, tl.smoothed, where=(tl.smoothed >= SETTINGS.risk_band_high),
                color="#e8564f", alpha=0.16)
for e in events:
    ax.axvline(e["timestamp"], color="#2f81f7", alpha=0.5, lw=0.9)
ax.set_xlabel("seconds"); ax.set_ylabel("risk score"); ax.set_ylim(0, 1.03)
ax.set_title("live risk over demo_clip.mp4 - %d logged events (blue)" % len(events))
ax.legend(fontsize=8, ncol=3)
plt.show()
print("The raw per-frame score (grey) would alarm constantly. Smoothing plus a")
print("%.0fs sustained requirement plus a %.0fs cooldown is what makes one microsleep" %
      (SETTINGS.sustained_high_seconds, SETTINGS.event_cooldown_seconds))
print("raise exactly one alarm instead of sixty.")
""".strip()

S6C = r"""
pd.DataFrame(events).drop(columns=["features"]).head(6) if events else "no events in this clip"
""".strip()

S7A = r"""
from src.recommendations import LinUCB, tip_pool, encode_context, context_from_detector_features, TIP_POOL

pool = tip_pool()
print("arms: %d | context dim: %d | alpha: %.2f" % (len(pool), len(pool[0].affinity), SETTINGS.linucb_alpha))
pd.DataFrame([{"arm": i, "tip_id": t.tip_id, "title": t.title, "category": t.category,
               "duration_s": t.duration_s, "affinity vector": t.affinity}
              for i, t in enumerate(pool)])
""".strip()

S7B = r"""
bandit = LinUCB(dim=len(pool[0].affinity), alpha=SETTINGS.linucb_alpha, seed=SETTINGS.seed)
summary = bandit.warm_start(rounds=SETTINGS.bandit_rounds, seed=SETTINGS.seed)
print(json.dumps(summary, indent=2))
print()
pd.DataFrame(bandit.policy_table())
""".strip()

S7C = r"""
import matplotlib.pyplot as plt

curve = np.array(bandit.regret_curve, dtype=float)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.4), constrained_layout=True)
ax[0].plot(np.arange(1, len(curve) + 1) * 25, curve, color="#2f81f7", lw=1.4)
ax[0].set_title("cumulative regret (sampled every 25 rounds)")
ax[0].set_xlabel("rounds")
inc = np.diff(np.concatenate([[0.0], curve]))
ax[1].plot(np.arange(1, len(inc) + 1) * 25, inc, color="#00c896", lw=1.4)
ax[1].set_title("regret incurred per 25-round block")
ax[1].set_xlabel("rounds")
plt.show()
print("early mean %.4f/round -> late mean %.4f/round | decreasing: %s"
      % (inc[: max(1, len(inc) // 10)].mean(), inc[-max(1, len(inc) // 10):].mean(),
         summary["decreasing"]))
print("Sub-linear cumulative regret is the claim: the bandit is still exploring, but each")
print("round costs less than the last. Regret is measurable here only because the simulated")
print("driver has a known affinity vector - with real users you get the click, not the truth.")
""".strip()

S7D = r"""
x = encode_context(risk=0.82, perclos=0.61, blink_rate=4.0, eye_openness=0.35, pitch=14.0,
                   time_of_day=23.5, session_length_min=95)
rec = bandit.recommend(x, top_k=3)
print("context vector:", np.round(x, 3).tolist())
print()
print("chosen: %s (%s)" % (rec.title, rec.tip_id))
print("   score %.3f | expected reward %.3f +/- %.3f | confidence %.2f"
      % (rec.score, rec.expected_reward, rec.uncertainty, rec.confidence))
print("   ranking:")
for r in rec.ranking:
    print("      %-32s %s" % (r.get("title", r.get("tip_id")), round(r.get("ucb", r.get("score", 0)), 3)))
print()
ucb, mean, unc = bandit.scores(x)
print("arm means:      ", np.round(mean, 3).tolist())
print("arm uncertainty:", np.round(unc, 3).tolist())
print()
print("A detector feature dict works directly - no manual encoding at the call site:")
print("  ", context_from_detector_features({"risk": 0.8, "perclos": 0.6, "blink_rate": 4.0,
                                            "ear": 0.35, "pitch": 14.0},
                                           time_of_day=23.5, session_length_min=95).round(3).tolist())
""".strip()

S8A = r"""
from fastapi.testclient import TestClient
from api.main import app

with TestClient(app) as c:
    print("GET  /        ", c.get("/").json()["name"], "|", len(c.get("/").json()["endpoints"]), "endpoints")
    hb = c.get("/health").json()
    print("GET  /health  ", hb["status"], "| model_loaded", hb["model_loaded"],
          "| backend", hb["db_backend"], "| events", hb["events_stored"])
    d = c.post("/detect", json={"image_b64": b64, "session_id": "nb", "return_annotated": True}).json()
    print("POST /detect  ", "risk %.3f band %s face %s %.1f ms"
          % (d["risk_score"], d["risk_band"], d["face_detected"], d["latency_ms"]))
    # blink_rate comes back as null: one frame is not a window, and the API says so
    # instead of inventing a rate (see api/schemas.finite_or_none).
    print("              features:", {k: (round(v, 3) if isinstance(v, (int, float)) else v)
                                     for k, v in d["features"].items()})
    t = c.post("/recommend", json={"context": {"risk": 0.82, "perclos": 0.6, "blink_rate": 4.0,
                                               "eye_openness": 0.35, "pitch": 14.0,
                                               "time_of_day": 23.5, "session_length_min": 95},
                                   "session_id": "nb", "top_k": 2}).json()
    print("POST /recommend", t["title"], "| round", t["round"])
    f = c.post("/feedback", json={"arm": t["arm"], "risk_before": 0.82, "risk_after": 0.41,
                                  "session_id": "nb"}).json()
    print("POST /feedback ", "reward %.3f -> arm %s, %d rounds total"
          % (f["reward"], f["arm"], f["total_rounds"]))
    print("GET  /tips    ", len(c.get("/tips").json()), "tips")
    print("GET  /bandit  ", c.get("/bandit").json()["algorithm"])
    ev = c.get("/events", params={"limit": 5}).json()
    print("GET  /events  ", ev["count"], "events | backend", ev["backend"])
    print()
    print("validation errors are real, not silent defaults:")
    for label, kw in (("no image at all", {"json": {}}),
                      ("not base64", {"json": {"image_b64": "!!!!"}}),
                      ("unknown field", {"json": {"image_b64": b64, "bogus": 1}}),
                      ("max_frames out of range", {"files": {"file": ("x.mp4", b"no", "video/mp4")},
                                                   "params": {"max_frames": 99999}})):
        rr = c.post("/detect" if "max_frames" not in label else "/stream", **kw)
        print("   %-24s -> %s  %s" % (label, rr.status_code, json.dumps(rr.json())[:80]))
""".strip()

S8B = r"""
with TestClient(app) as c:
    video = (SETTINGS.videos_dir / "demo_clip.mp4").read_bytes()
    s = c.post("/stream", files={"file": ("demo_clip.mp4", video, "video/mp4")},
               params={"session_id": "nb-stream", "max_frames": 150, "sample_every": 2}).json()
    su = s["summary"]
    print("POST /stream -> %d frames | %d with face | %.1fs video | mean risk %.3f | max %.3f"
          % (su["frames"], su["frames_with_face"], su["duration_seconds"], su["mean_risk"], su["max_risk"]))
    print("   bands:", su["band_counts"], "| high-risk %.1fs | %.1f ms/frame | %.1f fps sustained"
          % (su["high_seconds"], su["mean_latency_ms"], su["fps"]))
    print("   events:", len(s["events"]), "| timeline points:", len(s["timeline"]))
    print("   top tip:", s["tips"][0]["title"] if s["tips"] else "-")
    print("   feature summary keys:", sorted(s["feature_summary"])[:8])
""".strip()

S8C = r"""
print("endpoint inventory:")
for r in app.routes:
    if hasattr(r, "methods") and not r.path.startswith(("/openapi", "/docs", "/redoc")):
        print("   %-9s %-22s %s" % (",".join(sorted(m for m in r.methods if m != "HEAD")),
                                    r.path, (r.summary or "").strip()[:60]))
print()
print("OpenAPI schema is generated from api/schemas.py (Pydantic v2), so the request and")
print("response shapes above are the same ones the /docs page renders and the Streamlit")
print("client depends on.")
""".strip()


def build_cells() -> list:
    C: list = []
    md = lambda t: C.append(nbf.v4.new_markdown_cell(t.strip("\n")))  # noqa: E731
    code = lambda src: C.append(nbf.v4.new_code_cell(src.strip("\n")))  # noqa: E731

    md("""
# AURA — real-time driver fatigue detection, end to end

Every stage of the pipeline, executed live:

**MediaPipe Face Mesh → geometric features (EAR, PERCLOS, head pose) → temporal
windows → LightGBM risk score → LinUCB contextual bandit for wellness tips →
FastAPI / Streamlit.**

No number below is hand-typed: they are read from `data/labels/features.csv`,
`models/metrics_summary.json` and `models/fatigue_lgbm.pkl`, or measured in the
cell. Regenerate with `python tools/build_notebook.py`.

> Read `README.md` "What is real and what is simulated" before quoting any of
> this — the faces are synthetic renders and the tip rewards are simulated.
""")

    md("## 0 · Setup — where every threshold lives\n\n"
       "`src/config.py` is a single frozen `@dataclass` with environment overrides, so the "
       "same object configures the dataset builder, the trainer, the API and the dashboard. "
       "Two fields matter most below: `label_clear_fraction` (how dominated a window must be "
       "to earn a label at all) and `risk_band_high` (what we call high risk).")
    code(BOOTSTRAP)
    code(S0)

    md("## 1 · MediaPipe Face Mesh on a real frame\n\n"
       "`src/face_mesh.py` wraps `mp.solutions.face_mesh` (the legacy Face Mesh solution, "
       "deliberately pinned — see the README) behind one honest type: `FaceResult` carries "
       "`(478, 3)` normalised landmarks, or `None`. Indices the backend cannot estimate are "
       "`NaN`, never a fabricated 0.")
    code(S1A)
    code(S1B)
    md("### 1b · Measured cost on this 2-core sandbox")
    code(S1C)
    code(S1D)

    md("## 2 · Geometric features from the mesh\n\n"
       "There is no learned detector for the symptoms themselves — only ratios of known "
       "landmark distances, which is what keeps the pipeline in the ~10 ms/frame range on a "
       "CPU.\n\n"
       "| feature | definition | rises when |\n"
       "|---|---|---|\n"
       "| `ear` | mean vertical/horizontal eye-width ratio (**REAR**, baseline-corrected, inside the tracker) | the eye closes |\n"
       "| `ear_min` | worst REAR in the window | any partial closure |\n"
       "| `blink_rate` | blinks/min over the window, from hysteresis crossings | the driver is alert |\n"
       "| `perclos` | fraction of the window below the closure threshold | eyes stay closed |\n"
       "| `pitch` | head-down angle, relative to this driver's upright baseline | the head droops |\n"
       "| `yaw` / `roll` | head rotation | drifting / nodding |\n"
       "| `mar` | mouth aspect ratio | the mouth opens (yawn) |")
    code(S2A)
    code(S2B)
    code(S2C)

    md("## 3 · Temporal aggregation and per-driver self-calibration\n\n"
       "A single frame says almost nothing, and resting eye openness varies by roughly 2× "
       "between people. `TemporalFeatureTracker` is the only place that state lives: one "
       "instance per session, a rolling window, and a baseline learned from the driver in "
       "front of the camera.")
    code(S3A)
    code(S3B)

    md("## 4 · Building the labelled dataset\n\n"
       "`src/video_synth.py` renders synthetic drivers with complete ground truth — it knows "
       "the eye-openness state at every frame — and `src/dataset_builder.py` runs the **real** "
       "MediaPipe pipeline over those frames, then labels each 6 s window by how much of it "
       "was drowsy. Simulated sessions add more *people*, which is what makes a "
       "person-disjoint holdout possible. Rebuild everything with `make demo-data`.")
    code(S4A)
    code(S4B)
    code(S4C)
    code(S4D)
    code(S4E)

    md("## 5 · LightGBM: does it generalise to a *new person*?\n\n"
       "Random cross-validation would be meaningless here: rows from the same driver would "
       "land in both folds. Everything is **subject-aware** — `StratifiedGroupKFold` grouped "
       "on `subject` for CV, and two completely unseen people for the headline numbers.")
    code(S5A)
    code(S5B)
    code(S5C)
    code(S5D)
    md("### 5a · The split is chosen, not random")
    code(S5E)
    md("### 5b · Against the hand-coded rule")
    code(S5F)
    md("### 5c · ROC, importances and calibration")
    code(S5G)
    md("### 5d · Ablations — which features earn their place")
    code(S5H)

    md("## 6 · Live session, frame by frame\n\n"
       "`src/fatigue_detector.py` is the runtime glue: one tracker per session (two drivers "
       "never share a calibration), smoothed risk, three bands, and hysteresis plus a cooldown "
       "so one microsleep raises **one** alarm.")
    code(S6A)
    code(S6B)
    code(S6C)

    md("## 7 · LinUCB: which wellness tip actually works?\n\n"
       "`src/recommendations.py` implements the contextual-bandit recommender from the "
       "original prototype — ridge-regularised linear rewards per arm, "
       "$\\text{UCB}_a = x^\\top\\theta_a + \\alpha\\sqrt{x^\\top A_a^{-1} x}$ — over a "
       "7-dimensional driver context. Unlike the prototype it also knows the simulated "
       "driver's true affinity vector, so regret is measured rather than assumed.")
    code(S7A)
    code(S7B)
    code(S7C)
    code(S7D)

    md("## 8 · Serving\n\n"
       "`api/main.py` exposes the FastAPI routes and **refuses to answer `/detect` when the "
       "weights are missing** — a silently-random score is the worst failure mode for a safety "
       "feature. `app/streamlit_app.py` is the dashboard; it can run the same pipeline "
       "in-process or call this API over HTTP.")
    code(S8A)
    code(S8B)
    code(S8C)

    md("""
## Wrap-up

| stage | module | evidence in this notebook |
|---|---|---|
| mesh | `src/face_mesh.py` | §1: 478 landmarks, single-digit ms on CPU |
| features | `src/features.py` | §2: EAR / MAR / PERCLOS / pose from landmarks |
| windowing | `src/features.py` | §3: rolling windows + REAR self-calibration |
| dataset | `src/video_synth.py`, `src/dataset_builder.py` | §4: ground-truth windows, 9 subjects |
| model | `src/train.py` | §5: unseen-person F1/AUC, ablation, reliability |
| runtime | `src/fatigue_detector.py` | §6: frame-by-frame risk, sustained-event logic |
| tips | `src/recommendations.py` | §7: LinUCB regret curve |
| serve | `api/main.py`, `app/streamlit_app.py` | §8: every route via TestClient |

The numbers are **subject-disjoint**, which is the part that matters: a driver the model
has never seen is the only driver you are actually deploying to.
""")
    return C


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-exec", action="store_true", help="write the notebook without running it")
    ap.add_argument("--check", action="store_true", help="only compile every cell")
    ap.add_argument("--out", default=str(NB_PATH))
    args = ap.parse_args(argv)

    nb = nbf.v4.new_notebook()
    nb.cells = build_cells()
    nb.metadata = {
        "kernelspec": {"name": KERNEL, "display_name": "AURA (project venv)", "language": "python"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.check:
        bad = 0
        for i, c in enumerate(nb.cells):
            if c.cell_type != "code":
                continue
            try:
                compile(c.source, "<cell %d>" % i, "exec")
            except SyntaxError as exc:
                bad += 1
                print("cell %d: %s (line %s)" % (i, exc.msg, exc.lineno))
        print("%d cells, %d with syntax errors" % (len(nb.cells), bad))
        return 1 if bad else 0

    out.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print("wrote %s (%d cells)" % (out, len(nb.cells)))
    if args.no_exec:
        return 0

    from nbclient import NotebookClient

    try:
        NotebookClient(nb, kernel_name=KERNEL, timeout=1800,
                       resources={"metadata": {"path": str(out.parent)}}).execute()
    except Exception as exc:  # noqa: BLE001
        print("execution failed: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        nbf.write(nb, out)
        return 1

    nbf.write(nb, out)
    n_out = sum(len(c.get("outputs", [])) for c in nb.cells)
    print("executed OK - %d outputs stored in %s" % (n_out, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
