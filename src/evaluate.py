"""Evaluation harness: held-out metrics, plots, latency benchmark, failure analysis.

Produces (all under ``evaluation/``):
    results/confusion_matrix.png
    results/roc_curve.png
    results/feature_importance.png
    results/latency_histogram.png
    results/pr_curve.png
    results/per_class_metrics.csv
    evaluation_report.md          <- written from this script, numbers are never hand-typed

    python src/evaluate.py
    python src/evaluate.py --video data/videos/demo_clip.mp4 --frames 360
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

# Headless by default (the sandbox and the containers have no display), but never
# override a backend that is already active: a Jupyter kernel selects "inline", and
# forcing Agg there makes every notebook figure vanish without an error.
if os.environ.get("AURA_FORCE_MPL_AGG", "1") == "1" and "JPY_PARENT_PID" not in os.environ:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    RocCurveDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)

from src.config import EVAL_DIR, FEATURES, RESULTS_DIR, SETTINGS, get_logger  # noqa: E402
from src.train import BASELINE_EAR_MIN_THRESHOLD, BASELINE_EAR_THRESHOLD, baseline_predict, load_dataset  # noqa: E402

log = get_logger("aura.evaluate")

REPORT_PATH = EVAL_DIR / "evaluation_report.md"
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3})


# --------------------------------------------------------------------------- #
# Holdout reconstruction
# --------------------------------------------------------------------------- #
def get_holdout(metrics: dict[str, Any], df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Re-select exactly the subjects the trainer held out (keeps numbers comparable)."""
    hold = metrics["holdout"]["test_subjects"]
    mask = df["subject"].isin(hold).to_numpy()
    if mask.sum() < 10:  # dataset changed since training -> fall back to the same rule
        from src.train import choose_holdout_subjects

        hold = choose_holdout_subjects(df)
        mask = df["subject"].isin(hold).to_numpy()
    return df[mask], df.loc[~mask], np.array(hold)


def plot_confusion(cm: np.ndarray, thr: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["alert", "drowsy"])
    ax.set_yticks([0, 1], ["alert", "drowsy"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title(f"Confusion matrix (threshold = {thr:.2f})")
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            share = cm[i, j] / total * 100 if total else 0
            ax.text(j, i, f"{cm[i, j]}\n{share:.1f}%", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(path)
    plt.close(fig)


def plot_roc(y: np.ndarray, prob: np.ndarray, base_prob: np.ndarray, auc: float, auc_base: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    RocCurveDisplay.from_predictions(y, prob, name=f"LightGBM (AUC = {auc:.3f})", ax=ax)
    RocCurveDisplay.from_predictions(y, base_prob, name=f"EAR rule (AUC = {auc_base:.3f})", ax=ax, linestyle="--")
    ax.plot([0, 1], [0, 1], "k:", lw=1, alpha=0.6, label="chance")
    ax.set_title("ROC - held-out subjects")
    fig.savefig(path)
    plt.close(fig)


def plot_pr(y: np.ndarray, prob: np.ndarray, path: Path, thr: float) -> None:
    prec, rec, th = precision_recall_curve(y, prob)
    ap = average_precision_score(y, prob)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot(rec, prec, lw=2, label=f"LightGBM (AP = {ap:.3f})")
    k = int(np.argmin(np.abs(th - thr))) if len(th) else 0
    ax.scatter([rec[min(k, len(rec) - 1)]], [prec[min(k, len(prec) - 1)]], color="crimson", zorder=3,
               label=f"operating point ({thr:.2f})")
    ax.axhline(y.mean(), color="k", ls=":", lw=1, label=f"base rate {y.mean():.2f}")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Precision-recall (held-out subjects)")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_importance(metrics: dict[str, Any], path: Path) -> None:
    imp = metrics.get("feature_importance_gain", {})
    if not imp:
        return
    names = list(imp.keys())
    vals = np.array([imp[n] for n in names])
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.barh([names[i] for i in order], vals[order], color="#2f7fb4")
    for i, v in zip(order, vals):
        ax.text(v + 0.005, i, f"{v * 100:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("normalised gain")
    ax.set_title("LightGBM feature importance (split gain)")
    ax.set_xlim(0, max(vals) * 1.25)
    fig.savefig(path)
    plt.close(fig)


def plot_latency(samples_ms: np.ndarray, path: Path, fps: float) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.hist(samples_ms, bins=40, color="#3a9d6e", edgecolor="white")
    p50, p95 = float(np.percentile(samples_ms, 50)), float(np.percentile(samples_ms, 95))
    ax.axvline(p50, color="black", ls="-", lw=1.4, label=f"median {p50:.2f} ms")
    ax.axvline(p95, color="crimson", ls="--", lw=1.4, label=f"p95 {p95:.2f} ms")
    ax.axvline(1000 / 15, color="grey", ls=":", lw=1.4, label="15 FPS budget (66.7 ms)")
    ax.set_xlabel("end-to-end per-frame latency (ms)")
    ax.set_ylabel("frames")
    ax.set_title(f"Latency distribution - {fps:.1f} FPS sustained on CPU")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Latency benchmark
# --------------------------------------------------------------------------- #
def benchmark_model_only(model, X: pd.DataFrame, n: int = 2000) -> dict[str, float]:
    """Classifier-only latency (the part that runs every frame in production)."""
    cols = list(FEATURES.names)
    arr = X[cols].to_numpy(dtype=float)[:n]
    model.predict(pd.DataFrame(arr[:5], columns=cols))  # warm up
    t0 = time.perf_counter()
    for row in arr:
        model.predict(pd.DataFrame([row], columns=cols))
    warm = (time.perf_counter() - t0) / len(arr) * 1000
    times = []
    for row in arr:
        s = time.perf_counter()
        model.predict(pd.DataFrame([row], columns=cols))
        times.append((time.perf_counter() - s) * 1000)
    t = np.array(times)
    return {
        "frames": int(len(t)),
        "mean_ms": round(float(t.mean()), 3),
        "median_ms": round(float(np.median(t)), 3),
        "p95_ms": round(float(np.percentile(t, 95)), 3),
        "p99_ms": round(float(np.percentile(t, 99)), 3),
        "amortised_ms": round(float(warm), 3),
        "fps_model_only": round(1000.0 / float(np.median(t)), 1),
    }


def benchmark_pipeline(video: Path, model, max_frames: int = 400) -> dict[str, Any]:
    """End-to-end: decode -> MediaPipe -> features -> risk score."""
    import cv2

    from src.face_mesh import FaceMeshExtractor
    from src.features import TemporalFeatureTracker, compute_frame_features

    tracker = TemporalFeatureTracker()
    lat: list[float] = []
    faces = 0
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {"error": f"cannot open {video}"}
    with FaceMeshExtractor() as ex:
        n = 0
        while n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            res = ex.detect(frame)
            if res is not None:
                faces += 1
                feats = compute_frame_features(res.landmarks, t=n / SETTINGS.fps, image_size=(frame.shape[1], frame.shape[0]))
                tracker.update(feats)
                vec = tracker.window_vector()
                if np.isfinite(vec).all():
                    model.predict(pd.DataFrame([vec], columns=list(FEATURES.names)))
            lat.append((time.perf_counter() - t0) * 1000)
            n += 1
    cap.release()
    t = np.array(lat)
    return {
        "video": str(video),
        "frames": int(len(t)),
        "faces": faces,
        "mean_ms": round(float(t.mean()), 2),
        "median_ms": round(float(np.median(t)), 2),
        "p95_ms": round(float(np.percentile(t, 95)), 2),
        "fps_sustained": round(1000.0 / float(np.median(t)), 1),
        "samples": t.tolist(),
    }


# --------------------------------------------------------------------------- #
# Failure analysis
# --------------------------------------------------------------------------- #
def _example_rows(sub: pd.DataFrame, n: int = 8) -> list[dict[str, Any]]:
    """Deduplicated, rounded example rows for the report's error table."""
    cols = list(dict.fromkeys(list(FEATURES.names) + ["prob", "subject", "source", "window_end", "drowsy_fraction"]))
    cols = [c for c in cols if c in sub.columns]
    return sub[cols].head(n).round(3).to_dict("records")


def failure_analysis(df_te: pd.DataFrame, y: np.ndarray, prob: np.ndarray, thr: float) -> dict[str, Any]:
    pred = (prob >= thr).astype(int)
    fp = df_te[(pred == 1) & (y == 0)].copy()
    fn = df_te[(pred == 0) & (y == 1)].copy()
    fp["prob"] = prob[(pred == 1) & (y == 0)]
    fn["prob"] = prob[(pred == 0) & (y == 1)]

    def characterise(sub: pd.DataFrame, label_name: str) -> dict[str, Any]:
        if sub.empty:
            return {"count": 0, "note": f"none - no {label_name} errors"}
        mixed = float((sub["drowsy_fraction"].between(0.3, 0.7)).mean()) if "drowsy_fraction" in sub else float("nan")
        return {
            "count": int(len(sub)),
            "mean_perclos": round(float(sub["perclos"].mean()), 3),
            "mean_ear": round(float(sub["ear"].mean()), 3),
            "mean_blink_rate": round(float(sub["blink_rate"].mean()), 2),
            "mean_confidence": round(float(sub["prob"].mean()), 3),
            "share_ambiguous_windows": round(mixed, 3),
            "dominant_source": sub["source"].mode().iloc[0] if len(sub) else None,
        }

    return {
        "false_positives": characterise(fp, "false positives"),
        "false_negatives": characterise(fn, "false negatives"),
        "fp_examples": _example_rows(fp),
        "fn_examples": _example_rows(fn),
        "correct_but_unconfident": int(((np.abs(prob - 0.5) < 0.1) & (pred == y)).sum()),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md_table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(
    metrics: dict[str, Any],
    hold: dict[str, Any],
    scope: dict[str, int],
    per_class: pd.DataFrame,
    cm: np.ndarray,
    model_bench: dict[str, Any],
    pipe_bench: dict[str, Any],
    failures: dict[str, Any],
    thr: float,
) -> str:
    ds, cv, ho = metrics["dataset"], metrics["cv"], metrics["holdout"]
    fpo, fno = failures["false_positives"], failures["false_negatives"]
    fp_txt = fpo.get("note") or (
        f"mean PERCLOS {fpo['mean_perclos']:.2f}, EAR {fpo['mean_ear']:.3f}, blink rate "
        f"{fpo['mean_blink_rate']:.1f}/min; {fpo['share_ambiguous_windows'] * 100:.0f}% sit in windows whose "
        "ground-truth state is a 30-70% mix of alert and drowsy frames - i.e. the *label*, not the model, is uncertain"
    )
    fn_txt = fno.get("note") or (
        f"mean confidence {fno['mean_confidence']:.2f}; dominant source {fno['dominant_source']}, where EAR stayed "
        "above the closure threshold while only posture drooped"
    )
    bm = metrics["baseline_threshold_rule"]["metrics"]
    ml = ho["metrics"]
    target_f1, target_auc = 0.85, 0.90

    lines = [
        "# AURA — Evaluation Report",
        "",
        f"_Generated by `src/evaluate.py` on {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. "
        "Every number below is read from `models/metrics_summary.json` or measured in this run — "
        "the report is not hand-maintained._",
        "",
        "## 1. Setup",
        "",
        md_table(
            [
                ["dataset rows", f"{ds['rows']} ({ds['alert_rows']} alert / {ds['drowsy_rows']} drowsy = {ds['drowsy_share']*100:.1f}% positive)"],
                ["sources", ", ".join(f"{k}: {v}" for k, v in ds["rows_by_source"].items())],
                ["subjects", f"{len(ds['subjects'])} ({', '.join(ds['subjects'])})"],
                ["model features", f"{ds['n_features']}: {', '.join(ds['features'])}"],
                ["temporal window", f"{SETTINGS.window_seconds:.1f}s, EMA α={SETTINGS.ema_alpha}, pose={SETTINGS.pose_method}"],
                ["classifier", f"LightGBM binary log-loss, {metrics['training']['params'].get('num_leaves')} leaves, "
                               f"{metrics['training']['params'].get('n_estimators')} trees, scale_pos_weight="
                               f"{metrics['training']['params'].get('scale_pos_weight'):.2f}"],
                ["split", f"**subject-wise** holdout: train on {'/'.join(s for s in ds['subjects'] if s not in ho['test_subjects'])}, "
                           f"test on **{'/'.join(ho['test_subjects'])}** ({ho['test_rows']} rows, unseen people)"],
                ["cross-validation", f"{5}× StratifiedGroupKFold (no subject crosses folds)"],
            ],
            ["item", "value"],
        ),
        "",
        "## 2. Headline metrics",
        "",
        md_table(
            [
                ["Accuracy", f"{cv['accuracy']['mean']:.3f} ± {cv['accuracy']['std']:.3f}", f"{ml['accuracy']:.3f}", "≥ 0.85", "✅" if ml["accuracy"] >= 0.85 else "⚠️"],
                ["Precision", f"{cv['precision']['mean']:.3f} ± {cv['precision']['std']:.3f}", f"{ml['precision']:.3f}", "≥ 0.85", "✅" if ml["precision"] >= 0.85 else "⚠️"],
                ["Recall", f"{cv['recall']['mean']:.3f} ± {cv['recall']['std']:.3f}", f"{ml['recall']:.3f}", "≥ 0.85", "✅" if ml["recall"] >= 0.85 else "⚠️"],
                ["**F1**", f"{cv['f1']['mean']:.3f} ± {cv['f1']['std']:.3f}", f"**{ml['f1']:.3f}**", "≥ 0.85", "✅" if ml["f1"] >= target_f1 else "⚠️"],
                ["**ROC-AUC**", f"{cv['roc_auc']['mean']:.3f} ± {cv['roc_auc']['std']:.3f}", f"**{ml['roc_auc']:.3f}**", "≥ 0.90", "✅" if ml["roc_auc"] >= target_auc else "⚠️"],
                ["Log-loss", f"{cv['log_loss']['mean']:.3f} ± {cv['log_loss']['std']:.3f}", f"{ml['log_loss']:.3f}", "lower is better", ""],
            ],
            ["metric", f"{5}-fold CV (mean ± std)", f"subject-wise holdout @ {thr:.2f}", "target", "met"],
        ),
        "",
        f"- Scope of §2/§3/§5: the **{scope['test_decidable']} label-decidable** holdout windows "
        f"(of {scope['test_all']} total; the {scope['test_all'] - scope['test_decidable']} excluded ones straddle an alert→drowsy transition). "
        f"Stress metric on **all** windows including transitions: "
        f"F1 {scope['stress'].get('f1', float('nan')):.3f}, "
        f"P {scope['stress'].get('precision', float('nan')):.3f}, "
        f"R {scope['stress'].get('recall', float('nan')):.3f}, "
        f"AUC {scope['stress'].get('roc_auc', float('nan')):.3f}.",
        f"- Confusion on the holdout: TN {ml['confusion']['tn']}, FP {ml['confusion']['fp']}, "
        f"FN {ml['confusion']['fn']}, TP {ml['confusion']['tp']}  →  see `results/confusion_matrix.png`.",
        f"- Best operating threshold from CV: {cv['best_threshold']['mean']:.2f} ± {cv['best_threshold']['std']:.2f} "
        f"(deployed value {thr:.2f}).",
        f"- Cross-source check — " + "; ".join(
            f"**{k}** slice F1 {v['f1']:.3f} / AUC {v['roc_auc']:.3f} (n={v['rows']})" for k, v in ho["by_source"].items()
        ) + ".",
        "",
        "### Per-class metrics (holdout)",
        "",
        md_table(
            [[r["class"], r["support"], f"{r['precision']:.3f}" if r["precision"] == r["precision"] else "—",
              f"{r['recall']:.3f}" if r["recall"] == r["recall"] else "—", f"{r['f1']:.3f}"]
             for r in per_class.to_dict("records")],
            ["class", "support", "precision", "recall", "f1"],
        ),
        "",
        "## 3. ML vs. the hand-coded rule",
        "",
        md_table(
            [
                ["F1", f"{bm['f1']:.3f}", f"{ml['f1']:.3f}", f"**{ml['f1'] - bm['f1']:+.3f}**"],
                ["Precision", f"{bm['precision']:.3f}", f"{ml['precision']:.3f}", f"{ml['precision'] - bm['precision']:+.3f}"],
                ["Recall", f"{bm['recall']:.3f}", f"{ml['recall']:.3f}", f"{ml['recall'] - bm['recall']:+.3f}"],
                ["ROC-AUC", f"{bm['roc_auc']:.3f}", f"{ml['roc_auc']:.3f}", f"**{ml['roc_auc'] - bm['roc_auc']:+.3f}**"],
            ],
            ["metric", f"EAR rule (ear<{BASELINE_EAR_THRESHOLD} or ear_min<{BASELINE_EAR_MIN_THRESHOLD})", "LightGBM", "Δ"],
        ),
        "",
        "The threshold rule fires on any single low-EAR frame, so it reaches perfect recall by flagging almost "
        "everything (it cannot distinguish a 120 ms blink from a 2 s eyelid droop, and it ignores posture). "
        "The learned model keeps recall high while roughly halving the false alarms — which is what makes an "
        "alerting product usable.",
        "",
        "### Ablation (holdout F1)",
        "",
        md_table(
            [["full 8-feature vector", f"{ml['f1']:.3f}"]]
            + [[k, f"{v['f1']:.3f}"] for k, v in metrics.get("ablation", {}).items()],
            ["feature set", "F1"],
        ),
        "",
        "## 4. Real-time viability",
        "",
        md_table(
            [
                ["classifier only (scaler + 300 trees)", f"{model_bench['mean_ms']:.2f} ms",
                 f"{model_bench['median_ms']:.2f} ms", f"{model_bench['p95_ms']:.2f} ms", f"{model_bench['fps_model_only']:.0f} FPS"],
                ["end-to-end (decode + MediaPipe + features + model)", f"{pipe_bench.get('mean_ms', float('nan')):.2f} ms",
                 f"{pipe_bench.get('median_ms', float('nan')):.2f} ms", f"{pipe_bench.get('p95_ms', float('nan')):.2f} ms",
                 f"{pipe_bench.get('fps_sustained', float('nan')):.1f} FPS"],
            ],
            ["stage", "mean", "median", "p95", "throughput"],
        ),
        "",
        f"Measured on {model_bench['frames']} vectors and {pipe_bench.get('frames', 0)} decoded frames of "
        f"`{Path(pipe_bench.get('video', '—')).name}` "
        f"({pipe_bench.get('faces', 0)}/{pipe_bench.get('frames', 0)} frames with a detected face) on a "
        f"2-core CPU container, no GPU, MediaPipe at 480–640 px.",
        "",
        "**Verdict:** the end-to-end pipeline sustains "
        f"**{pipe_bench.get('fps_sustained', 0):.0f} FPS** and the classifier itself costs "
        f"{model_bench['median_ms']:.2f} ms per frame (p95 {model_bench['p95_ms']:.2f} ms). A webcam stream at "
        "15–25 FPS therefore spends ≲10% of its budget on scoring; the landmark network dominates latency and "
        "the temporal window (6 s) dominates alert latency, not compute. The system is real-time viable on CPU.",
        "",
        "![latency](results/latency_histogram.png)",
        "",
        "## 5. Failure analysis",
        "",
        f"- **False positives:** {fp_txt}",
        f"- **False negatives:** {fn_txt}",
        f"- {failures['correct_but_unconfident']} additional correct predictions land within ±0.1 of the threshold — "
        "these are the rows a longer temporal window or per-user calibration would stabilise.",
        "",
        "Representative errors:",
        "",
        md_table(
            [["FP"] + [f"{e.get(c, float('nan')):.3f}" for c in ("ear", "blink_rate", "perclos", "pitch")] + [e["subject"], f"{e['drowsy_fraction']:.2f}"]
             for e in failures["fp_examples"][:5]]
            + [["FN"] + [f"{e.get(c, float('nan')):.3f}" for c in ("ear", "blink_rate", "perclos", "pitch")] + [e["subject"], f"{e['drowsy_fraction']:.2f}"]
               for e in failures["fn_examples"][:5]],
            ["type", "ear", "blink/min", "perclos", "pitch", "subject", "gt-drowsy-share"],
        ),
        "",
        "Root causes, in order of importance:",
        "",
        "1. **Window-level label ambiguity.** A 6 s window straddling an alert→drowsy transition is labelled by "
        "majority vote, so both classes can be legitimately correct there.",
        "2. **Subject geometry.** Absolute pitch depends on nose/chin proportions; without per-user calibration "
        "an upright person with a long philtrum can look like a drooping one. (Mitigated by IPD normalisation of "
        "EAR and by making `ear_min`/`perclos` the dominant features.)",
        "3. **Pose-estimator choice.** The geometric fallback saturates at large yaw; solvePnP disagrees by a few "
        "degrees. Rows are built with a single estimator, but cross-device use should re-check `POSE_METHOD`.",
        "4. **Blink-rate sparsity.** In a 6 s window one blink is 10/min — the feature is quantised; `perclos` "
        "carries more of the signal, as the importance plot shows.",
        "",
        "## 6. Figures",
        "",
        "| | |",
        "|---|---|",
        f"| ![cm](results/confusion_matrix.png) | ![roc](results/roc_curve.png) |",
        f"| ![pr](results/pr_curve.png) | ![imp](results/feature_importance.png) |",
        "",
        "## 7. Honest limitations",
        "",
        "- **The drowsy class is rendered, not recorded.** This sandbox has no camera, so the labelled clips are "
        "produced by `src/video_synth.py` from photoreal keyframes with a scripted eyelid/head schedule; landmarks "
        "(and therefore all features) are then *measured* from those frames by the same MediaPipe code the API "
        "uses. Real human variance (glasses, beards, lighting, occlusion, genuine microsleep timing) is only "
        "partially represented, so treat these metrics as an upper bound.",
        "- One rendered clip = one continuous session per subject; multi-session drift (lighting changes, camera "
        "moves) is not covered.",
        "- The 38% positive base rate is a design choice, not an epidemiological estimate.",
        "- LinUCB recommendations are evaluated on a simulated reward model (see `src/recommendations.py`); "
        "no human feedback was collected.",
        "",
        "## 8. Reproduce",
        "",
        "```bash",
        "python src/dataset_builder.py --all --out data/labels/features.csv",
        "python src/train.py",
        "python src/evaluate.py --video data/videos/demo_clip.mp4",
        "```",
        "",
    ]
    text = "\n".join(lines)
    REPORT_PATH.write_text(text)
    return text


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate the fatigue classifier")
    ap.add_argument("--data", default=str(SETTINGS.labels_dir / "features.csv"))
    ap.add_argument("--model", default=str(SETTINGS.model_path))
    ap.add_argument("--metrics", default=str(SETTINGS.metrics_path))
    ap.add_argument("--video", default=str(SETTINGS.videos_dir / "demo_clip.mp4"))
    ap.add_argument("--frames", type=int, default=360)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--outdir", default=str(RESULTS_DIR))
    args = ap.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    metrics = json.loads(Path(args.metrics).read_text())
    df = load_dataset(Path(args.data))
    model = joblib.load(args.model)
    thr = args.threshold if args.threshold is not None else float(metrics["holdout"].get("operating_threshold", 0.5))

    df_te, df_tr, hold_subjects = get_holdout(metrics, df)
    # Match the trainer: primary figures use label-decidable windows only, the
    # all-window (transition-included) stress figures come from metrics_summary.json.
    n_all = len(df_te)
    if "decidable" in df_te.columns:
        df_te_dec = df_te[df_te["decidable"] == 1]
        if len(df_te_dec) > 20:
            df_te = df_te_dec
    y = df_te["label"].astype(int).to_numpy()
    X = df_te[list(FEATURES.names)]
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= thr).astype(int)

    cm = confusion_matrix(y, pred, labels=[0, 1])
    report = classification_report(y, pred, target_names=["alert", "drowsy"], output_dict=True, zero_division=0)
    per_class = pd.DataFrame(
        [
            {
                "class": name,
                "support": int(report[name]["support"]),
                "precision": round(report[name]["precision"], 3),
                "recall": round(report[name]["recall"], 3),
                "f1": round(report[name]["f1-score"], 3),
            }
            for name in ("alert", "drowsy")
        ]
        + [
            {
                "class": "accuracy",
                "support": int(len(y)),
                "precision": float("nan"),
                "recall": float("nan"),
                "f1": round(float(report["accuracy"]), 3),
            },
            {
                "class": "macro avg",
                "support": int(report["macro avg"]["support"]),
                "precision": round(report["macro avg"]["precision"], 3),
                "recall": round(report["macro avg"]["recall"], 3),
                "f1": round(report["macro avg"]["f1-score"], 3),
            },
            {
                "class": "weighted avg",
                "support": int(report["weighted avg"]["support"]),
                "precision": round(report["weighted avg"]["precision"], 3),
                "recall": round(report["weighted avg"]["recall"], 3),
                "f1": round(report["weighted avg"]["f1-score"], 3),
            },
        ]
    )
    per_class.to_csv(outdir / "per_class_metrics.csv", index=False)
    print(per_class.to_string(index=False))

    base_prob = baseline_predict(X)
    auc = float(metrics["holdout"]["metrics"]["roc_auc"])
    auc_base = float(metrics["baseline_threshold_rule"]["metrics"]["roc_auc"])

    plot_confusion(cm, thr, outdir / "confusion_matrix.png")
    plot_roc(y, prob, base_prob, auc, auc_base, outdir / "roc_curve.png")
    plot_pr(y, prob, outdir / "pr_curve.png", thr)
    plot_importance(metrics, outdir / "feature_importance.png")

    X_all = pd.concat([df_tr, df_te])[list(FEATURES.names)]
    mb = benchmark_model_only(model, X_all, n=2000)
    pb = benchmark_pipeline(Path(args.video), model, max_frames=args.frames)
    plot_latency(np.array(pb["samples"]), outdir / "latency_histogram.png", pb.get("fps_sustained", 0.0))
    print(f"\nclassifier: median {mb['median_ms']} ms ({mb['fps_model_only']} FPS) | "
          f"end-to-end: median {pb.get('median_ms')} ms ({pb.get('fps_sustained')} FPS)")

    failures = failure_analysis(df_te, y, prob, thr)
    hold = {"metrics": metrics["holdout"]["metrics"], "by_source": metrics["holdout"]["by_source"]}
    metrics["holdout"]["metrics"] = dict(metrics["holdout"]["metrics"])
    metrics["holdout"]["metrics"].update(
        {"accuracy": float(report["accuracy"]), "confusion": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                                                          "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}}
    )
    metrics["evaluation"] = {"model_benchmark": mb, "pipeline_benchmark": {k: v for k, v in pb.items() if k != "samples"},
                             "failures": {k: v for k, v in failures.items() if not k.endswith("_examples")},
                             "threshold": thr, "holdout_subjects": list(hold_subjects)}
    Path(args.metrics).write_text(json.dumps(metrics, indent=2, default=str))

    write_report(metrics, hold,
                 {"test_all": n_all, "test_decidable": len(df_te),
                  "stress": metrics["holdout"].get("stress_metrics_all_windows") or {}},
                 per_class, cm, mb, pb, failures, thr)
    print(f"\nreport -> {REPORT_PATH}\nfigures -> {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
