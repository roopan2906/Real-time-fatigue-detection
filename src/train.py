"""Train the LightGBM fatigue classifier.

Design notes
------------
* **Subject-wise holdout.** A frame-wise random split lets the same face appear in
  train and test, which inflates every metric.  We therefore hold out whole
  recording subjects (``GroupShuffleSplit``) and cross-validate with
  ``StratifiedGroupKFold`` so no subject crosses folds.
* **Preprocessing** = median imputation -> ``StandardScaler`` -> LightGBM, wrapped
  in one sklearn pipeline and persisted as ``models/scaler.pkl``.
* **Class imbalance** is handled with ``scale_pos_weight`` computed from the data.
* **Baseline** = the classic hand rule ``EAR < 0.2 => drowsy``; it is scored on the
  same held-out subjects so ``metrics_summary.json`` proves the ML model adds value.

Outputs
-------
``models/fatigue_lgbm.pkl``     trained classifier
``models/scaler.pkl``           preprocessing pipeline (imputer + scaler)
``models/metrics_summary.json`` CV + holdout metrics, baseline comparison, importances

    python src/train.py
    python src/train.py --data data/labels/features.csv --search-iter 12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.config import FEATURES, MODELS_DIR, SETTINGS, get_logger  # noqa: E402

log = get_logger("aura.train")

LABELS_CSV = SETTINGS.labels_dir / "features.csv"
#: the hand-coded rule every drowsiness demo uses, for comparison
BASELINE_EAR_THRESHOLD = 0.20
BASELINE_EAR_MIN_THRESHOLD = 0.18


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Read the builder's CSV and validate the feature contract."""
    path = Path(path or LABELS_CSV)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - build it first:  python src/dataset_builder.py --simulate"
        )
    df = pd.read_csv(path)
    missing = [c for c in (*FEATURES.names, "label", "subject", "source") if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.reset_index(drop=True)


def choose_holdout_subjects(df: pd.DataFrame, n_groups: int = 2, seed: int | None = None) -> list[str]:
    """Pick whole subjects for the test set, preferring one real + one synthetic.

    Mixing a ``video`` subject with a ``simulated`` subject means the holdout tests
    both unseen-person generalisation *and* cross-source generalisation.
    """
    rng = np.random.default_rng(seed if seed is not None else SETTINGS.seed)
    subjects = sorted(df["subject"].unique())
    video = [s for s in subjects if df.loc[df.subject == s, "source"].iloc[0] == "video"]
    other = [s for s in subjects if s not in video]
    picks: list[str] = []
    if video:
        picks.append(video[int(rng.integers(len(video)))])
    if other:
        picks.append(other[int(rng.integers(len(other)))])
    pool = [s for s in subjects if s not in picks]
    while len(picks) < n_groups and pool:
        picks.append(pool.pop(int(rng.integers(len(pool)))))
    return picks[:n_groups]


def build_pipeline(params: dict[str, Any] | None = None) -> Pipeline:
    """Imputer -> scaler -> LightGBM (binary log-loss)."""
    import lightgbm as lgb

    defaults = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.06,
        "n_estimators": 300,
        "min_child_samples": 20,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "verbose": -1,
        "n_jobs": 2,
        "random_state": SETTINGS.seed,
    }
    if params:
        defaults.update(params)
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", lgb.LGBMClassifier(**defaults)),
        ]
    )


def score(y_true: np.ndarray, prob: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    """The metric set the README/evaluation report quotes."""
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
    except ValueError:  # single-class slice
        out["roc_auc"] = float("nan")
    try:
        out["log_loss"] = float(log_loss(y_true, np.clip(prob, 1e-6, 1 - 1e-6), labels=[0, 1]))
    except ValueError:
        out["log_loss"] = float("nan")
    return out


def baseline_predict(X: pd.DataFrame) -> np.ndarray:
    """The hand-coded rule: smoothed EAR below threshold (or a deep trough) => drowsy.

    Uses the *raw* (un-calibrated) EAR column when the dataset carries one, because
    the published constant 0.2 threshold is defined on absolute EAR; the model feature
    ``ear`` is the baseline-normalised REAR where the same constant is meaningless.
    """
    if "ear_raw" in X.columns:
        ear = X["ear_raw"].to_numpy(dtype=float)
        thr, thr_min = BASELINE_EAR_THRESHOLD, BASELINE_EAR_MIN_THRESHOLD
    else:
        ear = X["ear"].to_numpy(dtype=float)
        thr, thr_min = SETTINGS.rear_closed_threshold, SETTINGS.rear_closed_threshold * 0.85
    # ear_min is normalised, so scale the trough rule with the same baseline
    ear_min = X["ear_min"].to_numpy(dtype=float) * (
        X["ear_baseline"].to_numpy(dtype=float) if "ear_baseline" in X.columns else 1.0
    )
    return ((ear < thr) | (ear_min < thr_min)).astype(float)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def hyperparameter_search(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_iter: int = 12, folds: int = 3
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    """Randomised search over a deliberately small grid (keeps CPU training < 1 min).

    Written as an explicit loop over :class:`StratifiedGroupKFold` instead of
    ``RandomizedSearchCV``: the search must be *subject-aware*, and metadata
    routing for ``groups`` is not available on the sklearn search estimators in this
    version.  Same algorithm, fewer version traps.
    """
    rng = np.random.default_rng(SETTINGS.seed)
    space = {
        "clf__num_leaves": [15, 31, 63],
        "clf__learning_rate": [0.03, 0.06, 0.1],
        "clf__n_estimators": [150, 300, 500],
        "clf__min_child_samples": [10, 20, 40],
        "clf__subsample": [0.8, 0.9, 1.0],
        "clf__colsample_bytree": [0.7, 0.9, 1.0],
    }
    spw = float((y == 0).sum() / max(1, (y == 1).sum()))
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SETTINGS.seed)
    results: list[dict[str, Any]] = []
    best_params: dict[str, Any] = {}
    best_auc = -np.inf
    for it in range(n_iter):
        trial = {k: list(v)[int(rng.integers(len(v)))] for k, v in space.items()}
        trial["clf__scale_pos_weight"] = spw
        aucs, f1s = [], []
        for tr, te in cv.split(X, y, groups):
            m = build_pipeline(trial).fit(X.iloc[tr], y[tr])
            prob = m.predict_proba(X.iloc[te])[:, 1]
            if len(np.unique(y[te])) > 1:
                aucs.append(roc_auc_score(y[te], prob))
                f1s.append(max(f1_score(y[te], (prob >= t).astype(int), zero_division=0) for t in np.arange(0.2, 0.81, 0.05)))
        auc = float(np.mean(aucs)) if aucs else float("nan")
        results.append({"iter": it, **{k.replace("clf__", ""): v for k, v in trial.items()},
                        "cv_roc_auc": round(auc, 4), "cv_f1": round(float(np.mean(f1s)), 4) if f1s else None})
        if np.isfinite(auc) and auc > best_auc:
            best_auc, best_params = auc, trial
        log.info("search %2d/%d: AUC %.4f  %s", it + 1, n_iter, auc,
                 {k.replace("clf__", ""): v for k, v in trial.items()})
    return best_params, best_auc, results


def cross_validate(
    pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_splits: int = 5
) -> dict[str, dict[str, float]]:
    """Subject-aware stratified CV -> mean/std of every headline metric."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SETTINGS.seed)
    per_fold: dict[str, list[float]] = {k: [] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss")}
    thr_rows: list[tuple[float, float]] = []
    for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
        m = clone(pipeline).fit(X.iloc[tr], y[tr])
        prob = m.predict_proba(X.iloc[te])[:, 1]
        s = score(y[te], prob)
        for k in per_fold:
            per_fold[k].append(s[k])
        # report the best operating point of this fold too
        best = max(
            ((t, f1_score(y[te], (prob >= t).astype(int), zero_division=0)) for t in np.arange(0.2, 0.81, 0.05)),
            key=lambda r: r[1],
        )
        thr_rows.append(best)
        log.info("fold %d: n=%d  f1=%.3f  auc=%.3f", fold, len(te), s["f1"], s["roc_auc"])
    out = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in per_fold.items()}
    out["best_threshold"] = {
        "mean": float(np.mean([r[0] for r in thr_rows])),
        "std": float(np.std([r[0] for r in thr_rows])),
    }
    return out


def train(
    data: Path | None = None,
    *,
    out_dir: Path = MODELS_DIR,
    test_subjects: list[str] | None = None,
    cv_folds: int = 5,
    search_iter: int = 12,
    search: bool = True,
    save: bool = True,
    op_threshold: float | None = None,
    include_ambiguous: bool = False,
) -> dict[str, Any]:
    """Full training run; returns the metrics summary dict.

    ``include_ambiguous=False`` (default) drops windows whose drowsy share sits inside
    the ambiguous band (``config.label_clear_fraction``): a 6 s window that is 50% alert
    and 50% drowsy has no single correct answer, so training or scoring on it measures
    label noise rather than model quality.  The *stress* metrics — the same model scored
    on every window including transitions — are always reported alongside.
    """
    t0 = time.perf_counter()
    df_all = load_dataset(data)
    n_all = len(df_all)
    if "decidable" in df_all.columns:
        df = df_all if include_ambiguous else df_all[df_all["decidable"] == 1].copy()
    else:
        log.warning("dataset has no `decidable` column - rebuild it with scripts/build_dataset.sh")
        df = df_all
    feat_cols = list(FEATURES.names)
    X = df[feat_cols].astype(float)
    y = df["label"].astype(int).to_numpy()
    groups = df["subject"].to_numpy()

    n_pos = int(y.sum())
    spw = float((y == 0).sum() / max(1, n_pos))
    summary: dict[str, Any] = {
        "dataset": {
            "path": str(data or LABELS_CSV),
            "rows": int(len(df)),
            "rows_in_csv": int(n_all),
            "ambiguous_windows_excluded": int(n_all - len(df)),
            "labelling_rule": (
                f"label = 1 if the window's drowsy share >= {SETTINGS.label_clear_fraction:.2f}, "
                f"0 if <= {1 - SETTINGS.label_clear_fraction:.2f}, otherwise the window is excluded"
            ),
            'include_ambiguous': bool(include_ambiguous),
            "n_features": len(feat_cols),
            "features": feat_cols,
            "positive_label": "drowsy",
            "drowsy_rows": n_pos,
            "alert_rows": int(len(df) - n_pos),
            "drowsy_share": round(n_pos / len(df), 4),
            "subjects": sorted(df["subject"].unique().tolist()),
            "sources": sorted(df["source"].unique().tolist()),
            "rows_by_source": df.groupby("source").size().to_dict(),
            "scale_pos_weight": round(spw, 4),
        }
    }

    # ---- subject-wise holdout -------------------------------------------------
    hold = test_subjects or choose_holdout_subjects(df)
    mask_test = np.isin(groups, hold)
    if mask_test.sum() < 20 or (~mask_test).sum() < 20:
        log.warning("holdout %s leaves too few rows (%d); falling back to a random subject split", hold, mask_test.sum())
        hold = choose_holdout_subjects(df, n_groups=2)
        mask_test = np.isin(groups, hold)
    X_tr, X_te, y_tr, y_te = X[~mask_test], X[mask_test], y[~mask_test], y[mask_test]
    g_tr, g_te = groups[~mask_test], groups[mask_test]
    # StratifiedGroupKFold needs at least one held-out group per fold: clamp, so a
    # small dataset (unit tests, a single new recording) cannot crash the run.
    n_groups_tr = int(len(set(g_tr.tolist())))
    if cv_folds > n_groups_tr - 1:
        adjusted = max(2, n_groups_tr - 1)
        log.warning("cv_folds %d -> %d (only %d training subjects available)", cv_folds, adjusted, n_groups_tr)
        cv_folds = adjusted
    summary["holdout"] = {
        "strategy": "subject-wise (no subject appears in train and test)",
        "test_subjects": list(hold),
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "test_drowsy_share": round(float(y_te.mean()), 4),
        "test_sources": sorted(pd.Series(df.loc[mask_test, "source"]).unique().tolist()),
    }
    print(f"holdout subjects: {hold}  ({len(X_te)} test rows / {len(X_tr)} train rows)")

    # ---- hyper-parameters ----------------------------------------------------
    params = {"clf__scale_pos_weight": spw}
    if search:
        print(f"randomised search ({search_iter} configs, {min(cv_folds, 3)}-fold subject-aware CV) ...")
        best, best_auc, cvres = hyperparameter_search(X_tr, y_tr, g_tr, n_iter=search_iter, folds=min(cv_folds, 3))
        params.update(best)
        summary["search"] = {
            "n_iter": search_iter,
            "cv_folds": min(cv_folds, 3),
            "strategy": "randomised, subject-aware StratifiedGroupKFold, scoring=roc_auc",
            "best_params": {k.replace("clf__", ""): v for k, v in best.items()},
            "best_cv_roc_auc": round(float(best_auc), 4),
            "trials": cvres,
        }
        print("best params:", {k.replace("clf__", ""): v for k, v in best.items()})

    model = build_pipeline(params)

    # ---- cross validation ----------------------------------------------------
    print(f"cross-validating with {cv_folds}-fold StratifiedGroupKFold ...")
    summary["cv"] = cross_validate(model, X_tr, y_tr, g_tr, n_splits=cv_folds)
    cv = summary["cv"]
    print(
        "CV: F1 {:.3f}±{:.3f}  ROC-AUC {:.3f}±{:.3f}  P {:.3f}  R {:.3f}".format(
            cv["f1"]["mean"], cv["f1"]["std"], cv["roc_auc"]["mean"], cv["roc_auc"]["std"],
            cv["precision"]["mean"], cv["recall"]["mean"],
        )
    )

    # ---- final fit + holdout -------------------------------------------------
    thr = op_threshold if op_threshold is not None else float(np.clip(cv["best_threshold"]["mean"], 0.3, 0.7))
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    hold_metrics = score(y_te, prob, thr=thr)
    summary["holdout"]["operating_threshold"] = round(thr, 3)
    summary["holdout"]["metrics"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in hold_metrics.items()}

    # per-source slice: the honest number for "real pixels from rendered clips"
    slices = {}
    for src in summary["holdout"]["test_sources"]:
        sel = (pd.Series(df.loc[mask_test, "source"]).to_numpy() == src)
        if sel.sum() < 5 or len(np.unique(y_te[sel])) < 2:
            continue
        s = score(y_te[sel], prob[sel], thr=thr)
        slices[src] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()} | {"rows": int(sel.sum())}
    summary["holdout"]["by_source"] = slices
    print(f"HOLDOUT @{thr:.2f}: F1 {hold_metrics['f1']:.3f}  P {hold_metrics['precision']:.3f}  "
          f"R {hold_metrics['recall']:.3f}  AUC {hold_metrics['roc_auc']:.3f}")
    for src, s in slices.items():
        print(f"   [{src:9s} n={s['rows']:4d}] F1 {s['f1']:.3f}  P {s['precision']:.3f}  R {s['recall']:.3f}  AUC {s['roc_auc']:.3f}")

    # ---- stress test: the same model, scored on EVERY holdout window ---------
    dfa_all = df_all[np.isin(df_all["subject"].to_numpy(), hold)]
    if len(dfa_all) > 10:
        prob_all = model.predict_proba(dfa_all[feat_cols])[:, 1]
        s_all = score(dfa_all["label"].astype(int).to_numpy(), prob_all, thr)
        summary["holdout"]["stress_metrics_all_windows"] = {
            k: (round(v, 4) if isinstance(v, float) else v) for k, v in s_all.items()
        } | {"rows": int(len(dfa_all))}
        summary["holdout"]["note_stress"] = (
            "same model and threshold, but including label-ambiguous transition windows "
            "(this is the number a live stream actually experiences)"
        )
        print(f"STRESS (all {len(dfa_all)} windows incl. transitions): F1 {s_all['f1']:.3f}  "
              f"P {s_all['precision']:.3f}  R {s_all['recall']:.3f}  AUC {s_all['roc_auc']:.3f}")

    # ---- baseline rule -------------------------------------------------------
    base = score(y_te, baseline_predict(X_te))
    summary["baseline_threshold_rule"] = {
        "description": f"drowsy if ear < {BASELINE_EAR_THRESHOLD} or ear_min < {BASELINE_EAR_MIN_THRESHOLD}",
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in base.items()},
        "delta_f1": round(hold_metrics["f1"] - base["f1"], 4),
        "delta_roc_auc": round(hold_metrics["roc_auc"] - base["roc_auc"], 4),
    }
    if "stress_metrics_all_windows" in summary["holdout"]:
        sa = summary["holdout"]["stress_metrics_all_windows"]
        summary["baseline_threshold_rule"]["stress_delta_f1"] = round(sa["f1"] - base["f1"], 4)
    print(f"BASELINE (EAR rule): F1 {base['f1']:.3f}  P {base['precision']:.3f}  R {base['recall']:.3f}  "
          f"AUC {base['roc_auc']:.3f}   -> ML gains: dF1 {hold_metrics['f1'] - base['f1']:+.3f}")

    # ---- ablation: does the temporal block add anything over EAR alone? -----
    ab: dict[str, Any] = {}
    for tag, cols in (("ear_only", ["ear"]), ("no_temporal", ["ear", "pitch", "yaw", "mar", "roll"])):
        m2 = build_pipeline(params)
        m2.fit(X_tr[cols], y_tr)
        ab[tag] = {
            k: round(v, 4)
            for k, v in score(y_te, m2.predict_proba(X_te[cols])[:, 1], thr).items()
            if isinstance(v, float)
        }
    summary["ablation"] = ab

    # ---- feature importance (gain) ------------------------------------------
    booster = model.named_steps["clf"].booster_
    gain = booster.feature_importance(importance_type="gain")
    total = float(gain.sum()) or 1.0
    summary["feature_importance_gain"] = {
        n: round(float(g) / total, 4) for n, g in sorted(zip(feat_cols, gain), key=lambda t: -t[1])
    }
    summary["training"] = {
        "algorithm": "LightGBM binary (log-loss) + median imputation + StandardScaler",
        "params": {k.replace("clf__", ""): v for k, v in params.items()},
        "random_state": SETTINGS.seed,
        "seconds": round(time.perf_counter() - t0, 2),
        "window_seconds": SETTINGS.window_seconds,
        "pose_method": SETTINGS.pose_method,
    }

    if save:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        clf_path = out_dir / "fatigue_lgbm.pkl"
        scaler_path = out_dir / "scaler.pkl"
        metrics_path = out_dir / "metrics_summary.json"
        # classifier only (already wrapped in the pipeline) + the preprocessing part
        joblib.dump(model, clf_path, compress=3)
        joblib.dump(
            Pipeline([("imputer", model.named_steps["imputer"]), ("scaler", model.named_steps["scaler"])]),
            scaler_path,
            compress=3,
        )
        summary["artifacts"] = {
            "classifier": clf_path.name,
            "preprocessor": scaler_path.name,
            "note": "fatigue_lgbm.pkl is the complete pipeline (imputer+scaler+LGBM); "
                    "scaler.pkl is the preprocessing-only sub-pipeline for reuse.",
        }
        metrics_path.write_text(json.dumps(summary, indent=2, default=str))
        print(f"saved: {clf_path}, {scaler_path}, {metrics_path}  ({summary['training']['seconds']}s)")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the LightGBM fatigue classifier")
    ap.add_argument("--data", default=str(LABELS_CSV))
    ap.add_argument("--out-dir", default=str(MODELS_DIR))
    ap.add_argument("--test-subjects", nargs="*", default=None, help="explicit holdout subject ids")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--search-iter", type=int, default=12)
    ap.add_argument("--no-search", action="store_true", help="skip randomised search (fast)")
    ap.add_argument("--threshold", type=float, default=None, help="fixed operating threshold")
    ap.add_argument("--dry-run", action="store_true", help="compute metrics without writing artifacts")
    ap.add_argument("--include-ambiguous", action="store_true",
                    help="train/eval on label-ambiguous transition windows too")
    args = ap.parse_args(argv)
    train(
        Path(args.data),
        out_dir=Path(args.out_dir),
        test_subjects=args.test_subjects,
        cv_folds=args.cv_folds,
        search_iter=args.search_iter,
        search=not args.no_search,
        save=not args.dry_run,
        op_threshold=args.threshold,
        include_ambiguous=args.include_ambiguous,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
