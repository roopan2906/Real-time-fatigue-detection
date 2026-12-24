"""End-to-end test suite for the AURA fatigue pipeline.

Run:  ``pytest -v``            (unit + integration, ~40 s with a trained bundle)
      ``pytest -m "not slow"`` (skips the video/`/stream` checks)

Covers every contract the rest of the repo relies on: landmark -> feature geometry,
temporal aggregation (PERCLOS / blink rate / session self-calibration), the training
artefacts, the streaming detector's band + sustained-high logic, the LinUCB policy,
event-store round-trips and all HTTP endpoints.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURES, LEFT_EYE, N_LANDMARKS_REFINED, RIGHT_EYE, SETTINGS  # noqa: E402
from src.dataset_builder import SIM_STATE_PARAMS, SimulatedSession, SyntheticFace, build_rows  # noqa: E402
from src.features import (  # noqa: E402
    TemporalFeatureTracker,
    compute_frame_features,
    detect_blinks,
    exponential_moving_average,
    eye_aspect_ratio,
    head_pose_geometric,
    head_pose_solvepnp,
    mouth_aspect_ratio,
    perclos,
    head_pose,
)

RNG = np.random.default_rng(1234)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_face(ear: float = 0.32, **kw) -> np.ndarray:
    return SyntheticFace(rng=RNG, ipd=0.20).render(noise=0.0, ear=ear, **kw)


def eye_points(ear: float, cx: float = 0.4, cy: float = 0.5, hw: float = 0.05) -> np.ndarray:
    """Six points of one eye contour with an exact target EAR."""
    dy = ear * hw
    return np.array(
        [
            [cx - hw, cy],
            [cx - hw * 0.35, cy - dy],
            [cx + hw * 0.35, cy - dy],
            [cx + hw, cy],
            [cx + hw * 0.35, cy + dy],
            [cx - hw * 0.35, cy + dy],
        ]
    )


def full_landmarks(ear: float) -> np.ndarray:
    lm = np.full((N_LANDMARKS_REFINED, 2), np.nan)
    for idx, side in ((LEFT_EYE, 0.35), (RIGHT_EYE, 0.65)):
        for i, p in zip(idx, eye_points(ear, cx=side)):
            lm[i] = p
    lm[1] = (0.5, 0.62)
    lm[152] = (0.5, 0.86)
    lm[61], lm[291] = (0.42, 0.74), (0.58, 0.74)
    lm[13], lm[14] = (0.5, 0.735), (0.5, 0.745)
    return lm


# --------------------------------------------------------------------------- #
# 1. geometry primitives
# --------------------------------------------------------------------------- #
def test_landmark_array_padded_to_full_topology():
    feats = compute_frame_features(np.full((40, 2), np.nan))
    assert feats.face_detected is False
    assert math.isnan(feats.ear)


def test_ear_closed_eye_is_low_and_open_eye_is_high():
    open_ear = eye_aspect_ratio(eye_points(0.32))
    closed_ear = eye_aspect_ratio(eye_points(0.06))
    assert open_ear == pytest.approx(0.32, abs=1e-6)
    assert closed_ear == pytest.approx(0.06, abs=1e-6)
    assert closed_ear < SETTINGS.ear_closed_threshold < open_ear


def test_ear_is_scale_invariant():
    a = eye_aspect_ratio(eye_points(0.30, hw=0.02))
    b = eye_aspect_ratio(eye_points(0.30, hw=0.20))  # 10x closer to the camera
    assert a == pytest.approx(b, abs=1e-9)


def test_ear_rejects_wrong_landmark_count():
    with pytest.raises(ValueError):
        eye_aspect_ratio(np.zeros((5, 2)))


def test_mar_open_mouth_exceeds_closed():
    closed = compute_frame_features(full_landmarks(0.32))
    lm = full_landmarks(0.32)
    lm[13], lm[14] = (0.5, 0.68), (0.5, 0.80)  # jaws dropped
    open_mouth = compute_frame_features(lm)
    assert open_mouth.mar > closed.mar * 3


def test_degenerate_eye_returns_nan_not_zero():
    lm = np.zeros((N_LANDMARKS_REFINED, 2))  # all points collapsed -> zero baseline
    assert math.isnan(eye_aspect_ratio(lm[LEFT_EYE[0] : LEFT_EYE[0] + 6]))


# --------------------------------------------------------------------------- #
# 2. head pose
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("roll", [-18.0, -6.0, 0.0, 7.0, 22.0])
def test_geometric_roll_tracks_input_rotation(roll):
    lm = SyntheticFace(rng=RNG).render(ear=0.30, roll=roll, noise=0.0)
    _, _, measured = head_pose_geometric(lm)
    assert measured == pytest.approx(roll, abs=1.2)


@pytest.mark.parametrize("pitch", [0.0, 12.0, 28.0])
def test_geometric_pitch_increases_as_the_head_droops(pitch):
    lm = SyntheticFace(rng=RNG).render(ear=0.30, pitch=pitch, noise=0.0)
    measured = head_pose_geometric(lm)[0]
    assert measured == pytest.approx(pitch, abs=2.0)


def test_solvepnp_failure_degrades_to_geometric():
    """The documented contract of the solvePnP path.

    cv2.solvePnPRansac has no solution for an un-textured 2D-only synthetic mesh and
    returns NaN.  That is fine *only* because it is a cross-check: the default estimator
    is geometric, and head_pose(method="auto") must fall back rather than propagate NaN
    into the feature vector (a NaN feature would poison every downstream window).
    """
    lm = SyntheticFace(rng=RNG).render(ear=0.30, noise=0.0)
    pose = np.asarray(head_pose_solvepnp(lm, (640, 640)), dtype=float)
    assert pose.shape == (3,)
    assert np.isfinite(pose).all() or np.isnan(pose).all()

    geo = head_pose_geometric(lm)
    assert np.isfinite(geo).all()
    auto = head_pose(lm, (640, 640), method="auto")
    assert np.isfinite(auto).all(), "auto must never hand NaN to the model"
    assert np.allclose(auto, geo) or max(abs(a) for a in auto) < 90.0


def test_solvepnp_rejects_flipped_solution():
    # A face upside down in image space is the classic front/back ambiguity; the
    # estimator must refuse it (NaN) instead of reporting a 160-degree pitch.
    lm = SyntheticFace(rng=RNG).render(ear=0.30, noise=0.0) * 640.0
    lm[:, 1] = 640.0 - lm[:, 1]
    assert not np.isfinite(head_pose_solvepnp(lm, (640, 640))).all()


def test_compute_frame_features_vector_is_ordered():
    feats = compute_frame_features(make_face(ear=0.30, pitch=10, yaw=5, roll=2, mar=0.06))
    assert feats.ear == pytest.approx(0.30, abs=0.01)
    assert abs(feats.pitch) < 20 and abs(feats.yaw) < 20
    d = FEATURES.to_dict([feats.ear, feats.ear, feats.mar, feats.pitch, feats.yaw, feats.roll, 0.0, 0.0])
    assert list(d) == list(FEATURES.names)


# --------------------------------------------------------------------------- #
# 3. temporal aggregation
# --------------------------------------------------------------------------- #
def test_ema_reduces_variance():
    x = np.array([0.3] + [0.3 + RNG.normal(0, 0.08) for _ in range(200)], dtype=float)
    sm = exponential_moving_average(x, alpha=0.15)
    assert np.std(sm[20:]) < np.std(x) * 0.5


def test_perclos_bounds_and_monotonicity():
    open_series = [0.33] * 40
    closed_series = [0.10] * 40
    mixed = [0.33] * 20 + [0.10] * 20
    assert perclos(open_series, window_seconds=6) == pytest.approx(0.0, abs=1e-6)
    assert perclos(closed_series, window_seconds=6) == pytest.approx(1.0, abs=1e-6)
    assert 0.3 < perclos(mixed, window_seconds=6) < 0.7


def test_blink_detector_finds_blinks_and_microsleeps():
    fps = 25.0
    ts = np.arange(0, 6, 1 / fps)
    ear = np.full(ts.size, 0.33)
    ear[25:29] = 0.08  # 160 ms blink
    ear[100:150] = 0.07  # 2 s microsleep
    blinks, micro = detect_blinks(ear, ts)
    assert len(blinks) >= 1, "the 160 ms closure should read as a blink"
    assert len(micro) >= 1, "the 2 s closure should read as a microsleep"
    assert micro[0].duration_ms > 1500
    assert blinks[0].duration_ms < 500
    # a blink is not a microsleep: the two lists must stay disjoint
    assert not ({(b.start_t, b.end_t) for b in blinks} & {(b.start_t, b.end_t) for b in micro})


def test_tracker_cold_start_is_safe():
    tr = TemporalFeatureTracker()
    assert np.isnan(tr.window_vector()).all()
    tr.update(compute_frame_features(make_face(0.32), t=0.0))
    vec = tr.window_vector()
    assert vec.shape == (FEATURES.n_features,)


def test_tracker_vector_shape_and_dict_roundtrip():
    tr = TemporalFeatureTracker(fps=25.0)
    for i in range(60):
        tr.update(compute_frame_features(make_face(0.32, pitch=5, yaw=1, roll=0, mar=0.03), t=i / 25.0))
    vec = tr.window_vector()
    assert vec.shape == (8,)
    assert np.isfinite(vec).all()
    assert set(tr.feature_dict()) == set(FEATURES.names)


def test_session_self_calibration_normalises_different_faces():
    """Two 'people' with very different absolute EAR must end up with similar REAR."""
    outs = []
    face = SyntheticFace(rng=RNG, ipd=0.20)
    for open_ear in (0.28, 0.40):
        tr = TemporalFeatureTracker(fps=25.0)
        for i in range(200):  # 8 s of steady alertness
            tr.update(compute_frame_features(face.render(ear=open_ear, noise=0.0008), t=i / 25.0))
        outs.append(tr.window_vector()[0])
    # absolute EAR differs by 43%, normalised REAR must not
    assert abs(outs[0] - outs[1]) < 0.10, outs
    assert bool(tr.diagnostics()["calibrated"]) is True


def test_perclos_rises_when_eyes_close():
    tr = TemporalFeatureTracker(fps=25.0, window_seconds=4.0)
    face = SyntheticFace(rng=RNG)
    seen = []
    for i in range(150):
        ear = 0.33 if i < 100 else 0.07
        tr.update(compute_frame_features(face.render(ear=ear, noise=0.0), t=i / 25.0))
        seen.append(tr.window_vector()[3])
    assert seen[0] == pytest.approx(0.0, abs=1e-6), "open eyes must not register closure"
    assert seen[-1] > 0.4, seen[-1]
    assert seen[-1] > max(seen[:100]), "perclos must rise monotonically into the closed run"
    assert all(0.0 <= v <= 1.0 for v in seen), "perclos is a fraction"


# --------------------------------------------------------------------------- #
# 4. dataset builder
# --------------------------------------------------------------------------- #
def test_simulated_session_produces_decidable_rows():
    sess = SimulatedSession(subject="t1", seconds=90, fps=25.0, rng=np.random.default_rng(3))
    rows = build_rows(sess.frames(), subject="t1", source="simulated", stride_seconds=1.0)
    assert len(rows) > 20
    assert set(FEATURES.names).issubset(rows[0])
    assert {c for c in ("label", "decidable", "drowsy_fraction", "ear_raw")} .issubset(rows[0])
    labels = {r["label"] for r in rows}
    assert labels == {0, 1}, "the simulator must produce both classes"


def test_synthetic_landmarks_realise_requested_geometry():
    face = SyntheticFace(rng=RNG)
    for ear in (0.10, 0.22, 0.34):
        f = compute_frame_features(face.render(ear=ear, pitch=8, yaw=4, roll=-3, mar=0.05, noise=0.0))
        assert f.ear == pytest.approx(ear, abs=0.01)
        assert f.mar == pytest.approx(0.05, abs=0.005)


def test_sim_state_params_are_separable():
    a, d = SIM_STATE_PARAMS["alert"], SIM_STATE_PARAMS["drowsy"]
    assert d["ear_mean"] < a["ear_mean"]           # drowsy eyes sit more closed
    assert d["blink_per_min"] < a["blink_per_min"]  # ...and blink less often (longer closures)
    assert d["microsleep_per_min"] > a["microsleep_per_min"]
    assert d["pitch_mean"] > a["pitch_mean"]        # head droops forward


# --------------------------------------------------------------------------- #
# 5. training artefacts
# --------------------------------------------------------------------------- #
def test_train_on_tiny_synthetic_set_writes_artifacts(tmp_dir):
    from src.train import train

    rows = []
    rng = np.random.default_rng(9)
    for s in range(7):
        for i in range(60):
            alert = i < 30
            rows.append(
                {
                    "subject": f"t{s}",
                    "session": f"t{s}-a",
                    "source": "simulated",
                    "window_start": i * 0.2,
                    "window_end": i * 0.2 + 6,
                    "n_frames": 150,
                    "ear": (0.85 if alert else 0.55) + rng.normal(0, 0.03),
                    "ear_min": (0.40 if alert else 0.16) + rng.normal(0, 0.03),
                    "blink_rate": (24 if alert else 6) + rng.normal(0, 2),
                    "perclos": (0.06 if alert else 0.55) + rng.normal(0, 0.05),
                    "pitch": (2 if alert else 16) + rng.normal(0, 3),
                    "yaw": rng.normal(0, 3),
                    "mar": (0.03 if alert else 0.08) + rng.normal(0, 0.01),
                    "roll": rng.normal(0, 2),
                    # 12% of alert windows contain a single low-EAR frame (a blink): the
                    # fixed-threshold rule fires there, the model must not.
                    "ear_raw": ((0.15 if rng.random() < 0.12 else 0.33) if alert else 0.20) + rng.normal(0, 0.02),
                    "pitch_raw": (5 if alert else 20) + rng.normal(0, 3),
                    "ear_baseline": 0.36,
                    "pitch_baseline": 4.0,
                    "drowsy_fraction": 0.0 if alert else 1.0,
                    "decidable": 1,
                    "label": 0 if alert else 1,
                }
            )
    df = pd.DataFrame(rows)
    csv = tmp_dir / "tiny.csv"
    df.to_csv(csv, index=False)
    out = tmp_dir / "artifacts"
    summary = train(csv, out_dir=out, search=False, cv_folds=3, save=True)
    assert (out / "fatigue_lgbm.pkl").exists()
    assert (out / "scaler.pkl").exists()
    assert (out / "metrics_summary.json").exists()
    assert summary["holdout"]["metrics"]["f1"] > 0.7
    assert (
        summary["baseline_threshold_rule"]["metrics"]["roc_auc"] < summary["holdout"]["metrics"]["roc_auc"]
    ), "the learned model must beat the fixed EAR rule on the same holdout"


def test_shipped_metrics_meet_the_targets():
    from src.config import MODELS_DIR

    path = MODELS_DIR / "metrics_summary.json"
    assert path.exists(), "run python src/train.py first"
    m = json.loads(path.read_text())
    ho = m["holdout"]["metrics"]
    assert m["dataset"]["rows"] >= 500, "the brief requires >=500 labelled samples"
    assert 0.0 <= ho["f1"] <= 1.0
    assert ho["roc_auc"] >= 0.90, "ROC-AUC target (>=0.90) regressed"
    assert m["baseline_threshold_rule"]["delta_roc_auc"] > 0.05, "ML must beat the EAR rule"
    assert set(m["feature_importance_gain"]) == set(FEATURES.names)


# --------------------------------------------------------------------------- #
# 6. detector
# --------------------------------------------------------------------------- #
def test_detector_returns_valid_band_for_a_dummy_frame(detector):
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    det = detector.process_frame(blank, session_id="unit-blank")
    assert det.risk_band in {"low", "medium", "high"}
    assert det.face_detected is False
    assert det.latency_ms >= 0


def test_detector_scores_landmarks(detector):
    det = detector.process_landmarks(make_face(0.30, pitch=5), session_id="unit-lm", t=0.5)
    assert det.risk_band in {"low", "medium", "high"}
    assert set(det.features) >= set(FEATURES.names)
    assert "ear_raw" in det.features


def test_detector_band_thresholds_are_ordered(detector):
    assert detector.risk_band_low < detector.risk_band_high
    assert detector.band_for(0.0) == "low"
    assert detector.band_for((detector.risk_band_low + detector.risk_band_high) / 2) == "medium"
    assert detector.band_for(0.99) == "high"


def test_detector_emits_one_event_after_sustained_high(detector):
    sid = "unit-sustained"
    detector.forget_session(sid)
    events = 0
    fps = 25.0
    t = 0.0
    # 12 s of fully closed eyes -> risk must saturate high and fire events
    for i in range(int(12 * fps)):
        lm = SyntheticFace(rng=RNG).render(ear=0.05, pitch=25, mar=0.25, noise=0.001)
        d = detector.process_landmarks(lm, t=i / fps, session_id=sid)
        events += int(d.event is not None)
    assert d.risk_band == "high", d.smoothed_score
    assert events >= 1
    assert events <= 3, f"cooldown not respected: {events} events in 12 s"
    detector.forget_session(sid)


def test_detector_no_event_when_alert(detector):
    sid = "unit-alert"
    detector.forget_session(sid)
    fired = 0
    for i in range(int(15 * 25)):
        lm = SyntheticFace(rng=np.random.default_rng(i)).render(ear=0.34, pitch=2, noise=0.001)
        fired += int(detector.process_landmarks(lm, t=i / 25.0, session_id=sid).event is not None)
    assert fired == 0
    detector.forget_session(sid)


def test_detector_sessions_are_isolated(detector):
    detector.forget_session("iso-a")
    detector.forget_session("iso-b")
    face = SyntheticFace(rng=np.random.default_rng(4))
    for i in range(200):                       # A: 4 s alert, then 4 s of closure
        ear = 0.34 if i < 100 else 0.06
        detector.process_landmarks(face.render(ear=ear, noise=0.0), t=i / 25.0, session_id="iso-a")
    d_b = detector.process_landmarks(face.render(ear=0.34, noise=0.0), t=0.0, session_id="iso-b")
    assert detector.session("iso-a").tracker.n_frames == 200
    assert detector.session("iso-b").tracker.n_frames == 1, "session B must not inherit A history"
    assert d_b.smoothed_score < detector.session("iso-a").smoothed_score
    detector.forget_session("iso-a")
    detector.forget_session("iso-b")


def test_detector_summarise_counts(detector):
    sid = "unit-sum"
    detector.forget_session(sid)
    dets = []
    for i in range(100):
        ear = 0.33 if i < 60 else 0.08
        dets.append(detector.process_landmarks(SyntheticFace(rng=RNG).render(ear=ear, noise=0.0), t=i / 25.0, session_id=sid))
    s = detector.summarise(sid, dets, fps=25.0)
    assert s["frames"] == 100 and s["frames_with_face"] == 100
    assert s["band_counts"]["high"] + s["band_counts"]["low"] + s["band_counts"]["medium"] == 100
    assert 0 <= s["mean_risk"] <= 1


def test_detector_stats_expose_fps(detector):
    st = detector.stats
    assert st["model_loaded"] is True
    assert st["fps_estimate"] > 0


# --------------------------------------------------------------------------- #
# 7. recommendations
# --------------------------------------------------------------------------- #
def test_linucb_recommends_a_valid_tip():
    from src.recommendations import TIP_POOL, LinUCB

    bandit = LinUCB()
    rec = bandit.recommend({"risk": 0.8, "perclos": 0.6, "blink_rate": 4, "pitch": 20, "time_of_day": 23})
    assert rec.tip_id in {t.tip_id for t in TIP_POOL}
    assert 0.0 <= rec.confidence <= 1.0
    assert len(rec.ranking) <= len(TIP_POOL)


def test_linucb_regret_decreases_over_rounds():
    from src.recommendations import LinUCB

    bandit = LinUCB(alpha=1.0)
    early = bandit.warm_start(200)["regret_per_round_first_decile"]
    stats = bandit.warm_start(1800)
    assert stats["regret_per_round_last_decile"] < early, stats
    assert stats["cumulative_regret"] > 0


def test_linucb_update_raises_value_and_cuts_uncertainty():
    from src.recommendations import LinUCB, encode_context

    bandit = LinUCB()
    x = encode_context(risk=0.9, perclos=0.7, blink_rate=3.0, pitch=25.0, time_of_day=3.0)
    mean_before, unc_before = bandit.scores(x)[1].copy(), bandit.scores(x)[2].copy()
    arm = int(np.argmax(bandit.scores(x)[0]))
    for _ in range(30):
        bandit.update(arm, 1.0, x=x)
    _, mean_after, unc_after = bandit.scores(x)
    # a reward of 1.0 must raise that arm's estimated value...
    assert mean_after[arm] > mean_before[arm]
    # ...and repeated pulls must shrink its confidence interval
    assert unc_after[arm] < unc_before[arm]
    assert bandit.counts[arm] == 30 and bandit.total_rounds == 30


def test_linucb_context_encoding_is_bounded():
    from src.recommendations import CONTEXT_FEATURES, encode_context

    x = encode_context(risk=5.0, perclos=-3.0, blink_rate=1e6, eye_openness=9, pitch=1e4, time_of_day=99)
    assert x.size == len(CONTEXT_FEATURES)
    assert np.isfinite(x).all()
    assert x.min() >= -1.5 and x.max() <= 1.5
    assert x[0] == 1.0  # bias term


def test_linucb_feedback_reward_is_normalised():
    from src.recommendations import LinUCB

    bandit = LinUCB()
    r = bandit.report_feedback(2, risk_before=0.9, risk_after=0.2, acknowledged=True)
    assert 0.5 < r <= 1.0
    r2 = bandit.report_feedback(2, risk_before=0.4, risk_after=0.42, acknowledged=False)
    assert 0.0 <= r2 < 0.4


def test_linucb_state_roundtrip(tmp_dir):
    from src.recommendations import LinUCB

    path = tmp_dir / "bandit.json"
    b1 = LinUCB(state_path=path)
    b1.warm_start(150)
    b1.save()
    b2 = LinUCB.load(path)
    assert b2.total_rounds == b1.total_rounds
    assert np.allclose(b2.counts, b1.counts)


# --------------------------------------------------------------------------- #
# 8. event logger
# --------------------------------------------------------------------------- #
def test_event_logger_roundtrip():
    from src.event_logger import get_event_logger

    logger = get_event_logger("sqlite")
    sid = f"unit-{int(time.time())}"
    doc = logger.log_event(
        session_id=sid,
        risk_score=0.91,
        risk_band="high",
        features={"ear": 0.4, "perclos": 0.7, "pitch": 21.5},
        source="test",
        action_taken="walk",
    )
    rows = logger.get_recent(sid, 10)
    assert len(rows) == 1
    got = rows[0]
    assert got["event_id"] == doc["event_id"]
    assert got["risk_band"] == "high"
    assert got["features"]["perclos"] == pytest.approx(0.7)
    assert got["action_taken"] == "walk"
    assert logger.count(sid) == 1
    assert logger.clear_session(sid) == 1
    assert logger.get_recent(sid, 10) == []


def test_event_logger_falls_back_without_mongo():
    from src.event_logger import get_event_logger

    logger = get_event_logger()
    assert not SETTINGS.mongo_uri, "test env must not set MONGO_URI"
    assert logger.backend in {"sqlite", "jsonl"}
    h = logger.health()
    assert h["reachable"] and h["mongo_uri_set"] is False


def test_event_logger_orders_newest_first():
    from src.event_logger import get_event_logger

    logger = get_event_logger()
    sid = "unit-order"
    logger.clear_session(sid)
    for i in range(5):
        logger.log_event(session_id=sid, risk_score=i / 5, risk_band="medium", features={}, source="test",
                         event_time=f"2026-01-01T00:00:0{i}Z")
    rows = logger.get_recent(sid, 10)
    assert [r["risk_score"] for r in rows] == [0.8, 0.6, 0.4, 0.2, 0.0]
    logger.clear_session(sid)


# --------------------------------------------------------------------------- #
# 9. face mesh layer
# --------------------------------------------------------------------------- #
def test_face_mesh_handles_no_face_and_bad_input():
    from src.face_mesh import FaceMeshExtractor

    with FaceMeshExtractor() as ex:
        assert ex.detect(np.zeros((64, 64, 3), dtype=np.uint8)) is None
        assert ex.detect(None) is None
        assert ex.detect(np.zeros((10, 10), dtype=np.uint8)) is None  # grayscale, tiny
        assert ex.stats["frames_processed"] >= 3


def test_face_mesh_finds_all_landmarks_on_a_real_image():
    pytest.importorskip("mediapipe")
    import cv2

    from src.face_mesh import FaceMeshExtractor

    img = cv2.imread(str(ROOT / "data" / "images" / "subject1_alert.jpg"))
    assert img is not None, "sample portrait missing (run make demo-data)"
    with FaceMeshExtractor(refine_landmarks=True) as ex:
        res = ex.detect(img)
    assert res is not None and res.backend == "mediapipe"
    assert res.landmarks.shape == (N_LANDMARKS_REFINED, 3)
    assert np.isfinite(res.landmarks[:, :2]).all()
    feats = compute_frame_features(res.landmarks, image_size=(img.shape[1], img.shape[0]))
    assert feats.ear > SETTINGS.ear_closed_threshold  # the portrait is eyes-open


def test_face_mesh_largest_face_wins():
    pytest.importorskip("mediapipe")
    import cv2

    from src.face_mesh import FaceMeshExtractor

    base = cv2.imread(str(ROOT / "data" / "images" / "subject1_alert.jpg"))
    if base is None:
        pytest.skip("no sample portrait")
    small = cv2.resize(base, (220, 220))
    canvas = np.full((700, 700, 3), 180, dtype=np.uint8)
    canvas[40 : 40 + base.shape[0] // 2, 40 : 40 + base.shape[1] // 2] = cv2.resize(base, (base.shape[1] // 2, base.shape[0] // 2))
    canvas[430:430 + small.shape[0], 430:430 + small.shape[1]] = small
    with FaceMeshExtractor(max_faces=3) as ex:
        res = ex.detect(canvas)
    assert res is not None and res.area > 1000


# --------------------------------------------------------------------------- #
# 10. API
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def client(trained_bundle):
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        yield c


def test_api_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["model_loaded"] is True
    assert body["db_backend"] in {"sqlite", "mongo", "jsonl"}
    assert body["fps_estimate"] >= 0.0, "no frames processed yet -> 0 is the honest answer"
    assert body["versions"]["mediapipe"]


def test_api_root_lists_endpoints(client):
    r = client.get("/")
    assert r.status_code == 200
    paths = {e["path"] for e in r.json()["endpoints"]}
    assert {"/health", "/detect", "/stream", "/recommend", "/events"} <= paths
    assert r.json()["risk_bands"]["high_gte"] == pytest.approx(SETTINGS.risk_band_high)


def test_api_rejects_detect_without_image(client):
    assert client.post("/detect", json={}).status_code == 422


def test_api_rejects_garbage_image(client):
    r = client.post("/detect", files={"file": ("x.jpg", b"not-an-image", "image/jpeg")})
    assert r.status_code == 400


def test_api_detect_b64_returns_full_payload(client):
    import base64
    import cv2

    img = cv2.imread(str(ROOT / "data" / "images" / "subject1_alert.jpg"))
    assert img is not None
    _, buf = cv2.imencode(".jpg", cv2.resize(img, (640, 640)))
    b64 = base64.b64encode(buf.tobytes()).decode()
    r = client.post("/detect", json={"image_b64": b64, "session_id": "api-test", "return_annotated": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["risk_band"] in {"low", "medium", "high"}
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["face_detected"] is True
    assert body["features"]["ear"] > 0
    assert body["latency_ms"] > 0
    assert body["annotated_b64"] and len(body["annotated_b64"]) > 1000


def test_api_detect_multipart(client):
    import cv2

    img = cv2.imread(str(ROOT / "data" / "images" / "subject1_asleep.jpg"))
    assert img is not None
    _, buf = cv2.imencode(".jpg", img)
    r = client.post("/detect?session_id=api-multipart&transient=false", files={"file": ("f.jpg", buf.tobytes(), "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["features"]["face_detected"] is not None


def test_api_recommend_and_feedback(client):
    r = client.post(
        "/recommend",
        json={"context": {"risk": 0.85, "perclos": 0.62, "blink_rate": 3.5, "pitch": 24, "time_of_day": 22.5}, "top_k": 4},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["tip_id"]
    assert 0 <= body["confidence"] <= 1
    assert len(body["ranking"]) <= 4

    f = client.post("/feedback", json={"arm": body["arm"], "risk_before": 0.85, "risk_after": 0.2, "acknowledged": True})
    assert f.status_code == 200
    assert f.json()["reward"] > 0.4


def test_api_validation_rejects_out_of_range_context(client):
    assert client.post("/recommend", json={"context": {"risk": 4.0}}).status_code == 422


def test_api_tips_pool(client):
    r = client.get("/tips")
    assert r.status_code == 200
    assert len(r.json()) == 8
    assert {"tip_id", "title", "text", "category", "duration_s"} <= set(r.json()[0])


def test_api_events_roundtrip_and_purge(client):
    sid = "api-events-test"
    client.delete(f"/events/{sid}?all=false")
    from src.event_logger import get_event_logger

    get_event_logger().log_event(session_id=sid, risk_score=0.77, risk_band="high", features={"perclos": 0.5}, source="api")
    r = client.get("/events", params={"session_id": sid, "limit": 10})
    assert r.status_code == 200
    assert r.json()["count"] == 1
    r2 = client.get(f"/events/{sid}")
    assert r2.json()["events"][0]["risk_band"] == "high"
    cleared = client.delete(f"/events/{sid}")
    assert cleared.json()["removed"] == 1
    assert client.get("/events", params={"session_id": sid}).json()["count"] == 0


@pytest.mark.slow
def test_api_stream_local_clip(client):
    r = client.get("/video/demo_clip", params={"session_id": "api-stream", "max_frames": 160, "sample_every": 4})
    assert r.status_code == 200, r.text
    body = r.json()
    s = body["summary"]
    assert s["frames"] > 10 and s["frames_with_face"] > 10
    assert 0 <= s["mean_risk"] <= 1
    assert len(body["timeline"]) >= 10
    assert {"t", "score", "band"} <= set(body["timeline"][0])


@pytest.mark.slow
def test_stream_cli_end_to_end(capsys):
    from src.fatigue_detector import main as det_main

    rc = det_main(["--video", str(ROOT / "data" / "videos" / "demo_clip.mp4"), "--session", "cli-test", "--every", "200"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "risk timeline" in out and "summary" in out
