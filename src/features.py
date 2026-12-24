"""Facial-geometry feature engine: landmarks -> fatigue feature vector.

All functions here are **pure** (``ndarray`` in, numbers out) so they can be
unit-tested without a camera, and are shared verbatim by the offline dataset
builder, the training script, the streaming detector and the API.

Features produced (``src.config.FEATURES``, 8 dims, in this exact order)
------------------------------------------------------------------------
ear         smoothed Eye Aspect Ratio, mean of both eyes
ear_min     minimum EAR inside the temporal window (captures microsleeps)
blink_rate  blinks per minute over the window (closed -> open transitions)
perclos     fraction of the window with eyes closed (p80-style, 0..1)
pitch       head nod angle, degrees (+ = chin dropping forward)
yaw         head turn angle, degrees (+ = turning to the subject's left)
mar         Mouth Aspect Ratio (yawn / slack-jaw signal)
roll        head tilt, degrees (ear to shoulder)

Definitions
-----------
EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)   on MediaPipe's 6-point eye contour.
MAR = (|upper-lower| + |corners vertical|) / (2 * |corner horizontal|).
PERCLOS = #frames(EAR < ear_closed_threshold) / #frames in window.

CLI
---
    python src/features.py --video data/videos/sample_drowsy.mp4
    python src/features.py --video data/videos/sample_drowsy.mp4 --out data/labels/timeline.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Iterable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

#: neutral (upright) nose-between-eyes-and-chin ratio, calibrated on the labelled
#: clips: 0.37 when upright, ~0.46 when the head has dropped forward.
GEOMETRIC_PITCH_NEUTRAL = 0.37

from src.config import (  # noqa: E402
    FEATURES,
    PnP_MAX_DEGREES,
    LEFT_EYE,
    LEFT_MOUTH_CORNER,
    LOWER_LIP_MID,
    N_LANDMARKS_REFINED,
    PNP_IMAGE_INDICES,
    PnP_OBJECT_POINTS,
    RIGHT_EYE,
    RIGHT_MOUTH_CORNER,
    SETTINGS,
    UPPER_LIP_MID,
    get_logger,
)
from src.face_mesh import FaceMeshExtractor, iter_frames  # noqa: E402

log = get_logger("aura.features")

Landmarks = np.ndarray  # (>=34, 3) or (478, 3) normalised x,y[,z]; NaN = unknown


# --------------------------------------------------------------------------- #
# Geometry primitives
# --------------------------------------------------------------------------- #
def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def _nan_geom_mean(parts: Sequence[float]) -> float:
    """Mean that returns NaN only if *every* part is NaN (partial-data tolerant)."""
    vals = [p for p in parts if np.isfinite(p)]
    return float(np.mean(vals)) if vals else float("nan")


def eye_aspect_ratio(six_points: Sequence[Sequence[float]]) -> float:
    """EAR from the 6 canonical eye landmarks (``config.LEFT_EYE`` order).

    Layout: 0 outer corner, 1-2 upper lid, 3 inner corner, 4-5 lower lid.
    Vertical openings are normalised by the palpebral fissure width, so EAR is
    invariant to face scale / camera distance.
    """
    p = np.asarray(six_points, dtype=float)
    if p.shape != (6, 2) and p.shape != (6, 3):
        raise ValueError(f"expected 6 eye landmarks, got shape {p.shape}")
    if not np.isfinite(p[:, :2]).all():
        return float("nan")
    vertical = _dist(p[1], p[5]) + _dist(p[2], p[4])
    horizontal = _dist(p[0], p[3])
    if horizontal <= 1e-9:
        return float("nan")
    return float(vertical / (2.0 * horizontal))


def gather_eye_points(landmarks: Landmarks, indices: Sequence[int]) -> np.ndarray:
    lm = np.asarray(landmarks, dtype=float)
    return lm[list(indices), :2]


def ear_both_eyes(landmarks: Landmarks) -> tuple[float, float, float]:
    """Return ``(left, right, mean)`` EAR; ``mean`` uses whichever eyes are valid."""
    lm = np.asarray(landmarks, dtype=float)
    l = eye_aspect_ratio(gather_eye_points(lm, LEFT_EYE)) if lm.shape[0] > max(LEFT_EYE) else float("nan")
    r = eye_aspect_ratio(gather_eye_points(lm, RIGHT_EYE)) if lm.shape[0] > max(RIGHT_EYE) else float("nan")
    return l, r, _nan_geom_mean([l, r])


def mouth_aspect_ratio(landmarks: Landmarks) -> float:
    """MAR: vertical lip opening normalised by lip width (yawn / slack jaw)."""
    lm = np.asarray(landmarks, dtype=float)
    need = max(LEFT_MOUTH_CORNER, RIGHT_MOUTH_CORNER, UPPER_LIP_MID, LOWER_LIP_MID)
    if lm.shape[0] <= need:
        return float("nan")
    pts = lm[[LEFT_MOUTH_CORNER, RIGHT_MOUTH_CORNER, UPPER_LIP_MID, LOWER_LIP_MID], :2]
    if not np.isfinite(pts).all():
        return float("nan")
    left, right, upper, lower = pts
    vertical = _dist(upper, lower)
    horizontal = _dist(left, right)
    if horizontal <= 1e-9:
        return float("nan")
    return float(vertical / horizontal)


def inter_ocular_distance(landmarks: Landmarks) -> float:
    """Outer-corner to outer-corner eye distance (normalised units) = scale proxy."""
    lm = np.asarray(landmarks, dtype=float)
    if lm.shape[0] <= max(max(LEFT_EYE), max(RIGHT_EYE)):
        return float("nan")
    left_outer, right_outer = lm[LEFT_EYE[0], :2], lm[RIGHT_EYE[0], :2]
    if not np.isfinite(left_outer).all() or not np.isfinite(right_outer).all():
        return float("nan")
    return _dist(left_outer, right_outer)


# --------------------------------------------------------------------------- #
# Head pose
# --------------------------------------------------------------------------- #
def _camera_matrix(width: int, height: int) -> np.ndarray:
    """Approximate intrinsics: focal length ~= image width for a typical webcam."""
    focal = float(width)
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])


def rotation_matrix_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose a rotation matrix into ``(pitch, yaw, roll)`` in degrees.

    Uses the intrinsic-XYZ convention of the image-aligned camera frame (x
    right, y down, z into the screen).  Pitch and roll signs are chosen to agree
    with :func:`head_pose_geometric`: **chin dropping forward gives positive
    pitch**, and a clockwise-in-image head tilt gives positive roll.
    """
    pitch = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return math.degrees(pitch), math.degrees(yaw), -math.degrees(roll)


def head_pose_solvepnp(landmarks: Landmarks, image_size: tuple[int, int]) -> tuple[float, float, float]:
    """6-point solvePnP head pose, with an anti-flip validity check.

    ``SOLVEPNP_EPNP`` gives a deterministic initial solution (the 6 points are
    non-coplanar), refined with ``SOLVEPNP_ITERATIVE``.  A solution whose
    reprojection error is high or whose angles exceed ``PnP_MAX_DEGREES`` is
    rejected as a front/back ambiguity flip — the caller then uses the
    geometric approximation instead of a bogus 160-degree "pitch".
    """
    lm = np.asarray(landmarks, dtype=float)
    w, h = int(image_size[0]), int(image_size[1])
    if w <= 0 or h <= 0 or lm.shape[0] <= max(PNP_IMAGE_INDICES):
        return (float("nan"),) * 3
    obj = np.array(PnP_OBJECT_POINTS, dtype=np.float64)
    img_pts = lm[list(PNP_IMAGE_INDICES), :2].astype(np.float64)
    img_pts[:, 0] *= w
    img_pts[:, 1] *= h
    if not np.isfinite(img_pts).all():
        return (float("nan"),) * 3
    cam = _camera_matrix(w, h)
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, img_pts, cam, None, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            raise cv2.error
        ok, rvec, tvec = cv2.solvePnP(obj, img_pts, cam, None, rvec=rvec, tvec=tvec, useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:  # pragma: no cover - OpenCV internals
        return (float("nan"),) * 3
    if not ok:
        return (float("nan"),) * 3
    R, _ = cv2.Rodrigues(rvec)
    pose = rotation_matrix_to_euler(R)
    if not np.isfinite(pose).all() or max(abs(p) for p in pose) > PnP_MAX_DEGREES:
        return (float("nan"),) * 3
    # reprojection sanity check
    proj, _ = cv2.projectPoints(obj, rvec, tvec, cam, None)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))
    if err > max(0.06 * min(w, h), 12.0):
        return (float("nan"),) * 3
    return pose


def head_pose_geometric(landmarks: Landmarks) -> tuple[float, float, float]:
    """Camera-free pose approximation (also works on the Haar fallback backend).

    * roll  — angle of the line joining the two eye centres (clockwise positive).
    * pitch — vertical position of the nose tip between eyes and chin; a head
      dropping forward moves the nose *down* toward the chin line, raising this.
    * yaw   — horizontal offset of the nose from the eye mid-point, / IPD.

    These are monotone proxies, not metric angles; they exist so the pipeline
    keeps producing a usable vector when ``solvePnP`` intrinsics are unknown.
    """
    lm = np.asarray(landmarks, dtype=float)
    if lm.shape[0] <= 152:
        return (float("nan"),) * 3
    le, re = lm[LEFT_EYE[3], :2], lm[RIGHT_EYE[0], :2]  # inner-ish corners
    nose, chin = lm[1, :2], lm[152, :2]
    if not (np.isfinite(le).all() and np.isfinite(re).all() and np.isfinite(nose).all()):
        return (float("nan"),) * 3
    eye_mid = (le + re) / 2.0
    # image y grows downward, so a clockwise tilt gives a negative atan2 here
    roll = -math.degrees(math.atan2(re[1] - le[1], re[0] - le[0]))
    ipd = _dist(le, re)
    # sign chosen to match head_pose_solvepnp (verified on synthetic warps):
    # a face turned toward the image-left yields positive yaw in both methods.
    yaw = -math.degrees(math.atan2(nose[0] - eye_mid[0], max(ipd, 1e-6)) * 2.0)
    pitch = float("nan")
    if np.isfinite(chin).all():
        span = chin[1] - eye_mid[1]
        if abs(span) > 1e-6:
            ratio = (nose[1] - eye_mid[1]) / span
            pitch = math.degrees((ratio - GEOMETRIC_PITCH_NEUTRAL) * 2.0)
    return pitch, yaw, roll


def head_pose(
    landmarks: Landmarks,
    image_size: tuple[int, int] | None = None,
    *,
    method: str = "auto",
) -> tuple[float, float, float]:
    """Return ``(pitch, yaw, roll)`` in degrees using the best available method."""
    if method in ("auto", "solvepnp") and image_size:
        pose = head_pose_solvepnp(landmarks, image_size)
        if np.isfinite(pose).all():
            return pose
        if method == "solvepnp":
            return pose
    return head_pose_geometric(landmarks)


# --------------------------------------------------------------------------- #
# Temporal series primitives
# --------------------------------------------------------------------------- #
def exponential_moving_average(values: Sequence[float] | np.ndarray, alpha: float) -> np.ndarray:
    """EMA of a 1-D series; NaN samples leave the state unchanged (robust to
    frames where a landmark set is unavailable)."""
    alpha = float(np.clip(alpha, 1e-3, 1.0))
    out = np.full(len(values), np.nan, dtype=float)
    state = float("nan")
    for i, v in enumerate(values):
        v = float(v)
        if np.isfinite(v):
            state = v if not np.isfinite(state) else alpha * v + (1.0 - alpha) * state
        out[i] = state
    return out


def is_closed_series(ear_series: Sequence[float], threshold: float | None = None) -> np.ndarray:
    """Boolean 'eye closed' mask for an EAR series (NaN treated as unknown/False)."""
    thr = SETTINGS.ear_closed_threshold if threshold is None else threshold
    arr = np.asarray(ear_series, dtype=float)
    return np.where(np.isfinite(arr), arr < thr, False)


def perclos(
    ear_series: Sequence[float],
    *,
    threshold: float | None = None,
    window_seconds: float | None = None,
    timestamps: Sequence[float] | None = None,
    fps: float | None = None,
) -> float:
    """Fraction of recent time the eyes were closed (0..1).

    The classical PERCLOS p80 measures closure over 60 s; for an interactive
    alerting system we use a short sliding window (default
    ``SETTINGS.window_seconds``) so a microsleep is flagged within seconds.
    With ``timestamps`` the measure is time-weighted (trapezoidal); otherwise it
    is sample-weighted using the assumed ``fps``.
    """
    arr = np.asarray(ear_series, dtype=float)
    if arr.size == 0:
        return float("nan")
    thr = SETTINGS.ear_closed_threshold if threshold is None else threshold
    win = SETTINGS.window_seconds if window_seconds is None else window_seconds

    if timestamps is not None:
        ts = np.asarray(timestamps, dtype=float)
        keep = ts > ts[-1] - win
        arr_w, ts_w = arr[keep], ts[keep]
        if ts_w.size == 0:
            arr_w, ts_w = arr[-1:], ts[-1:]
        return float(np.clip(_closed_time_fraction(arr_w, ts_w, thr), 0.0, 1.0))

    step = 1.0 / (fps or SETTINGS.fps)
    n = max(1, int(round(win / step)))
    arr_w = arr[-n:]
    closed = np.where(np.isfinite(arr_w), arr_w < thr, 0.0)
    span = max(arr_w.size - 1, 1) * step
    return float(np.clip((closed.sum() * step) / max(span, step), 0.0, 1.0))


def _closed_time_fraction(ear: np.ndarray, ts: np.ndarray, thr: float) -> float:
    """Time-weighted closed fraction using trapezoidal integration of the mask."""
    mask = np.where(np.isfinite(ear), (ear < thr).astype(float), 0.0)
    if ts.size < 2:
        return float(mask.mean()) if mask.size else 0.0
    dt = np.diff(ts)
    total = dt.sum()
    if total <= 0:
        return float(mask.mean())
    return float((dt * mask[:-1]).sum() / total)


@dataclass
class Blink:
    """A single blink: eyelids descend below ``close_threshold`` and recover."""

    start_t: float
    end_t: float
    min_ear: float

    @property
    def duration_ms(self) -> float:
        return max(0.0, (self.end_t - self.start_t) * 1000.0)


def detect_blinks(
    ear_series: Sequence[float],
    timestamps: Sequence[float] | None = None,
    *,
    close_threshold: float | None = None,
    open_threshold: float | None = None,
    min_closed_seconds: float = 0.05,
    max_blink_seconds: float = 0.5,
    microsleep_seconds: float = 1.5,
) -> tuple[list[Blink], list[Blink]]:
    """Hysteresis blink detector.

    Returns ``(blinks, microsleeps)``.  Hysteresis (close below
    ``close_threshold``, re-open above ``open_threshold``) removes the chatter
    you get when EAR hovers near the threshold during a slow eyelid roll.
    Events longer than ``microsleep_seconds`` are reported separately — those
    are the ones that actually matter for an alert.
    """
    arr = np.asarray(ear_series, dtype=float)
    n = arr.size
    if n == 0:
        return [], []
    ts = (
        np.asarray(timestamps, dtype=float)
        if timestamps is not None
        else np.arange(n) / (SETTINGS.fps)
    )
    close_thr = SETTINGS.ear_closed_threshold if close_threshold is None else close_threshold
    open_thr = SETTINGS.ear_open_threshold if open_threshold is None else open_threshold

    blinks: list[Blink] = []
    microsleeps: list[Blink] = []
    in_blink = False
    start_i = 0
    for i, v in enumerate(arr):
        if not np.isfinite(v):
            continue
        if not in_blink:
            if v < close_thr:
                in_blink, start_i = True, i
        else:
            if v > open_thr:
                dur = ts[i] - ts[start_i]
                chunk = arr[start_i : i + 1]
                finite = chunk[np.isfinite(chunk)]
                ev = Blink(float(ts[start_i]), float(ts[i]), float(finite.min()) if finite.size else float("nan"))
                if dur >= min_closed_seconds:
                    (microsleeps if dur >= microsleep_seconds else blinks).append(ev)
                in_blink = False
    if in_blink:  # still closed at the end of the series
        dur = ts[-1] - ts[start_i]
        chunk = arr[start_i:]
        finite = chunk[np.isfinite(chunk)]
        ev = Blink(float(ts[start_i]), float(ts[-1]), float(finite.min()) if finite.size else float("nan"))
        (microsleeps if dur >= microsleep_seconds else blinks).append(ev)
    return blinks, microsleeps


def blink_rate_per_minute(
    blinks: Sequence[Blink],
    *,
    window_seconds: float | None = None,
    elapsed_seconds: float | None = None,
    include_microsleeps: bool = False,
) -> float:
    """Blinks/minute over the observation window (extrapolated if it is short)."""
    n = len(blinks) if include_microsleeps else len([b for b in blinks if b.duration_ms < 1500])
    span = float(elapsed_seconds or window_seconds or SETTINGS.window_seconds)
    span = max(span, 1e-3)
    if span < 2.0:  # too short to divide by — refuse to invent a rate
        return float("nan")
    return float(n * 60.0 / span)


def smooth_series(values: Sequence[float], window: int = 5) -> np.ndarray:
    """Centred moving average (hand-rolled so NaNs do not poison neighbours)."""
    arr = np.asarray(values, dtype=float)
    if window <= 1 or arr.size == 0:
        return arr.copy()
    out = np.empty_like(arr)
    half = window // 2
    for i in range(arr.size):
        lo, hi = max(0, i - half), min(arr.size, i + half + 1)
        chunk = arr[lo:hi]
        chunk = chunk[np.isfinite(chunk)]
        out[i] = float(chunk.mean()) if chunk.size else np.nan
    return out


# --------------------------------------------------------------------------- #
# Frame-level feature computation
# --------------------------------------------------------------------------- #
@dataclass
class FrameFeatures:
    """Instantaneous (single-frame) geometry, before temporal aggregation."""

    t: float
    ear: float
    ear_left: float
    ear_right: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    ipd: float
    face_detected: bool = True
    eye_openness: float = float("nan")  # EAR relative to this subject's neutral open

    def as_dict(self) -> dict[str, float]:
        d = self.__dict__.copy()
        d["face_detected"] = float(self.face_detected)
        return {k: (round(float(v), 6) if isinstance(v, (int, float, np.floating)) else v) for k, v in d.items()}


def compute_frame_features(
    landmarks: Landmarks,
    *,
    t: float = 0.0,
    image_size: tuple[int, int] | None = None,
    method: str | None = None,
) -> FrameFeatures:
    """Pure function: one landmark set -> one :class:`FrameFeatures`.

    Pass only the landmark rows you have; unknown rows must be ``NaN`` rather
    than zero so downstream features degrade gracefully instead of lying.
    """
    lm = np.asarray(landmarks, dtype=float)
    if lm.ndim != 2 or lm.shape[1] < 2:
        raise ValueError(f"landmarks must be (N, 2) or (N, 3), got {lm.shape}")
    # Normalise to (478, 3): append an NaN z-column if needed, then NaN-pad the
    # landmark rows so index -> anatomy mapping is preserved for short inputs.
    if lm.shape[1] == 2:
        lm = np.hstack([lm, np.full((lm.shape[0], 1), np.nan)])
    if lm.shape[0] < N_LANDMARKS_REFINED:
        lm = np.vstack([lm, np.full((N_LANDMARKS_REFINED - lm.shape[0], 3), np.nan)])
    method = method or SETTINGS.pose_method
    lm2 = lm[:, :2]
    el, er, e = ear_both_eyes(lm2)
    mar = mouth_aspect_ratio(lm2)
    pitch, yaw, roll = head_pose(lm2, image_size, method=method)
    ipd = inter_ocular_distance(lm2)
    openness = float("nan")
    if np.isfinite(e) and np.isfinite(ipd) and ipd > 1e-6:
        openness = float(np.clip(e / 0.30, 0.0, 1.6))  # 0.30 = canonical open EAR
    return FrameFeatures(
        t=float(t),
        ear=float(e),
        ear_left=float(el),
        ear_right=float(er),
        mar=float(mar),
        pitch=float(pitch),
        yaw=float(yaw),
        roll=float(roll),
        ipd=float(ipd),
        face_detected=bool(np.isfinite(e)),
        eye_openness=openness,
    )


# --------------------------------------------------------------------------- #
# Temporal window -> model vector
# --------------------------------------------------------------------------- #
@dataclass
class TemporalFeatureTracker:
    """Rolling-window state machine that converts a frame stream into vectors.

    The window holds ``window_seconds`` of smoothed features and is used for
    PERCLOS + blink-rate + ``ear_min``; scalars are additionally EMA-smoothed
    across the whole session so the reported value does not flap between frames.

    **Session self-calibration.**  Everyone's eyelids are different shapes, so the
    absolute EAR of a "wide open" eye ranges roughly 0.25-0.40 across people — which
    would make a fixed threshold person-dependent.  The tracker therefore maintains a
    running baseline (the ``ear_baseline_quantile`` quantile of everything this session
    has seen, resampled every ``baseline_sample_seconds``) and the model vector uses

    * ``ear`` = REAR = smoothed EAR / open-eye baseline      (~1.0 open, ~0.35 shut)
    * ``pitch`` = pitch - upright-pitch baseline             (0 = this person's neutral)

    The raw values stay available through :meth:`diagnostics` for logging/UI.
    Cold start: until ``baseline_min_seconds`` of history exists the baseline is 1.0
    (raw EAR) / the first pitch sample, so the first second is conservative.

    ``reset()`` returns it to a cold-start state (new session / new video).
    """

    window_seconds: float = field(default_factory=lambda: SETTINGS.window_seconds)
    alpha: float = field(default_factory=lambda: SETTINGS.ema_alpha)
    fps: float = field(default_factory=lambda: SETTINGS.fps)
    ear_closed_threshold: float = field(default_factory=lambda: SETTINGS.rear_closed_threshold)
    ear_open_threshold: float = field(default_factory=lambda: SETTINGS.rear_open_threshold)
    ear_baseline_quantile: float = field(default_factory=lambda: SETTINGS.ear_baseline_quantile)
    pitch_baseline_quantile: float = field(default_factory=lambda: SETTINGS.pitch_baseline_quantile)
    baseline_sample_seconds: float = field(default_factory=lambda: SETTINGS.baseline_sample_seconds)
    baseline_min_seconds: float = field(default_factory=lambda: SETTINGS.baseline_min_seconds)

    _t: Deque[float] = field(default_factory=deque, init=False)
    _ear: Deque[float] = field(default_factory=deque, init=False)  # REAR (normalised)
    _ear_raw: Deque[float] = field(default_factory=deque, init=False)
    _mar: Deque[float] = field(default_factory=deque, init=False)
    _pitch: Deque[float] = field(default_factory=deque, init=False)  # baseline-relative
    _pitch_raw: Deque[float] = field(default_factory=deque, init=False)
    _yaw: Deque[float] = field(default_factory=deque, init=False)
    _roll: Deque[float] = field(default_factory=deque, init=False)
    _ema: dict[str, float] = field(default_factory=dict, init=False)
    _ear_hist: Deque[float] = field(default_factory=deque, init=False)
    _pitch_hist: Deque[float] = field(default_factory=deque, init=False)
    _last_baseline_t: float = field(default=-1e9, init=False)
    _ear_baseline: float = field(default=float("nan"), init=False)
    _pitch_baseline: float = field(default=float("nan"), init=False)
    _calibrated: bool = field(default=False, init=False)
    _blinks: list[Blink] = field(default_factory=list, init=False)
    _microsleeps: list[Blink] = field(default_factory=list, init=False)
    _open_state: bool = field(default=True, init=False)
    _blink_start_t: float = field(default=float("nan"), init=False)
    _blink_min_ear: float = field(default=float("nan"), init=False)
    _n_frames: int = field(default=0, init=False)
    _n_no_face: int = field(default=0, init=False)

    # -- bookkeeping ------------------------------------------------------- #
    def reset(self) -> None:
        for dq in (self._t, self._ear, self._ear_raw, self._mar, self._pitch, self._pitch_raw, self._yaw, self._roll):
            dq.clear()
        self._ear_hist.clear()
        self._pitch_hist.clear()
        self._ema.clear()
        self._blinks, self._microsleeps = [], []
        self._open_state, self._blink_start_t, self._blink_min_ear = True, float("nan"), float("nan")
        self._n_frames, self._n_no_face = 0, 0
        self._last_baseline_t, self._ear_baseline = -1e9, float("nan")
        self._pitch_baseline, self._calibrated = float("nan"), False

    @property
    def n_frames(self) -> int:
        return self._n_frames

    @property
    def elapsed_seconds(self) -> float:
        return (self._t[-1] - self._t[0]) if len(self._t) > 1 else 0.0

    @property
    def window_seconds_observed(self) -> float:
        if len(self._t) < 2:
            return 0.0
        return min(self.window_seconds, self._t[-1] - self._t[0])

    @property
    def blinks(self) -> list[Blink]:
        return list(self._blinks)

    @property
    def microsleeps(self) -> list[Blink]:
        return list(self._microsleeps)

    # -- streaming update -------------------------------------------------- #
    def _smooth(self, key: str, value: float) -> float:
        if not np.isfinite(value):
            return self._ema.get(key, float("nan"))
        prev = self._ema.get(key)
        nxt = value if prev is None or not np.isfinite(prev) else self.alpha * value + (1 - self.alpha) * prev
        self._ema[key] = nxt
        return nxt

    def _trim(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._t and self._t[0] < cutoff:
            self._t.popleft()
            self._ear.popleft()
            self._ear_raw.popleft()
            self._mar.popleft()
            self._pitch.popleft()
            self._pitch_raw.popleft()
            self._yaw.popleft()
            self._roll.popleft()

    # -- baselines ---------------------------------------------------------- #
    @property
    def ear_baseline(self) -> float:
        """This session's open-eye EAR (1.0 until calibrated)."""
        return self._ear_baseline

    @property
    def pitch_baseline(self) -> float:
        """This session's upright head pitch, degrees (NaN until calibrated)."""
        return self._pitch_baseline

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    def _update_baselines(self, ear_raw: float, pitch: float, t: float) -> None:
        """Resample the session-level open-eye / upright-pitch baselines.

        Cold start matters: the baseline must never be a *constant*, because EAR is
        normalised by it.  Seeding it at 1.0 (the old behaviour) made a fresh session
        read REAR ~= raw EAR ~= 0.35 for a *wide-open* eye, i.e. every new driver looked
        drowsy for the first second and could raise a false alarm before calibration.
        The provisional baseline is therefore the running maximum of this session's own
        EAR — "as open as this driver has been" — which starts at REAR ~= 1.0 (eyes open)
        and is refined into a robust quantile once enough history exists.
        """
        if np.isfinite(ear_raw) and (not np.isfinite(self._ear_baseline) or ear_raw > self._ear_baseline):
            self._ear_baseline = ear_raw
        if t - self._last_baseline_t >= self.baseline_sample_seconds:
            if np.isfinite(ear_raw):
                self._ear_hist.append(ear_raw)
            if np.isfinite(pitch):
                self._pitch_hist.append(pitch)
            self._last_baseline_t = t
        if self.elapsed_seconds >= self.baseline_min_seconds:
            if len(self._ear_hist) >= 4:
                q = float(np.quantile(self._ear_hist, self.ear_baseline_quantile))
                if q > 1e-3:
                    self._ear_baseline = q
            if len(self._pitch_hist) >= 4:
                self._pitch_baseline = float(np.quantile(self._pitch_hist, self.pitch_baseline_quantile))
            self._calibrated = True

    def update(self, feats: FrameFeatures) -> None:
        """Push one frame's instantaneous features into the window."""
        self._n_frames += 1
        if not feats.face_detected:
            self._n_no_face += 1
            self._trim(feats.t)
            return
        ear_raw = self._smooth("ear", feats.ear)
        pitch_raw = self._smooth("pitch", feats.pitch)
        self._update_baselines(ear_raw, pitch_raw, feats.t)

        baseline = self._ear_baseline if np.isfinite(self._ear_baseline) and self._ear_baseline > 1e-3 else 1.0
        rear = ear_raw / baseline if np.isfinite(ear_raw) else float("nan")
        # before the upright baseline exists, "relative pitch" is just raw pitch; a
        # driver who starts out leaning back would otherwise get a large negative pitch
        pitch_rel = (
            pitch_raw - self._pitch_baseline
            if np.isfinite(pitch_raw) and np.isfinite(self._pitch_baseline)
            else 0.0 if not np.isfinite(pitch_raw) else pitch_raw - min(pitch_raw, 0.0)
        )

        self._t.append(feats.t)
        self._ear.append(rear)
        self._ear_raw.append(ear_raw)
        self._mar.append(self._smooth("mar", feats.mar))
        self._pitch.append(pitch_rel)
        self._pitch_raw.append(pitch_raw)
        self._yaw.append(self._smooth("yaw", feats.yaw))
        self._roll.append(self._smooth("roll", feats.roll))
        self._detect_closure_transition(feats.t, rear)
        self._trim(feats.t)

    def _detect_closure_transition(self, t: float, ear: float) -> None:
        if not np.isfinite(ear):
            return
        if self._open_state and ear < self.ear_closed_threshold:
            self._open_state = False
            self._blink_start_t, self._blink_min_ear = t, ear
        elif not self._open_state:
            self._blink_min_ear = min(self._blink_min_ear, ear)
            if ear > self.ear_open_threshold:
                dur = t - self._blink_start_t
                ev = Blink(self._blink_start_t, t, self._blink_min_ear)
                (self._microsleeps if dur >= 1.5 else self._blinks).append(ev)
                self._open_state = True

    # -- outputs ----------------------------------------------------------- #
    def window_vector(self) -> np.ndarray:
        """The 8-dim model input : ``[ear, ear_min, blink_rate, perclos,
        pitch, yaw, mar, roll]`` in ``config.FEATURES.names`` order."""
        if not self._t:
            return np.array([np.nan] * FEATURES.n_features, dtype=float)
        ear_now = self._ear[-1]
        ear_min = float(np.nanmin(self._ear)) if any(np.isfinite(v) for v in self._ear) else float("nan")
        span = self.window_seconds_observed
        recent = [b for b in self._blinks if b.end_t >= self._t[-1] - self.window_seconds]
        rate = blink_rate_per_minute(recent, elapsed_seconds=span)
        perc = perclos(
            list(self._ear),
            threshold=self.ear_closed_threshold,
            timestamps=list(self._t),
        )
        mar = self._mar[-1]
        pitch = self._pitch[-1]
        yaw = self._yaw[-1]
        roll = self._roll[-1]
        return np.array([ear_now, ear_min, rate, perc, pitch, yaw, mar, roll], dtype=float)

    def feature_dict(self) -> dict[str, float]:
        return FEATURES.to_dict(self.window_vector())

    def diagnostics(self) -> dict[str, float]:
        """Pre-calibration values + baseline state (logged, never fed to the model)."""

        def last(dq: Deque[float]) -> float:
            return float(dq[-1]) if dq else float("nan")

        return {
            "ear_raw": round(last(self._ear_raw), 6),
            "pitch_raw": round(last(self._pitch_raw), 6),
            "ear_baseline": round(float(self._ear_baseline), 6),
            "pitch_baseline": round(float(self._pitch_baseline), 6),
            "calibrated": float(self._calibrated),
        }

    def summary(self) -> dict[str, float]:
        """Human-readable rollup used by the API ``/stream`` summary and UI."""
        vec = self.window_vector()
        d = FEATURES.to_dict(vec)
        d.update(self.diagnostics())
        d.update(
            {
                "frames": float(self._n_frames),
                "frames_no_face": float(self._n_no_face),
                "elapsed_seconds": round(self.elapsed_seconds, 3),
                "blink_count": float(len(self._blinks)),
                "microsleep_count": float(len(self._microsleeps)),
                "longest_closure_ms": round(
                    max([b.duration_ms for b in list(self._blinks) + list(self._microsleeps)], default=0.0), 1
                ),
            }
        )
        return d


# --------------------------------------------------------------------------- #
# Video -> feature timeline (also usable as a library call)
# --------------------------------------------------------------------------- #
def extract_timeline(
    source: str | Path | int,
    *,
    max_frames: int | None = None,
    tracker: TemporalFeatureTracker | None = None,
    extractor: FaceMeshExtractor | None = None,
    emit_csv_rows: bool = True,
) -> tuple[list[dict], dict]:
    """Run face mesh + features over a video/webcam and return a timeline.

    Returns ``(rows, meta)`` where each row has timestamp, instantaneous
    features and the 8-dim window vector.
    """
    tracker = tracker or TemporalFeatureTracker()
    own_extractor = extractor is None
    extractor = extractor or FaceMeshExtractor()
    rows: list[dict] = []
    latencies: list[float] = []
    opened: Iterable
    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera index {source}")
        frames = _iter_capture(cap, max_frames)
        opened = cap
    else:
        frames = iter_frames(Path(source), max_frames)
        opened = None
    try:
        for idx, frame in frames:
            h, w = frame.shape[:2]
            t0 = time.perf_counter_ns()
            face = extractor.detect(frame)
            t = idx / tracker.fps
            if face is None:
                feats = FrameFeatures(t=t, ear=float("nan"), ear_left=float("nan"), ear_right=float("nan"),
                                      mar=float("nan"), pitch=float("nan"), yaw=float("nan"), roll=float("nan"),
                                      ipd=float("nan"), face_detected=False)
            else:
                feats = compute_frame_features(face.landmarks, t=t, image_size=(w, h))
            latencies.append((time.perf_counter_ns() - t0) / 1e6)
            tracker.update(feats)
            if emit_csv_rows:
                rows.append(
                    {
                        "frame_id": idx,
                        "timestamp": round(t, 4),
                        **feats.as_dict(),
                        **{f"w_{k}": v for k, v in tracker.feature_dict().items()},
                        **tracker.diagnostics(),
                    }
                )
    finally:
        if isinstance(opened, cv2.VideoCapture):
            opened.release()
        if own_extractor:
            extractor.close()
    meta = {
        "frames": len(rows),
        "faces_found": int(sum(1 for r in rows if r.get("face_detected", 0))),
        "mean_latency_ms": round(float(np.mean(latencies)), 3) if latencies else float("nan"),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else float("nan"),
        "backend": extractor.backend,
    }
    return rows, meta


def _iter_capture(cap: "cv2.VideoCapture", max_frames: int | None):  # generator helper
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield i, frame
        i += 1
        if max_frames and i >= max_frames:
            break


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract EAR/PERCLOS/pose features from a video -> CSV timeline")
    ap.add_argument("--video", required=True, help="path to .mp4/.avi/.mov (or use --camera)")
    ap.add_argument("--camera", type=int, default=None, help="webcam index instead of a file")
    ap.add_argument("--out", default=None, help="destination CSV (default: stdout)")
    ap.add_argument("--max-frames", type=int, default=1000)
    ap.add_argument("--fps", type=float, default=SETTINGS.fps, help="assumed frame rate for time stamps")
    ap.add_argument("--head", type=int, default=10, help="print the first N rows to stdout")
    args = ap.parse_args(argv)

    tracker = TemporalFeatureTracker(fps=args.fps)
    src = args.camera if args.camera is not None else args.video
    try:
        rows, meta = extract_timeline(src, max_frames=args.max_frames, tracker=tracker)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not rows:
        print("error: no frames processed", file=sys.stderr)
        return 2

    fieldnames = list(rows[0].keys())
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {len(rows)} rows -> {out}")
    stream = sys.stdout
    print(
        f"frames={meta['frames']} faces={meta['faces_found']} "
        f"backend={meta['backend']} mean_latency_ms={meta['mean_latency_ms']} "
        f"p95_latency_ms={meta['p95_latency_ms']}",
        file=stream,
    )
    summary = tracker.summary()
    print("session summary:", {k: v for k, v in summary.items()}, file=stream)
    with csv.writer(stream, delimiter=",") as w:
        w.writerow(fieldnames)
        for r in rows[: args.head]:
            w.writerow([r[k] for k in fieldnames])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
