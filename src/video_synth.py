"""Render labelled fatigue demo clips from photoreal keyframe portraits.

Why this exists
---------------
This build environment has **no webcam** (headless sandbox), so the "record
short webcam clips of alert / drowsy states" branch of the data strategy cannot
run here.  Instead of faking numbers, we render a *real video file* from
aligned portrait keyframes (eyes-open / half-closed / eyes-closed) with a
scripted fatigue schedule + head-nod motion, and then run the **exact same
MediaPipe + features pipeline** over those frames that production runs over a
webcam.  Landmarks are therefore genuinely measured from pixels, and every frame
carries ground truth from the schedule that produced it.

Outputs
-------
``data/videos/<name>.mp4``                the rendered clip
``data/videos/<name>_schedule.csv``       frame_id, t, label, eye_open_target, roll_deg, blink

CLI
---
    python src/video_synth.py --out data/videos/sample_drowsy.mp4 --subject subject1 --duration 24
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import IMAGES_DIR, SETTINGS, VIDEOS_DIR, get_logger  # noqa: E402

log = get_logger("aura.video_synth")

STATE_WEIGHTS = {
    # eye_open_target: 1.0 = fully open, 0.0 = fully closed
    "alert": (0.95, 0.05),
    "drowsy": (0.45, 0.20),
    "asleep": (0.05, 0.04),
}


@dataclass
class Segment:
    state: str
    seconds: float


@dataclass
class Keyframes:
    subject: str
    alert: np.ndarray
    drowsy: np.ndarray
    asleep: np.ndarray

    def blend(self, openness: float) -> np.ndarray:
        """Piecewise-linear blend of the three keyframes at a target openness."""
        o = float(np.clip(openness, 0.0, 1.0))
        if o >= 0.5:
            w = (o - 0.5) / 0.5  # 0 at half-closed, 1 at fully open
            return (w * self.alert + (1 - w) * self.drowsy).astype(np.uint8)
        w = o / 0.5  # 0 at asleep, 1 at half-closed
        return (w * self.drowsy + (1 - w) * self.asleep).astype(np.uint8)


#: Landmarks that are (mostly) invariant to eye closure / expression, so they can
#: be used to register keyframes against each other before blending.
_ALIGN_IDX = (33, 263, 61, 291, 1, 152, 10, 105, 330, 54, 287, 103, 332)


def _face_points(img: np.ndarray) -> np.ndarray | None:
    """Pixel coordinates of the stable landmarks, or ``None`` if no face."""
    from src.face_mesh import FaceMeshExtractor  # local import: keeps module import cheap

    with FaceMeshExtractor(max_faces=1) as ex:
        res = ex.detect(img, force_clahe=False)
    if res is None:
        return None
    h, w = img.shape[:2]
    pts = res.landmarks[list(_ALIGN_IDX), :2] * np.array([w, h])
    return pts


def _register(src_img: np.ndarray, ref_pts: np.ndarray, size: int) -> np.ndarray:
    """Warp ``src_img`` onto ``ref_pts`` with a similarity transform."""
    src_pts = _face_points(src_img)
    if src_pts is None:
        log.warning("no face in keyframe %sx%s - skipping registration", src_img.shape[1], src_img.shape[0])
        return cv2.resize(src_img, (size, size), interpolation=cv2.INTER_AREA)
    M, _inliers = cv2.estimateAffinePartial2D(
        src_pts.astype(np.float32), ref_pts.astype(np.float32), method=cv2.LMEDS
    )
    if M is None:
        return cv2.resize(src_img, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.warpAffine(src_img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def load_keyframes(subject: str, size: int = 640) -> Keyframes:
    """Load + register the three portrait keyframes of one subject.

    The generated portraits are not pixel-aligned (different crops/zooms), so
    naive cross-fading ghosts the face.  We therefore estimate a similarity
    transform from each variant's stable landmarks onto the alert keyframe's
    before blending.
    """
    def _find(kind: str) -> Path:
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = IMAGES_DIR / f"{subject}_{kind}{ext}"
            if cand.exists():
                return cand
        raise FileNotFoundError(f"no {subject}_{kind}.<png|jpg> in {IMAGES_DIR}")

    paths = {k: _find(k) for k in ("alert", "drowsy", "asleep")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing keyframe images: {missing}")

    raw = {}
    for k, p in paths.items():
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"cannot read {p}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        raw[k] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    ref_pts = _face_points(raw["alert"])
    if ref_pts is None:
        raise RuntimeError(f"MediaPipe found no face in the alert keyframe of {subject}")
    # Rescale landmark reference points from the resized alert image space.
    imgs = {"alert": raw["alert"].astype(np.float32)}
    for k in ("drowsy", "asleep"):
        imgs[k] = _register(raw[k], ref_pts, size).astype(np.float32)
    return Keyframes(subject=subject, **imgs)


#: minimum seconds a fatigue state persists. A 6 s detection window needs episodes
#: clearly longer than the window, otherwise most windows straddle a transition and
#: carry no decidable label (see config.label_clear_fraction).
MIN_EPISODE_S = 9.0


def default_schedule(duration: float, seed: int = 7) -> list[Segment]:
    """Alternating alert / drowsy / asleep blocks, each long enough to be labelled."""
    rng = np.random.default_rng(seed)
    segs: list[Segment] = []
    t = 0.0
    state = "alert"
    while t < duration:
        if state == "alert":
            d = float(rng.uniform(9.0, 14.0))
        elif state == "drowsy":
            d = float(rng.uniform(12.0, 20.0))
        else:
            d = float(rng.uniform(5.0, 9.0))
        segs.append(Segment(state, min(d, duration - t + d)))
        t += d
        # alert -> drowsy -> asleep -> drowsy -> alert ... (fatigue builds and recovers)
        order = ["alert", "drowsy", "asleep", "drowsy"]
        state = order[(order.index(state) + 1) % len(order)] if state != "asleep" else "alert"
    return segs


def balanced_schedule(duration: float, alert_fraction: float = 0.5, seed: int = 7) -> list[Segment]:
    """Cycles sized to hit a target alert share while staying label-decidable.

    Each cycle is ~24 s (alert block + drowsy block + a short asleep block), so a 6 s
    window inside a block is unambiguous; only the ~6 s around each boundary is not.
    """
    rng = np.random.default_rng(seed)
    segs: list[Segment] = []
    t = 0.0
    while t < duration:
        cycle = float(rng.uniform(20.0, 28.0))
        a = max(MIN_EPISODE_S, cycle * alert_fraction)
        d = max(MIN_EPISODE_S * 0.8, cycle * (1.0 - alert_fraction) * 0.72)
        z = float(rng.uniform(5.0, 9.0))
        for state, dur in (("alert", a), ("drowsy", d), ("asleep", z)):
            segs.append(Segment(state, dur))
            t += dur
            if t >= duration:
                break
    return segs


def _affine_nod(img: np.ndarray, roll_deg: float, drop_px: float, scale: float,
                w: int, h: int) -> np.ndarray:
    """Apply head-nod motion: in-plane roll + vertical drop + slight zoom."""
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), roll_deg, scale)
    M[1, 2] += drop_px
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def render_clip(
    out_path: str | Path,
    *,
    subject: str = "subject1",
    duration: float = 24.0,
    fps: float = 25.0,
    size: int = 640,
    seed: int = 7,
    schedule: list[Segment] | None = None,
    noise: bool = True,
    progress: bool = True,
) -> dict:
    """Render one labelled clip; returns a metadata dict."""
    rng = np.random.default_rng(seed)
    kf = load_keyframes(subject, size=size)
    schedule = schedule or default_schedule(duration, seed)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    schedule_path = out_path.with_name(out_path.stem + "_schedule.csv")

    n_frames = int(round(duration * fps))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (size, size))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter could not open {out_path} (missing mp4v codec?)")

    # Pre-compute the smooth openness trajectory per segment boundary.
    state_at = []
    t_acc = 0.0
    for seg in schedule:
        n = int(round(seg.seconds * fps))
        state_at += [seg.state] * n
        t_acc += seg.seconds
    state_at = (state_at * (n_frames // len(state_at) + 1))[:n_frames]

    rows: list[dict] = []
    roll = 0.0
    drop = 0.0
    scale = 1.0
    closed_until = -1
    blink_active = False

    for i in range(n_frames):
        t = i / fps
        state = state_at[i]
        base_open, jitter = STATE_WEIGHTS[state]

        # ---- scripted blinks: short closures, more frequent when drowsy ----
        blink_prob = {"alert": 0.010, "drowsy": 0.016, "asleep": 0.004}[state]
        if i > closed_until and rng.random() < blink_prob:
            dur = {"alert": 0.14, "drowsy": 0.26, "asleep": 0.9}[state] * fps
            if state == "drowsy" and rng.random() < 0.25:
                dur *= rng.uniform(4.0, 7.0)  # microsleep
            closed_until = i + dur
            blink_active = True
        in_blink = i < closed_until
        openness = 0.02 if in_blink else base_open + rng.normal(0.0, jitter)
        openness = float(np.clip(openness, 0.0, 1.0))

        # ---- head motion: slow drift, extra droop/roll when drowsy ----
        target_roll = {"alert": 0.0, "drowsy": 1.6, "asleep": 3.0}[state] * float(rng.choice([-1, 1], p=[0.5, 0.5]))
        target_drop = {"alert": 0.0, "drowsy": 2.2, "asleep": 5.0}[state]
        roll += 0.05 * (target_roll * rng.uniform(0.4, 1.6) - roll) + rng.normal(0, 0.05)
        drop += 0.05 * (target_drop - drop) + rng.normal(0, 0.10)
        scale += 0.05 * (1.0 - 0.004 * drop - scale)

        frame = kf.blend(openness)
        frame = _affine_nod(frame, roll, drop, scale, size, size)
        if noise:  # webcam sensor noise; stops the model from keying on JPEG-free pixels
            n = rng.normal(0, 2.2, frame.shape)
            frame = np.clip(frame + n, 0, 255).astype(np.uint8)
        writer.write(frame)

        rows.append(
            {
                "frame_id": i,
                "timestamp": round(t, 4),
                "state": state,
                "label": int(state != "alert"),  # drowsy/asleep == positive class
                "eye_open_target": round(openness, 4),
                "blink": int(blink_active and in_blink),
                "roll_deg": round(roll, 4),
                "drop_px": round(drop, 4),
                "subject": subject,
            }
        )
        blink_active = in_blink
        if progress and (i + 1) % int(fps * 2) == 0:
            print(f"  rendered {i + 1}/{n_frames} frames ({(i + 1) / fps:.1f}s)", flush=True)

    writer.release()
    with schedule_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n_drowsy = sum(r["label"] for r in rows)
    meta = {
        "video": str(out_path),
        "schedule_csv": str(schedule_path),
        "subject": subject,
        "frames": len(rows),
        "fps": fps,
        "duration_seconds": round(len(rows) / fps, 3),
        "frames_alert": len(rows) - n_drowsy,
        "frames_drowsy": n_drowsy,
        "size": size,
        "schedule": [(s.state, round(s.seconds, 2)) for s in schedule],
    }
    log.info("rendered %s: %s frames, %s drowsy", out_path.name, len(rows), n_drowsy)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render a labelled fatigue demo clip")
    ap.add_argument("--out", default=str(VIDEOS_DIR / "sample_drowsy.mp4"))
    ap.add_argument("--subject", default="subject1")
    ap.add_argument("--duration", type=float, default=24.0)
    ap.add_argument("--fps", type=float, default=SETTINGS.fps)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--alert-fraction", type=float, default=None,
                    help="use a balanced schedule targeting this alert share (default: natural drift)")
    args = ap.parse_args(argv)
    sched = None
    if args.alert_fraction is not None:
        sched = balanced_schedule(args.duration, args.alert_fraction, args.seed)
    meta = render_clip(args.out, subject=args.subject, duration=args.duration, fps=args.fps,
                       size=args.size, seed=args.seed, schedule=sched)
    print({k: v for k, v in meta.items() if k != "schedule"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
