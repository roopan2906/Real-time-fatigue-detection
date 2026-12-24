"""Dataset builder: frames / webcam / synthetic landmarks -> labelled feature CSV.

Three interchangeable sources, all funnelled through the *same*
:mod:`src.features` code path so training and inference can never drift apart:

``--video``      a clip plus a per-frame schedule CSV (or a constant ``--label``)
``--images``     a folder of portraits (one row per image, weak labels)
``--webcam``     a live recording session with on-the-fly labelling keys
``--simulate``   procedurally generated landmark sequences (fallback / aug)

Every row is a **sliding temporal window** (default 6 s, stride 0.2 s) reduced to
the 8-dim model vector — i.e. one training example = "what the detector sees at
this instant", which is exactly the quantity we want to calibrate.

Output: ``data/labels/features.csv``  (+ printed class-balance report)

    python src/dataset_builder.py --simulate --subjects 6 --minutes 8
    python src/dataset_builder.py --video data/videos/sample_drowsy.mp4 \
        --schedule data/videos/sample_drowsy_schedule.csv --subject subject1 --append
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.config import (  # noqa: E402
    FEATURES,
    LABELS_DIR,
    LEFT_EYE,
    N_LANDMARKS_REFINED,
    RIGHT_EYE,
    SETTINGS,
    VIDEOS_DIR,
    get_logger,
)
from src.face_mesh import FaceMeshExtractor  # noqa: E402
from src.features import (  # noqa: E402
    FrameFeatures,
    TemporalFeatureTracker,
    compute_frame_features,
)

log = get_logger("aura.dataset")

COLUMNS = [
    "subject",
    "session",
    "source",
    "window_start",
    "window_end",
    "n_frames",
    *FEATURES.names,
    # diagnostics (not model inputs): pre-calibration values + session baselines
    "ear_raw",
    "pitch_raw",
    "ear_baseline",
    "pitch_baseline",
    "drowsy_fraction",
    "decidable",
    "label",
]

#: Per-state landmark-noise + dynamics parameters used by the simulator.
SIM_STATE_PARAMS: dict[str, dict[str, float]] = {
    "alert": {
        "ear_mean": 0.325,
        "ear_std": 0.020,
        "blink_per_min": 19.0,
        "blink_dur_s": 0.16,
        "microsleep_per_min": 0.0,
        "pitch_mean": 6.0,
        "pitch_std": 3.0,
        "yaw_std": 3.5,
        "roll_std": 1.8,
        "mar_mean": 0.035,
        "drift_hz": 0.25,
    },
    "drowsy": {
        "ear_mean": 0.215,
        "ear_std": 0.035,
        "blink_per_min": 12.0,
        "blink_dur_s": 0.30,
        "microsleep_per_min": 1.6,
        "pitch_mean": 19.0,
        "pitch_std": 7.0,
        "yaw_std": 7.0,
        "roll_std": 4.5,
        "mar_mean": 0.075,
        "drift_hz": 0.12,
    },
}


# --------------------------------------------------------------------------- #
# Synthetic landmark generator
# --------------------------------------------------------------------------- #
@dataclass
class SyntheticFace:
    """A parametric 478-point face template for one virtual subject.

    Only the landmark rows that :mod:`src.features` actually reads are
    modelled; everything else stays ``NaN`` so nothing pretends to be measured.
    ``ear``/``pitch``/``yaw``/``roll`` are applied analytically, which makes the
    generator exactly verifiable (see ``tests/test_pipeline.py``).
    """

    rng: np.random.Generator
    ipd: float = field(default=0.20)  # inter-ocular half-distance, normalised units
    face_cx: float = 0.5
    face_cy: float = 0.45
    subject_offset: float = 0.0  # per-person neutral EAR bias
    eye_baseline: float = 0.325

    def _eye_indices(self, side: Sequence[int], centre_x: float, centre_y: float, width: float) -> dict[int, tuple[float, float]]:
        """Six eye points: corner-in, two upper-lid, corner-out, two lower-lid."""
        (i_outer, i_up1, i_up2, i_inner, i_dn1, i_dn2) = side
        return {
            i_outer: (centre_x - width, centre_y),
            i_up1: (centre_x - width * 0.35, centre_y - 0.42 * width),
            i_up2: (centre_x + width * 0.35, centre_y - 0.42 * width),
            i_inner: (centre_x + width, centre_y),
            i_dn1: (centre_x + width * 0.35, centre_y + 0.42 * width),
            i_dn2: (centre_x - width * 0.35, centre_y + 0.42 * width),
        }

    #: upright nose-between-eyes-and-chin ratio (calibrated to the measured faces,
    #: see features.GEOMETRIC_PITCH_NEUTRAL) so synthetic and real rows share a
    #: pitch scale.
    NEUTRAL_RATIO = 0.37

    def render(
        self,
        *,
        ear: float,
        pitch: float = 0.0,
        yaw: float = 0.0,
        roll: float = 0.0,
        mar: float = 0.04,
        noise: float = 0.0012,
    ) -> np.ndarray:
        """Return a ``(478, 2)`` normalised landmark array.

        The requested EAR / MAR / pitch / yaw / roll are realised *analytically*:
        lid points are solved from the desired ratio, and the nose/chin are placed
        so the geometric estimator in :mod:`src.features` reads back the same
        numbers.  That is what makes synthetic rows directly comparable to rows
        measured from real pixels (``tests/test_pipeline.py`` asserts the
        round-trip).
        """
        lm = np.full((N_LANDMARKS_REFINED, 2), np.nan, dtype=float)
        w = self.ipd  # half-distance between the two eye centres
        cx, cy = self.face_cx, self.face_cy
        eye_to_chin = 0.72 * w  # vertical span used by the geometric pitch proxy
        chin_y = cy + eye_to_chin
        ratio = float(np.clip(self.NEUTRAL_RATIO + math.radians(pitch) / 2.0, 0.05, 0.95))
        nose_y = cy + ratio * eye_to_chin

        for side, sign in ((LEFT_EYE, -1.0), (RIGHT_EYE, 1.0)):
            ex = cx + sign * w
            # a yawed face foreshortens the far eye's palpebral fissure
            fore = max(0.45, math.cos(math.radians(yaw)))
            near = fore if (yaw >= 0 and sign > 0) or (yaw < 0 and sign < 0) else 1.0
            half_w = 0.425 * w * near
            dy = float(np.clip(ear * half_w, 0.0015, 0.9 * half_w))  # -> measured EAR == ear
            pts = {
                side[0]: (ex - half_w, cy),
                side[1]: (ex - half_w * 0.35, cy - dy),
                side[2]: (ex + half_w * 0.35, cy - dy),
                side[3]: (ex + half_w, cy),
                side[4]: (ex + half_w * 0.35, cy + dy),
                side[5]: (ex - half_w * 0.35, cy + dy),
            }
            for i, pt in pts.items():
                lm[i] = pt

        # nose / chin / mouth (dx chosen so head_pose_geometric reads back yaw)
        lm[1] = (cx - math.tan(math.radians(yaw) / 2.0) * self.ipd, nose_y)
        lm[152] = (cx - 0.35 * math.tan(math.radians(yaw) / 2.0) * self.ipd, chin_y)
        mouth_y = cy + 0.82 * self.ipd
        lm[61] = (cx - 0.62 * self.ipd, mouth_y)
        lm[291] = (cx + 0.62 * self.ipd, mouth_y)
        lip_dy = mar * 0.62 * self.ipd  # -> measured MAR == mar
        lm[13] = (cx, mouth_y - lip_dy)
        lm[14] = (cx, mouth_y + lip_dy)

        # --- rigid in-plane roll about the face centre ---------------------
        # negative radians(): image y grows downward, so a clockwise tilt must
        # rotate by -theta for features.head_pose_geometric to read back +roll.
        if abs(roll) > 1e-9:
            th = math.radians(-roll)
            rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            finite = np.isfinite(lm[:, 0])
            lm[finite] = (lm[finite] - np.array([cx, cy])) @ rot.T + np.array([cx, cy])

        # --- sensor noise ---------------------------------------------------
        if noise:
            finite = np.isfinite(lm[:, 0])
            lm[finite] += self.rng.normal(0.0, noise, size=(int(finite.sum()), 2))
        return lm


@dataclass
class SimulatedSession:
    """A synthetic recording session: alternating alert / drowsy states."""

    subject: str
    seconds: float
    fps: float
    rng: np.random.Generator
    fatigue_onset: float = 0.35  # fraction of the session before drowsiness starts
    drowsy_duty: float = 0.5

    cycle_seconds: float = 24.0  # length of one alert<->drowsy cycle

    def state_at(self, t: float) -> str:
        """Fatigue schedule: alert while settling in, then long drowsy episodes.

        Episodes are deliberately long (``cycle_seconds``) and subject-specific —
        real drowsiness arrives in blocks of tens of seconds, and short
        alternating blocks would make the window label ambiguous by construction.
        """
        onset = self.seconds * self.fatigue_onset
        if t < onset:
            return "alert"
        phase = ((t - onset) % self.cycle_seconds) / self.cycle_seconds
        return "drowsy" if phase < self.drowsy_duty else "alert"

    def frames(self) -> Iterator[tuple[float, str, np.ndarray]]:
        face = SyntheticFace(
            rng=self.rng,
            ipd=float(self.rng.uniform(0.16, 0.24)),
            face_cx=float(self.rng.uniform(0.42, 0.58)),
            face_cy=float(self.rng.uniform(0.40, 0.50)),
            subject_offset=float(self.rng.normal(0.0, 0.018)),
        )
        p_alert, p_drowsy = SIM_STATE_PARAMS["alert"], SIM_STATE_PARAMS["drowsy"]
        n = int(self.seconds * self.fps)
        drift = 0.0
        closed_until = -1
        for i in range(n):
            t = i / self.fps
            state = self.state_at(t)
            p = p_drowsy if state == "drowsy" else p_alert

            # slow low-frequency wander (eyelid tone) + white noise
            drift += -0.08 * drift + self.rng.normal(0, 0.004 * (1 + p["drift_hz"] * 4))
            ear = p["ear_mean"] + face.subject_offset + drift + self.rng.normal(0, p["ear_std"])

            # scripted blinks / microsleeps pull EAR to near zero
            if i >= closed_until:
                if state == "drowsy" and self.rng.random() < p["microsleep_per_min"] / 60.0 / self.fps:
                    closed_until = i + float(self.rng.uniform(1.2, 2.6)) * self.fps
                    ear = float(self.rng.uniform(0.05, 0.12))
                elif self.rng.random() < p["blink_per_min"] / 60.0 / self.fps:
                    closed_until = i + p["blink_dur_s"] * self.fps * self.rng.uniform(0.8, 1.3)
                    ear = float(self.rng.uniform(0.06, 0.13))
            else:
                ear = float(self.rng.uniform(0.05, 0.12))

            ear = float(np.clip(ear, 0.03, 0.5))
            pitch = float(self.rng.normal(p["pitch_mean"], p["pitch_std"]))
            yaw = float(self.rng.normal(0.0, p["yaw_std"]))
            roll = float(self.rng.normal(0.0, p["roll_std"]))
            mar = float(max(0.005, self.rng.normal(p["mar_mean"], p["mar_mean"] * 0.5)))
            yield t, state, face.render(ear=ear, pitch=pitch, yaw=yaw, roll=roll, mar=mar)


# --------------------------------------------------------------------------- #
# Row building (sliding windows)
# --------------------------------------------------------------------------- #
def build_rows(
    frames: Iterable[tuple[float, str, np.ndarray]],
    *,
    subject: str,
    source: str,
    session: str | None = None,
    fps: float | None = None,
    window_seconds: float | None = None,
    stride_seconds: float | None = None,
    tracker: TemporalFeatureTracker | None = None,
    clear_fraction: float = SETTINGS.label_clear_fraction,
) -> list[dict]:
    """Consume ``(t, state, landmarks)`` and emit one labelled row per window.

    A window is ``decidable`` only when it is >= ``clear_fraction`` in one state or
    <= ``1 - clear_fraction``: windows straddling an alert->drowsy transition have no
    well-defined ground truth (see README "Labelling protocol").
    """
    fps = fps or SETTINGS.fps
    window_seconds = window_seconds or SETTINGS.window_seconds
    stride_seconds = stride_seconds or 1.0 / fps * 5  # 5-frame stride (~0.2 s @25fps)
    tracker = tracker or TemporalFeatureTracker(fps=fps, window_seconds=window_seconds)

    rows: list[dict] = []
    buf: list[tuple[float, int]] = []  # (t, is_drowsy) samples inside the current window
    next_emit = window_seconds  # emit the first row once the window is full
    count = 0
    for t, state, lm in frames:
        feats = compute_frame_features(lm, t=t, image_size=None, method="geometric")
        tracker.update(feats)
        buf.append((t, int(state != "alert")))
        buf = [b for b in buf if b[0] > t - window_seconds]
        if t >= next_emit and len(buf) >= max(2, int(window_seconds * fps * 0.6)):
            vec = tracker.window_vector()
            if np.isfinite(vec).all():
                dfrac = float(np.mean([b[1] for b in buf]))
                rows.append(
                    {
                        "subject": subject,
                        "session": session or f"{subject}-{source}",
                        "source": source,
                        "window_start": round(t - window_seconds, 4),
                        "window_end": round(t, 4),
                        "n_frames": len(buf),
                        **FEATURES.to_dict(vec),
                        **{k: v for k, v in tracker.diagnostics().items() if k in ("ear_raw", "pitch_raw", "ear_baseline", "pitch_baseline")},
                        "drowsy_fraction": round(dfrac, 4),
                        "decidable": int(dfrac >= clear_fraction or dfrac <= 1.0 - clear_fraction),
                        "label": int(dfrac >= 0.5),
                    }
                )
                count += 1
                next_emit = t + stride_seconds
    return rows


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def frames_from_schedule_csv(schedule: Path, fps: float) -> Iterator[tuple[float, str]]:
    """Read a rendered-clip schedule CSV -> ``(t, state)``."""
    import csv

    with schedule.open() as fh:
        for r in csv.DictReader(fh):
            state = r.get("state") or ("drowsy" if int(float(r.get("label", 0))) else "alert")
            t = float(r.get("timestamp", float(r["frame_id"]) / fps))
            yield t, state


def frames_from_video(
    video: Path,
    *,
    subject: str,
    schedule: Optional[Path] = None,
    constant_label: int | None = None,
    fps: float | None = None,
    max_frames: int | None = None,
    extractor: FaceMeshExtractor | None = None,
    stride: int = 1,
) -> Iterator[tuple[float, str, np.ndarray]]:
    """Yield ``(t, state, landmarks)`` measured from real pixels of a video file."""
    fps = fps or SETTINGS.fps
    own = extractor is None
    ex = extractor or FaceMeshExtractor()
    states: list[str] = []
    if schedule is not None:
        states = [s for _, s in frames_from_schedule_csv(Path(schedule), fps)]
    try:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {video}")
        if cap.get(cv2.CAP_PROP_FPS):
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or fps
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames and i >= max_frames:
                break
            if i % stride == 0:
                res = ex.detect(frame)
                if res is not None:
                    if states:
                        state = states[i] if i < len(states) else "alert"
                    elif constant_label is not None:
                        state = "drowsy" if constant_label else "alert"
                    else:  # heuristic auto-labelling when no schedule is supplied
                        e = compute_frame_features(res.landmarks, image_size=(frame.shape[1], frame.shape[0])).ear
                        state = "drowsy" if (np.isfinite(e) and e < SETTINGS.ear_closed_threshold) else "alert"
                    yield i / fps, state, res.landmarks[:, :2]
            i += 1
        cap.release()
    finally:
        if own:
            ex.close()


def frames_from_images(
    folder: Path,
    *,
    subject: str,
    label: int = 0,
    extractor: FaceMeshExtractor | None = None,
) -> Iterator[tuple[float, str, np.ndarray]]:
    """Treat a folder of portraits as a short session (one frame per image)."""
    own = extractor is None
    ex = extractor or FaceMeshExtractor()
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted([p for p in Path(folder).iterdir() if p.suffix.lower() in exts])
    try:
        for k, p in enumerate(paths):
            img = cv2.imread(str(p))
            if img is None:
                continue
            res = ex.detect(img)
            if res is None:
                log.warning("no face in %s - skipped", p.name)
                continue
            yield k / SETTINGS.fps, ("drowsy" if label else "alert"), res.landmarks[:, :2]
    finally:
        if own:
            ex.close()


def frames_from_webcam(
    index: int = 0,
    *,
    subject: str = "webcam",
    seconds: float = 60.0,
    extractor: FaceMeshExtractor | None = None,
) -> Iterator[tuple[float, str, np.ndarray]]:
    """Interactive recording session.

    Keys: ``a`` = alert, ``d`` = drowsy (start/stop an episode), ``q`` = quit,
    ``s`` = toggle state automatically after 5 s of the same label.
    """
    own = extractor is None
    ex = extractor or FaceMeshExtractor()
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open webcam index {index} (headless environment?)")
    state = "alert"
    t0 = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter() - t0 if t0 else 0.0
            t0 = t0 or time.perf_counter()
            res = ex.detect(frame)
            if res is not None:
                yield now, state, res.landmarks[:, :2]
            cv2.putText(frame, f"state={state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow("AURA labeller (a=alert d=drowsy q=quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("a"):
                state = "alert"
            elif key == ord("d"):
                state = "drowsy"
            if time.perf_counter() - t0 > seconds:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if own:
            ex.close()


# --------------------------------------------------------------------------- #
# Aggregation / balance report
# --------------------------------------------------------------------------- #
def report_balance(df, title: str = "class balance") -> dict:
    import pandas as pd

    if isinstance(df, str | Path):
        df = pd.read_csv(df)
    n = len(df)
    pos = int(df["label"].sum())
    out = {
        "rows": n,
        "drowsy": pos,
        "alert": n - pos,
        "drowsy_share": round(pos / n, 4) if n else 0.0,
        "subjects": sorted(df["subject"].unique().tolist()) if "subject" in df else [],
        "sources": sorted(df["source"].unique().tolist()) if "source" in df else [],
    }
    print(f"--- {title} ---")
    if "decidable" in df:
        out["decidable"] = int(df["decidable"].sum())
        out["ambiguous_dropped"] = int(len(df) - df["decidable"].sum())
    print(f"rows              : {out['rows']}"
          + (f"   (decidable {out.get('decidable', 'n/a')}, ambiguous {out.get('ambiguous_dropped', 'n/a')})"))
    print(f"alert (0)         : {out['alert']}")
    print(f"drowsy (1)        : {out['drowsy']}  ({out['drowsy_share'] * 100:.1f}%)")
    print(f"subjects          : {', '.join(map(str, out['subjects']))}")
    if "session" in df:
        print(f"sessions          : {df['session'].nunique()}")
    print(f"sources           : {', '.join(map(str, out['sources']))}")
    for c in FEATURES.names:
        if c in df:
            g = df.groupby("label")[c].mean()
            print(f"  {c:11s} mean  alert={g.get(0, float('nan')):+8.4f}  drowsy={g.get(1, float('nan')):+8.4f}")
    return out


def save_rows(rows: Sequence[dict], out_csv: Path, *, append: bool = False) -> Path:
    import pandas as pd

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows), columns=COLUMNS)
    if append and out_csv.exists():
        old = pd.read_csv(out_csv)
        df = pd.concat([old, df], ignore_index=True)
        # de-duplicate identical windows (guards against re-running the same source)
        df = df.drop_duplicates(subset=["subject", "source", "session", "window_end"], keep="last")
    df.to_csv(out_csv, index=False)
    print(f"wrote {len(df)} rows -> {out_csv}")
    return out_csv


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    import time  # noqa: F401  (used by webcam mode)

    ap = argparse.ArgumentParser(description="Build the labelled fatigue feature dataset")
    ap.add_argument("--out", default=str(LABELS_DIR / "features.csv"))
    ap.add_argument("--append", action="store_true", help="append to an existing CSV")
    ap.add_argument("--subject", default="subject1")
    ap.add_argument("--session", default=None, help="recording id (defaults to <subject>-<source>)")
    ap.add_argument("--fps", type=float, default=SETTINGS.fps)
    ap.add_argument("--window-seconds", type=float, default=SETTINGS.window_seconds)
    ap.add_argument("--stride-seconds", type=float, default=0.2)

    src = ap.add_argument_group("source (pick one)")
    src.add_argument("--simulate", action="store_true", help="procedural landmark sessions")
    src.add_argument("--subjects", type=int, default=6, help="number of virtual subjects")
    src.add_argument("--minutes", type=float, default=8.0, help="total simulated minutes")
    src.add_argument("--video", help="clip path")
    src.add_argument("--schedule", help="per-frame schedule CSV from src/video_synth.py")
    src.add_argument("--label", type=int, choices=[0, 1], default=None, help="constant label for --video/--images")
    src.add_argument("--images", help="folder of portrait images")
    src.add_argument("--webcam", type=int, default=None, help="webcam index for live labelling")
    src.add_argument("--seconds", type=float, default=60.0)
    src.add_argument("--max-frames", type=int, default=None)
    src.add_argument(
        "--clear-fraction",
        type=float,
        default=SETTINGS.label_clear_fraction,
        help="window drowsy-share needed outside the ambiguous band to be `decidable`",
    )
    src.add_argument("--all", action="store_true", help="simulate + every labelled clip in data/videos")
    args = ap.parse_args(argv)

    rows: list[dict] = []
    if args.webcam is not None:
        rows = build_rows(
            frames_from_webcam(args.webcam, subject=args.subject, seconds=args.seconds),
            subject=args.subject,
            session=args.session,
            source="webcam",
            fps=args.fps,
            window_seconds=args.window_seconds,
            stride_seconds=args.stride_seconds,
            clear_fraction=args.clear_fraction,
        )
    elif args.images:
        rows = build_rows(
            frames_from_images(Path(args.images), subject=args.subject, label=args.label or 0),
            subject=args.subject,
            session=args.session,
            source="images",
            fps=args.fps,
            window_seconds=args.window_seconds,
            stride_seconds=max(args.stride_seconds, 1.0),
            clear_fraction=args.clear_fraction,
        )
    elif args.video:
        rows = build_rows(
            frames_from_video(
                Path(args.video),
                subject=args.subject,
                schedule=Path(args.schedule) if args.schedule else None,
                constant_label=args.label,
                fps=args.fps,
                max_frames=args.max_frames,
            ),
            subject=args.subject,
            session=args.session or Path(args.video).stem,
            source="video",
            fps=args.fps,
            window_seconds=args.window_seconds,
            stride_seconds=args.stride_seconds,
            clear_fraction=args.clear_fraction,
        )
    elif args.simulate or args.all:
        per_subject = max(150.0, args.minutes * 60.0 / max(1, args.subjects))
        for s in range(args.subjects):
            rng = np.random.default_rng(SETTINGS.seed + s)
            sess = SimulatedSession(
                subject=f"synth{s + 1}",
                seconds=per_subject,
                fps=args.fps,
                rng=rng,
                fatigue_onset=float(rng.uniform(0.2, 0.5)),
                drowsy_duty=float(rng.uniform(0.4, 0.6)),
            )
            part = build_rows(
                sess.frames(),
                subject=sess.subject,
                session=args.session or f"{sess.subject}-sim",
                source="simulated",
                fps=args.fps,
                window_seconds=args.window_seconds,
                stride_seconds=args.stride_seconds,
                clear_fraction=args.clear_fraction,
            )
            rows.extend(part)
            print(f"  {sess.subject}: {len(part)} windows ({per_subject:.0f}s session)")
        if args.all:
            for clip in sorted(VIDEOS_DIR.glob("*.mp4")):
                sched = clip.with_name(clip.stem + "_schedule.csv")
                if not sched.exists():
                    print(f"  skip {clip.name}: no {sched.name}")
                    continue
                subj = "subject1" if "subject1" in clip.name else clip.stem
                part = build_rows(
                    frames_from_video(clip, subject=subj, schedule=sched, fps=args.fps),
                    subject=subj,
                    session=clip.stem,
                    source="video",
                    fps=args.fps,
                    window_seconds=args.window_seconds,
                    stride_seconds=args.stride_seconds,
                    clear_fraction=args.clear_fraction,
                )
                rows.extend(part)
                print(f"  {clip.name}: {len(part)} windows")
    else:
        ap.print_help()
        return 0

    if not rows:
        print("no rows produced — check the source arguments", file=sys.stderr)
        return 1
    out_csv = save_rows(rows, Path(args.out), append=args.append)
    report_balance(out_csv, f"{len(rows)} new rows in {out_csv.name}")
    return 0


if __name__ == "__main__":
    import time  # noqa: F401

    raise SystemExit(main())
