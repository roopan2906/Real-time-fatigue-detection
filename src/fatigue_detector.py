"""Streaming fatigue detector: pixels in, risk score + risk band + events out.

``FatigueDetector`` is the single object the FastAPI service, the Streamlit app and
the CLI share.  It owns

* the model bundle (loaded **once**, from ``models/fatigue_lgbm.pkl``),
* a :class:`src.features.TemporalFeatureTracker` per session (so a multi-user API
  never mixes windows between sessions),
* EMA smoothing of the *risk score* (separate from feature smoothing) to stop the
  band from flapping,
* sustained-high logic: the score must stay >= ``episode_score_threshold`` for
  ``sustained_high_seconds`` before an event is emitted, with a per-session cooldown,
* an optional alert webhook hook (fire-and-forget, never blocks a frame).

    python src/fatigue_detector.py --video data/videos/demo_clip.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from src.config import FEATURES, SETTINGS, get_logger  # noqa: E402
from src.face_mesh import FaceMeshExtractor  # noqa: E402
from src.features import FrameFeatures, TemporalFeatureTracker, compute_frame_features  # noqa: E402

log = get_logger("aura.detector")

RISK_BANDS = ("low", "medium", "high")


@dataclass
class Detection:
    """One frame's verdict."""

    timestamp: float
    risk_score: float
    risk_band: str
    features: dict[str, float]
    face_detected: bool
    smoothed_score: float
    sustained_seconds: float
    event: Optional[dict[str, Any]] = None
    latency_ms: float = 0.0
    session_id: str = SETTINGS.default_session_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "risk_score": round(self.risk_score, 4),
            "risk_band": self.risk_band,
            "smoothed_score": round(self.smoothed_score, 4),
            "features": self.features,
            "face_detected": self.face_detected,
            "sustained_seconds": round(self.sustained_seconds, 2),
            "latency_ms": round(self.latency_ms, 2),
            "session_id": self.session_id,
            "event": self.event,
        }


@dataclass
class SessionState:
    """Per-session temporal state."""

    tracker: TemporalFeatureTracker
    smoothed_score: float = float("nan")
    high_since: float | None = None
    shut_since: float | None = None
    last_event_t: float = -1e9
    frames: int = 0
    started_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)


class FatigueDetector:
    """Load the model bundle once, then score frames for any number of sessions."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        risk_band_low: float | None = None,
        risk_band_high: float | None = None,
        sustained_high_seconds: float | None = None,
        score_ema_alpha: float = 0.25,
        window_seconds: float | None = None,
        fps: float | None = None,
        extractor: FaceMeshExtractor | None = None,
        auto_webhook: bool = True,
    ) -> None:
        self.model_path = Path(model_path or SETTINGS.model_path)
        self.risk_band_low = SETTINGS.risk_band_low if risk_band_low is None else risk_band_low
        self.risk_band_high = SETTINGS.risk_band_high if risk_band_high is None else risk_band_high
        self.sustained_high_seconds = (
            SETTINGS.sustained_high_seconds if sustained_high_seconds is None else sustained_high_seconds
        )
        self.score_ema_alpha = score_ema_alpha
        self.window_seconds = SETTINGS.window_seconds if window_seconds is None else window_seconds
        self.fps = SETTINGS.fps if fps is None else fps
        self.owns_extractor = extractor is None
        self.extractor = extractor or FaceMeshExtractor()
        self.auto_webhook = auto_webhook and bool(SETTINGS.alert_webhook_url)

        self._model = None
        self._feature_names: list[str] = list(FEATURES.names)
        self._sessions: dict[str, SessionState] = {}
        self._latency: list[float] = []
        self.load()

    # -- model ------------------------------------------------------------- #
    def load(self) -> bool:
        """Load (once) the sklearn pipeline saved by ``src/train.py``."""
        if self._model is not None:
            return True
        if not self.model_path.exists():
            log.error("model bundle missing at %s — run: python src/train.py", self.model_path)
            return False
        try:
            self._model = joblib.load(self.model_path)
        except Exception as exc:  # pragma: no cover
            log.error("failed to load %s: %s", self.model_path, exc)
            return False
        inner = getattr(self._model, "named_steps", None)
        if inner is not None:
            imp = inner.get("imputer")
            names = getattr(imp, "feature_names_in_", None)
            if names is not None:
                self._feature_names = [str(n) for n in names]
        n_trees = getattr(getattr(self._model, "named_steps", {}).get("clf", None), "n_estimators", "?")
        log.info("model loaded: %s (%s features, %s trees)", self.model_path.name, len(self._feature_names), n_trees)
        return True

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    # -- bands ------------------------------------------------------------- #
    def band_for(self, score: float) -> str:
        if not np.isfinite(score):
            return "low"
        if score >= self.risk_band_high:
            return "high"
        if score >= self.risk_band_low:
            return "medium"
        return "low"

    # -- sessions ---------------------------------------------------------- #
    def session(self, session_id: str) -> SessionState:
        st = self._sessions.get(session_id)
        if st is None:
            st = SessionState(tracker=TemporalFeatureTracker(window_seconds=self.window_seconds, fps=self.fps))
            self._sessions[session_id] = st
        st.last_seen = time.time()
        return st

    def reset_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            self._sessions[session_id].tracker.reset()
            self._sessions[session_id].smoothed_score = float("nan")
            self._sessions[session_id].high_since = None
            self._sessions[session_id].last_event_t = -1e9

    def forget_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    @property
    def active_sessions(self) -> list[str]:
        return sorted(self._sessions)

    # -- scoring ----------------------------------------------------------- #
    def score_features(self, vector: np.ndarray) -> float:
        """Model-only scoring of an 8-dim window vector (NaNs handled by the imputer)."""
        if self._model is None:
            return float("nan")
        import pandas as pd

        row = pd.DataFrame([np.asarray(vector, dtype=float)], columns=self._feature_names)
        return float(self._model.predict_proba(row)[0, 1])

    def process_landmarks(
        self,
        landmarks: np.ndarray,
        *,
        t: float | None = None,
        session_id: str | None = None,
        image_size: tuple[int, int] | None = None,
    ) -> Detection:
        """Core path: already-extracted landmarks -> detection (no camera needed)."""
        session_id = session_id or SETTINGS.default_session_id
        st = self.session(session_id)
        t0 = time.perf_counter()
        t = st.frames / self.fps if t is None else float(t)
        feats = compute_frame_features(landmarks, t=t, image_size=image_size)
        return self._finish(feats, st, t, session_id, time.perf_counter() - t0)

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        t: float | None = None,
        session_id: str | None = None,
    ) -> Detection:
        """Core path: raw BGR frame -> landmarks -> features -> detection."""
        session_id = session_id or SETTINGS.default_session_id
        st = self.session(session_id)
        t0 = time.perf_counter()
        t = st.frames / self.fps if t is None else float(t)
        face = self.extractor.detect(frame)
        if face is None:
            feats = FrameFeatures(
                t=t,
                ear=float("nan"),
                ear_left=float("nan"),
                ear_right=float("nan"),
                mar=float("nan"),
                pitch=float("nan"),
                yaw=float("nan"),
                roll=float("nan"),
                ipd=float("nan"),
                face_detected=False,
            )
        else:
            feats = compute_frame_features(face.landmarks, t=t, image_size=(frame.shape[1], frame.shape[0]))
        return self._finish(feats, st, t, session_id, time.perf_counter() - t0)

    def _finish(
        self, feats: FrameFeatures, st: SessionState, t: float, session_id: str, elapsed: float
    ) -> Detection:
        st.frames += 1
        st.tracker.update(feats)
        vec = st.tracker.window_vector()
        score = self.score_features(vec)
        # score-level EMA: features are already smoothed; this removes single-frame jumps
        prev = st.smoothed_score
        st.smoothed_score = score if not np.isfinite(prev) else self.score_ema_alpha * score + (1 - self.score_ema_alpha) * prev
        band = self.band_for(st.smoothed_score)
        band, trigger = self._apply_safety_net(st, feats, t, band)

        event = self._update_episode(st, band, t, session_id, vec, trigger=trigger)
        ms = elapsed * 1000.0
        self._latency.append(ms)
        return Detection(
            timestamp=t,
            risk_score=float(score) if np.isfinite(score) else float("nan"),
            risk_band=band,
            features={**st.tracker.feature_dict(), **st.tracker.diagnostics(), "face_detected": float(feats.face_detected)},
            face_detected=bool(feats.face_detected),
            smoothed_score=float(st.smoothed_score) if np.isfinite(st.smoothed_score) else float("nan"),
            sustained_seconds=0.0 if st.high_since is None else max(0.0, t - st.high_since),
            event=event,
            latency_ms=ms,
            session_id=session_id,
        )

    def _apply_safety_net(
        self, st: SessionState, feats: FrameFeatures, t: float, band: str
    ) -> tuple[str, Optional[str]]:
        """Absolute-closure override of the learned band.

        The model is person-relative on purpose (REAR), which is what lets it transfer
        between drivers — and what makes it blind to a driver whose eyes have been shut
        since the first frame, because there is no open-eye baseline to normalise by.
        Raw EAR below the *physical* closure threshold for ``sustained_high_seconds`` is
        unambiguous regardless of who the driver is, so the alarm layer overrides the
        model there. The asymmetry is deliberate: a false alarm costs a stop, a missed
        microsleep costs a crash.

        Returns ``(band, trigger)`` where ``trigger`` is set when the override fired.
        """
        closed = bool(feats.face_detected) and np.isfinite(feats.ear) and feats.ear < SETTINGS.ear_closed_threshold
        if not closed:
            st.shut_since = None
            return band, None
        if st.shut_since is None:
            st.shut_since = t
        held = t - st.shut_since
        if band == "high":
            # the learned model already raised it: report the real reason
            return band, None
        if held >= self.sustained_high_seconds:
            return "high", "absolute_closure"
        return band, None

    def _update_episode(
        self,
        st: SessionState,
        band: str,
        t: float,
        session_id: str,
        vec: np.ndarray,
        *,
        trigger: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Sustained-high state machine -> returns an event dict when one fires."""
        high = band == "high"
        if high:
            if st.high_since is None:
                st.high_since = t
            cooled = (t - st.last_event_t) >= SETTINGS.event_cooldown_seconds
            held = (t - st.high_since) >= self.sustained_high_seconds
            # An alarm raised before the driver has been calibrated is a guess about a
            # person we have not measured yet, so it stays suppressed; the UI still shows
            # the band, and "calibrated" is part of the payload.
            if cooled and held and st.tracker.calibrated:
                st.last_event_t = t
                feat = FEATURES.to_dict(vec)
                event = {
                    "event_id": f"{session_id}-{int(t * 1000)}",
                    "session_id": session_id,
                    "timestamp": t,
                    "risk_score": round(float(st.smoothed_score), 4),
                    "risk_band": band,
                    "sustained_seconds": round(t - st.high_since, 2),
                    "features": feat,
                    "trigger": trigger or "sustained_high",
                }
                log.info("FATIGUE EVENT %s: score=%.2f held=%.1fs", session_id, event["risk_score"], event["sustained_seconds"])
                if self.auto_webhook:
                    self.post_alert(event)
                return event
        else:
            st.high_since = None
        return None

    # -- convenience API used by /detect (single image, no history) -------- #
    def score_image(self, frame_bgr: np.ndarray, *, session_id: str = "one-shot", transient: bool = True) -> Detection:
        """Score a single still image.

        A lone frame carries no temporal window, so PERCLOS/blink-rate are unknown:
        the tracker is seeded from a *neutral* prior (eyes open, upright) instead of
        guessing, and ``features['perclos']``/``blink_rate`` come back as the prior.
        Documented in the README under "single-frame mode".
        """
        if transient:
            self.reset_session(session_id)
        det = self.process_frame(frame_bgr, t=0.0, session_id=session_id)
        if transient:
            self.forget_session(session_id)
        return det

    # -- video ------------------------------------------------------------- #
    def process_video(
        self,
        video: str | Path,
        *,
        session_id: str = "video",
        fps: float | None = None,
        max_frames: int | None = None,
        progress_every: int = 0,
    ) -> tuple[list[Detection], dict[str, Any]]:
        """Run the whole pipeline over a file; returns per-frame detections + summary."""
        import cv2

        from src.features import iter_frames

        fps = fps or self.fps
        try:
            cap = cv2.VideoCapture(str(video))
            if cap.isOpened():
                src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or fps
                n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            else:
                raise FileNotFoundError(video)
        except Exception as exc:
            raise FileNotFoundError(f"cannot open video {video}: {exc}") from exc
        self.fps = src_fps
        st = self.session(session_id)
        st.tracker.fps = src_fps
        dets: list[Detection] = []
        try:
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                dets.append(self.process_frame(frame, t=i / src_fps, session_id=session_id))
                i += 1
                if progress_every and i % progress_every == 0:
                    print(f"  {i}/{n_total or '?'} frames  score={dets[-1].smoothed_score:.2f} band={dets[-1].risk_band}", flush=True)
                if max_frames and i >= max_frames:
                    break
        finally:
            cap.release()
        return dets, self.summarise(session_id, dets, fps=src_fps)

    def summarise(self, session_id: str, dets: list[Detection], *, fps: float | None = None) -> dict[str, Any]:
        """Aggregate a detection list into the ``/stream`` summary payload."""
        scores = np.array([d.smoothed_score for d in dets], dtype=float)
        scores = scores[np.isfinite(scores)] if scores.size else scores
        bands = [d.risk_band for d in dets]
        events = [d.event for d in dets if d.event]
        dur = dets[-1].timestamp if dets else 0.0
        high_seconds = sum(1 for b in bands if b == "high") / (fps or self.fps)
        return {
            "session_id": session_id,
            "frames": len(dets),
            "frames_with_face": int(sum(d.face_detected for d in dets)),
            "duration_seconds": round(dur, 3),
            "fps": round(float(fps or self.fps), 3),
            "mean_risk": round(float(scores.mean()), 4) if scores.size else 0.0,
            "max_risk": round(float(scores.max()), 4) if scores.size else 0.0,
            "p95_risk": round(float(np.percentile(scores, 95)), 4) if scores.size else 0.0,
            "band_counts": {b: bands.count(b) for b in RISK_BANDS},
            "high_seconds": round(high_seconds, 2),
            "high_count": len(events),
            "events": events,
            "mean_latency_ms": round(float(np.mean([d.latency_ms for d in dets])), 3) if dets else 0.0,
            "summary_features": self.session(session_id).tracker.summary(),
        }

    # -- webhook (optional) ------------------------------------------------ #
    @staticmethod
    def post_alert(event: dict[str, Any], url: str | None = None) -> bool:
        """Fire-and-forget alert hook (Slack incoming webhook / internal sink).

        Returns False on any failure — an unreachable alerting endpoint must never
        take down the detection loop.
        """
        url = url or SETTINGS.alert_webhook_url
        if not url:
            return False
        payload = json.dumps({"text": f"AURA fatigue alert: score={event.get('risk_score')}", **event}).encode()
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1.5) as resp:  # pragma: no cover - network
                return 200 <= resp.status < 300
        except Exception as exc:  # pragma: no cover
            log.warning("alert webhook failed: %s", exc)
            return False

    # -- stats ------------------------------------------------------------- #
    @property
    def stats(self) -> dict[str, Any]:
        # filter first: np.nanmean over an all-NaN slice warns and returns NaN, and a
        # /health probe on a freshly started server hits exactly that empty case.
        lat = np.asarray([v for v in self._latency if np.isfinite(v)], dtype=float)
        return {
            **self.extractor.stats,
            "model_loaded": self.model_loaded,
            "mean_latency_ms": round(float(lat.mean()), 3) if lat.size else 0.0,
            "p95_latency_ms": round(float(np.percentile(lat, 95)), 3) if lat.size else 0.0,
            "fps_estimate": round(1000.0 / float(np.median(lat)), 1) if lat.size else 0.0,
            "sessions": len(self._sessions),
            "risk_bands": {"low_lt": self.risk_band_low, "high_gte": self.risk_band_high},
        }

    def close(self) -> None:
        if self.owns_extractor:
            self.extractor.close()

    def __enter__(self) -> "FatigueDetector":
        return self

    def __init_subclass__(cls, **kw: Any) -> None:  # pragma: no cover
        super().__init_subclass__(**kw)

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# CLI demo
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the fatigue detector over a video")
    ap.add_argument("--video", default=str(SETTINGS.videos_dir / "demo_clip.mp4"))
    ap.add_argument("--session", default="cli-demo")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--every", type=int, default=10, help="print one timeline line every N frames")
    ap.add_argument("--csv", default=None, help="write the risk timeline here")
    ap.add_argument("--recommend", action="store_true", help="also ask the LinUCB bandit for a tip at the end")
    ap.add_argument("--log-events", action="store_true", help="persist events through src/event_logger.py")
    args = ap.parse_args(argv)

    if not Path(args.video).exists():
        print(f"video not found: {args.video}  (try: make render-clips)", file=sys.stderr)
        return 1

    det = FatigueDetector()
    if not det.model_loaded:
        return 2
    dets, summary = det.process_video(args.video, session_id=args.session, max_frames=args.max_frames, progress_every=0)
    print(f"\n--- risk timeline ({args.video}) ---")
    print(f'{"t(s)":>7} {"score":>7} {"band":>7} {"ear":>6} {"rear":>6} {"perclos":>8} {"blink/min":>10}')
    for d in dets[:: max(1, args.every)]:
        f = d.features
        print(
            f"{d.timestamp:7.1f} {d.smoothed_score:7.3f} {d.risk_band:>7} "
            f"{f.get('ear_raw', float('nan')):6.3f} {f['ear']:6.3f} {f['perclos']:8.3f} {f['blink_rate']:10.1f}"
        )
    print("\n--- summary ---")
    for k in ("frames", "frames_with_face", "duration_seconds", "fps", "mean_risk", "max_risk", "high_count",
              "high_seconds", "band_counts", "mean_latency_ms"):
        print(f"  {k:18s}: {summary[k]}")

    if args.log_events:
        from src.event_logger import get_event_logger

        logger = get_event_logger()
        for ev in summary["events"]:
            logger.log_event(session_id=args.session, risk_score=ev["risk_score"], risk_band=ev["risk_band"],
                             features=ev["features"], source="cli", event_time=ev["timestamp"], action_taken=None)
        print(f"  logged {len(summary['events'])} events via {logger.describe()}")

    if args.recommend:
        from src.recommendations import LinUCB, tip_pool

        bandit = LinUCB(n_arms=len(tip_pool()), dim=8, rounds=1200, seed=SETTINGS.seed)
        ctx = {
            "risk": float(np.mean([d.smoothed_score for d in dets])),
            "perclos": summary["summary_features"]["perclos"],
            "blink_rate": summary["summary_features"]["blink_rate"],
            "pitch": summary["summary_features"]["pitch"],
            "time_of_day": time.localtime().tm_hour / 24.0,
            "session_length_min": summary["duration_seconds"] / 60.0,
        }
        rec = bandit.recommend(ctx)
        print(f"\nrecommended tip: {rec.tip.title} — {rec.tip.text}  (confidence {rec.confidence:.2f}, arm {rec.arm})")
    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as fh:
            cols = ["timestamp", "risk_score", "smoothed_score", "risk_band", "face_detected"]
            w = csv.writer(fh)
            w.writerow(cols + list(FEATURES.names) + ["ear_raw"])
            for d in dets:
                w.writerow([round(d.timestamp, 3), round(d.risk_score, 4), round(d.smoothed_score, 4), d.risk_band,
                            int(d.face_detected)] + [d.features.get(n) for n in FEATURES.names] + [d.features.get("ear_raw")])
        print(f"  timeline -> {out}")
    print("\n  detector stats:", det.stats)
    det.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
