"""AURA — Streamlit demo UI.

Run:  ``streamlit run app/streamlit_app.py``   (or ``make ui`` / docker compose :8501)

Four tabs
---------
1. **Live webcam**  — frames through the detector, annotated feed with a risk-colour
   overlay (green/amber/red), live gauge, rolling event feed.
2. **Upload video** — progress bar, risk timeline chart, event table, tip list,
   annotated key frames.  A bundled sample clip is always available, which is what
   you use on a machine without a camera (this sandbox has none).
3. **Recommendations** — LinUCB tip for the current fatigue context, policy table and
   the cumulative-regret curve that shows the bandit learning.
4. **Events** — persisted fatigue events from the API/event store, with purge.

Two engines, one UI
-------------------
* `In-process` — imports `src/` directly (works with `streamlit run` alone).
* `API`        — calls `API_URL` (Docker Compose sets `http://api:8000`).  Never
  hardcoded: the default comes from the `API_URL` environment variable so the same
  image works in compose, in the sandbox preview and on localhost.
"""

from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import cv2  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import FEATURES, SETTINGS  # noqa: E402

st.set_page_config(page_title="AURA — Real-Time Fatigue Detection", page_icon="🎯", layout="wide")

API_URL = (os.getenv("API_URL") or SETTINGS.api_url or "http://localhost:8000").rstrip("/")
DEMO_CLIP = ROOT / "data" / "videos" / "demo_clip.mp4"
BAND_COLORS = {"low": "#2ecc71", "medium": "#f1c40f", "high": "#e74c3c"}
SAMPLE_SECONDS = 85  # how much of an uploaded file to process by default


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model bundle …")
def get_local_engine():
    """Detector + bandit, loaded once per Streamlit session."""
    from src.fatigue_detector import FatigueDetector
    from src.recommendations import LinUCB

    det = FatigueDetector()
    # No model -> no risk scores -> no meaningful contexts, so do not fake a policy.
    # With a model, warm-start exactly like the API does (same SETTINGS.bandit_rounds,
    # and LinUCB.load persists it so both processes agree on one policy).
    bandit = LinUCB.load(rounds=SETTINGS.bandit_rounds if det.model_loaded else 0)
    return det, bandit


def api_get(path: str, **params):
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=6)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"API request failed ({path}): {exc}")
        return None


def api_post(path: str, **kwargs):
    try:
        r = requests.post(f"{API_URL}{path}", timeout=180, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as exc:
        detail = exc.response.text[:400] if exc.response is not None else str(exc)
        st.error(f"API error {path}: {detail}")
        return None
    except Exception as exc:
        st.error(f"API request failed ({path}): {exc}")
        return None


def detect_frame_local(detector, frame, session_id: str):
    return detector.process_frame(frame, session_id=session_id)


def annotate(detector, frame, det) -> np.ndarray:
    """Draw the box, the EAR/PERCLOS HUD and a risk-colour border."""
    from src.face_mesh import FaceMeshExtractor

    face = detector.extractor.detect(frame)
    out = FaceMeshExtractor.draw(frame, face, show_mesh=False)
    color = (60, 200, 90) if det.risk_band == "low" else (80, 200, 240) if det.risk_band == "medium" else (70, 70, 235)
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), color, 6)
    f = det.features
    lines = [
        f"RISK {det.smoothed_score:.2f}  [{det.risk_band.upper()}]",
        f"EAR {f.get('ear_raw', float('nan')):.3f}  REAR {f['ear']:.2f}  base {f.get('ear_baseline', 1):.2f}",
        f"PERCLOS {f['perclos']:.2f}   blink {f['blink_rate']:.0f}/min",
        f"pitch {f['pitch']:+.1f}  yaw {f['yaw']:+.1f}  roll {f['roll']:+.1f}",
    ]
    for i, txt in enumerate(lines):
        y = 26 + i * 24
        cv2.rectangle(out, (8, y - 18), (min(w - 8, 430), y + 6), (20, 20, 20), -1)
        cv2.putText(out, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def probe_webcam(index: int = 0) -> tuple[bool, str]:
    """Return (available, message) without keeping the device open."""
    try:
        cap = cv2.VideoCapture(index)
    except Exception as exc:  # pragma: no cover
        return False, f"OpenCV could not enumerate the camera: {exc}"
    if not cap.isOpened():
        cap.release()
        return False, f"no camera at index {index}"
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return False, f"camera {index} opened but returned no frame (headless environment)"
    return True, f"camera {index} OK ({frame.shape[1]}x{frame.shape[0]})"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def sidebar() -> dict:
    st.sidebar.title("🎯 AURA")
    st.sidebar.caption("Real-time fatigue detection service")
    engine = st.sidebar.radio("Engine", ["In-process", f"API ({API_URL})"], help="In-process imports src/ directly; API calls the FastAPI service.")
    session_id = st.sidebar.text_input("Session id", value=os.getenv("SESSION_ID") or f"ui-{int(time.time()) % 100000}")
    st.sidebar.divider()

    metrics: dict = {}
    mpath = SETTINGS.metrics_path
    if mpath.exists():
        import json

        try:
            metrics = json.loads(mpath.read_text())
        except Exception:
            metrics = {}
    ho = (metrics.get("holdout") or {}).get("metrics") or {}
    cv = metrics.get("cv") or {}
    ev = metrics.get("evaluation") or {}
    if ho:
        c1, c2 = st.sidebar.columns(2)
        c1.metric("Holdout F1", f"{ho.get('f1', float('nan')):.3f}")
        c2.metric("ROC-AUC", f"{ho.get('roc_auc', float('nan')):.3f}")
        c3, c4 = st.sidebar.columns(2)
        c3.metric("Precision", f"{ho.get('precision', float('nan')):.3f}")
        c4.metric("Recall", f"{ho.get('recall', float('nan')):.3f}")
        fps = (ev.get("pipeline_benchmark") or {}).get("fps_sustained") or (ev.get("model_benchmark") or {}).get("fps_model_only")
        st.sidebar.metric("Latency", f"{(ev.get('pipeline_benchmark') or {}).get('median_ms', '—')} ms", f"{fps} FPS" if fps else None)
        st.sidebar.caption(
            f"Subject-wise holdout on **{'/'.join(metrics.get('holdout', {}).get('test_subjects', []))}** · "
            f"{metrics.get('dataset', {}).get('rows', '?')} windows · "
            f"EAR-rule baseline F1 {(metrics.get('baseline_threshold_rule') or {}).get('metrics', {}).get('f1', float('nan')):.3f}"
        )
    else:
        st.sidebar.warning("No metrics yet — run `python src/train.py`.")

    st.sidebar.divider()
    st.sidebar.subheader("Status")
    if engine == "In-process":
        det, bandit = get_local_engine()
        st.sidebar.write(f"Model: **{'loaded**' if det.model_loaded else '**missing**'}")
        st.sidebar.write(f"Landmark backend: `{det.extractor.backend}`")
        st.sidebar.write(f"Bandit rounds: {bandit.total_rounds}")
        from src.event_logger import get_event_logger

        h = get_event_logger().health()
        st.sidebar.write(f"Event store: `{h['backend']}` ({h['events']} events)")
        st.sidebar.caption(h.get("fallback_note") or "")
        events_source = "local"
    else:
        h = api_get("/health")
        if h:
            st.sidebar.write(f"Status: **{h['status']}**")
            st.sidebar.write(f"Model loaded: {h['model_loaded']} · est. {h['fps_estimate']:.0f} FPS")
            st.sidebar.write(f"Event store: `{h['db_backend']}` ({h['events_stored']} events)")
            st.sidebar.write(f"Bandit rounds: {h['bandit_rounds']}")
            for w in h.get("warnings", []):
                st.sidebar.warning(w)
        events_source = "api"

    st.sidebar.divider()
    low = st.sidebar.slider("medium band ≥", 0.05, 0.6, float(SETTINGS.risk_band_low), 0.01)
    high = st.sidebar.slider("high band ≥", 0.4, 0.95, float(SETTINGS.risk_band_high), 0.01)
    if st.sidebar.button("🗑 Clear my session events"):
        if events_source == "api":
            out = requests.delete(f"{API_URL}/events/{session_id}", timeout=10)
            st.success(f"removed {out.json().get('removed', '?')} events")
        else:
            from src.event_logger import get_event_logger

            st.success(f"removed {get_event_logger().clear_session(session_id)} events")
    return {
        "engine": engine,
        "session_id": session_id or "ui",
        "bands": (low, max(high, low + 0.01)),
        "metrics": metrics,
        "events_source": events_source,
    }


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def tab_live(cfg: dict) -> None:
    det, bandit = get_local_engine() if cfg["engine"] == "In-process" else (None, None)
    st.subheader("Live webcam")
    ok, msg = probe_webcam(0)
    if not ok:
        st.warning(f"Webcam not detected — {msg}. Use the **Upload video** tab instead; "
                   "the detection path is identical (both call `FatigueDetector.process_frame`).")
        if DEMO_CLIP.exists() and st.button("▶ Run the live loop on the bundled demo clip instead"):
            st.session_state["live_fallback"] = True
    else:
        st.success(msg)

    if cfg["engine"] != "In-process":
        st.info("Live webcam mode runs in-process (a browser cannot stream frames to the API one by one "
                "without extra plumbing). Switch the engine selector for API testing.")
        return

    stop = st.toggle("Start camera", value=False)
    gauge = st.empty()
    feed = st.empty()
    events_box = st.empty()
    history: list[float] = []
    events: list[dict] = []

    cap_index = 0 if ok else None
    if not ok and not st.session_state.get("live_fallback"):
        return
    if not ok:
        cap = cv2.VideoCapture(str(DEMO_CLIP))
    else:
        cap = cv2.VideoCapture(cap_index)
    if not cap.isOpened():  # pragma: no cover
        st.error("cannot open the video source")
        return
    det.risk_band_low, det.risk_band_high = cfg["bands"]
    det.reset_session(cfg["session_id"])
    frame_i = 0
    while stop and cap.isOpened():
        ok_read, frame = cap.read()
        if not ok_read:
            if not ok:  # demo loop restarts
                cap.release()
                cap = cv2.VideoCapture(str(DEMO_CLIP))
                det.reset_session(cfg["session_id"])
                continue
            break
        frame_i += 1
        d = detect_frame_local(det, frame, cfg["session_id"])
        history.append(d.smoothed_score)
        if d.event:
            events.insert(0, d.event)
            from src.event_logger import get_event_logger

            get_event_logger().log_event(
                session_id=cfg["session_id"],
                risk_score=d.event["risk_score"],
                risk_band=d.event["risk_band"],
                features=d.event["features"],
                source="webcam",
                event_time=d.event["timestamp"],
            )
        if frame_i % 2 == 0:
            feed.image(annotate(det, frame, d), channels="BGR", use_container_width=True)
            last = history[-1]
            gauge.progress(min(1.0, last), text=f"risk {last:.2f} — {d.risk_band.upper()}")
            with events_box.container():
                for e in events[:4]:
                    st.error(f"⚠ {time.strftime('%H:%M:%S')} sustained high risk "
                             f"{e['risk_score']:.2f} for {e['sustained_seconds']:.1f}s — tip: "
                             f"{bandit.recommend(context_from_features(e['features'], e['risk_score'])).title}")
    cap.release()
    if history:
        st.caption(f"{len(history)} frames processed this loop · mean risk {np.mean(history):.2f}")


def context_from_features(feat: dict, risk: float):
    from src.recommendations import context_from_detector_features

    return context_from_detector_features(feat, risk=risk)


def tab_upload(cfg: dict) -> None:
    st.subheader("Analyse a video")
    col1, col2 = st.columns([2, 1])
    with col1:
        upload = st.file_uploader("MP4 / AVI / MOV", type=["mp4", "avi", "mov", "mkv"])
    with col2:
        if DEMO_CLIP.exists() and st.button("▶ use bundled demo clip", use_container_width=True):
            upload = DEMO_CLIP
    seconds = st.slider("Analyse first N seconds", 5, 180, SAMPLE_SECONDS, 5)
    if not upload:
        st.info("Pick a video (a webcam recording, a phone clip, or the bundled sample).")
        return

    path = Path(upload) if isinstance(upload, (str, Path)) else None
    tmp = None
    if path is None:
        suffix = Path(getattr(upload, "name", "video.mp4")).suffix or ".mp4"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp.write(upload.getbuffer())
        tmp.close()
        path = Path(tmp.name)

    if cfg["engine"] == "In-process":
        det, bandit = get_local_engine()
        det.risk_band_low, det.risk_band_high = cfg["bands"]
        det.reset_session(cfg["session_id"])
        cap = cv2.VideoCapture(str(path))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or SETTINGS.fps
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        limit = min(total or 10**9, int(seconds * fps))
        progress = st.progress(0.0, text="processing frames …")
        dets: list = []
        t0 = time.time()
        i = 0
        while i < limit:
            ok, frame = cap.read()
            if not ok:
                break
            dets.append(det.process_frame(frame, session_id=cfg["session_id"]))
            i += 1
            if i % 5 == 0:
                progress.progress(min(1.0, i / max(1, limit)), text=f"processed {i}/{limit} frames")
        cap.release()
        progress.empty()
        summary = det.summarise(cfg["session_id"], dets, fps=fps)
        summary["processing_seconds"] = round(time.time() - t0, 2)
        result = {
            "session_id": cfg["session_id"],
            "summary": summary,
            "timeline": [{"t": d.timestamp, "score": d.smoothed_score, "band": d.risk_band} for d in dets],
            "events": summary["events"],
            "feature_summary": summary["summary_features"],
        }
    else:
        with open(path, "rb") as fh:
            result = api_post("/stream", files={"file": fh}, params={"session_id": cfg["session_id"], "max_frames": int(seconds * 30)})
        if not result:
            return
    if tmp:
        os.unlink(tmp.name)

    s = result["summary"]
    st.success(
        f"Analysed **{s['frames']}** frames ({s['duration_seconds']:.1f}s @ {s['fps']:.1f} FPS) in "
        f"{s.get('processing_seconds', 0):.1f}s → {s['frames_with_face']} with a face"
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("mean risk", f"{s['mean_risk']:.2f}")
    c2.metric("max risk", f"{s['max_risk']:.2f}")
    c3.metric("high-risk events", s["high_count"])
    c4.metric("high seconds", f"{s.get('high_seconds', 0):.1f}s")
    c5.metric("ms / frame", f"{s.get('mean_latency_ms', 0):.1f}")

    tl = pd.DataFrame(result["timeline"])
    if not tl.empty:
        tl["band"] = tl["band"].astype(str)
        chart = (
            alt.Chart(tl)
            .mark_line(point=False)
            .encode(
                x=alt.X("t:Q", title="seconds"),
                y=alt.Y("score:Q", title="risk score", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "band:N",
                    scale=alt.Scale(domain=["low", "medium", "high"], range=["#2ecc71", "#f1c40f", "#e74c3c"]),
                ),
                tooltip=["t", "score", "band"],
            )
            .properties(height=260)
        )
        st.altair_chart(chart, use_container_width=True)
        st.caption("The line is the EMA-smoothed session risk score; colours mark the risk band.")

    fs = result.get("feature_summary") or {}
    if fs:
        cols = st.columns(4)
        for c, key, fmt in zip(
            cols,
            ("ear", "perclos", "blink_rate", "pitch"),
            ("{:.2f}", "{:.2f}", "{:.0f}/min", "{:+.1f}°"),
        ):
            v = fs.get(key)
            c.metric({"ear": "REAR (norm. EAR)", "perclos": "PERCLOS", "blink_rate": "blink rate", "pitch": "pitch Δ"}[key],
                     fmt.format(v) if isinstance(v, (int, float)) else "—")

    if result["events"]:
        st.markdown("#### Fatigue events")
        df = pd.DataFrame(
            [
                {
                    "t (s)": round(float(e.get("timestamp", 0)), 1),
                    "score": round(float(e.get("risk_score", 0)), 3),
                    "band": e.get("risk_band"),
                    "sustained (s)": e.get("sustained_seconds"),
                    "tip": e.get("action_taken"),
                }
                for e in result["events"]
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    if result.get("tips"):
        st.markdown("#### Recommendations issued")
        for tip in result["tips"]:
            st.info(f"**{tip.get('title')}** at t={tip.get('at', 0):.1f}s — {tip.get('text')}  \n"
                    f"_confidence {tip.get('confidence', 0):.2f} · expected relief {tip.get('expected_reward', 0):.2f}_")
    if path is not None and tmp is None:
        st.video(str(path))


def tab_recommend(cfg: dict) -> None:
    st.subheader("Personalised wellness tips (LinUCB)")
    c1, c2, c3, c4 = st.columns(4)
    risk = c1.slider("fatigue risk", 0.0, 1.0, 0.72, 0.01)
    perclos = c2.slider("PERCLOS", 0.0, 1.0, 0.35, 0.01)
    blink = c3.slider("blink rate /min", 0.0, 30.0, 8.0, 0.5)
    pitch = c4.slider("head pitch Δ (°)", -10.0, 40.0, 12.0, 0.5)
    hour = st.slider("time of day (h)", 0.0, 23.5, float(time.localtime().tm_hour), 0.5)
    session_len = st.slider("session length (min)", 0.0, 180.0, 45.0, 5.0)

    ctx = {
        "risk": risk,
        "perclos": perclos,
        "blink_rate": blink,
        "eye_openness": max(0.2, 1.0 - perclos),
        "pitch": pitch,
        "time_of_day": hour,
        "session_length_min": session_len,
    }
    if st.button("Ask the bandit", type="primary"):
        if cfg["engine"] == "In-process":
            from src.recommendations import LinUCB, context_from_detector_features

            bandit = get_local_engine()[1]
            rec = bandit.recommend(context_from_detector_features(
                {"perclos": perclos, "blink_rate": blink, "ear": 1.0 - perclos, "pitch": pitch}, risk=risk,
                time_of_day=hour, session_length_min=session_len))
            out = {"round": bandit.total_rounds, **rec.to_dict()}
        else:
            out = api_post("/recommend", json={"context": ctx, "session_id": cfg["session_id"], "top_k": 5})
        if out:
            if risk < 0.4:
                st.balloons()
            st.markdown(f"### 💡 {out['title']}")
            st.write(out["text"])
            m1, m2, m3 = st.columns(3)
            m1.metric("confidence", f"{out['confidence']:.2f}")
            m2.metric("expected relief", f"{out['expected_reward']:.2f}")
            m3.metric("uncertainty", f"{out['uncertainty']:.2f}")
            rank = pd.DataFrame(out.get("ranking", []))
            if not rank.empty:
                st.dataframe(rank, use_container_width=True, hide_index=True)

    st.divider()
    if cfg["engine"] == "In-process":
        from src.recommendations import LinUCB

        bandit = get_local_engine()[1]
        stats = bandit.stats()
        regret = bandit.regret_stats()
    else:
        stats = api_get("/bandit") or {}
        regret = stats.get("regret", {})
    if stats:
        st.markdown("#### Bandit state")
        a, b, c = st.columns(3)
        a.metric("online rounds", stats.get("total_rounds", 0))
        b.metric("cumulative regret", f"{stats.get('cumulative_regret', 0):.1f}")
        c.metric("α (exploration)", stats.get("alpha", 1.0))
        df = pd.DataFrame(stats.get("arms", []))
        if not df.empty:
            df = df[["tip_id", "title", "pulls", "share", "mean_reward"]]
            df["share"] = (df["share"] * 100).round(1)
            st.dataframe(df, use_container_width=True, hide_index=True)
        curve = stats.get("regret_curve") or []
        if curve:
            st.caption("cumulative regret (sub-linear ⇒ the policy is learning)")
            st.line_chart(pd.DataFrame({"round": range(len(curve)), "regret": curve}))
        elif regret:
            st.caption(f"regret per round: first decile {regret.get('regret_per_round_first_decile')} → "
                       f"last decile {regret.get('regret_per_round_last_decile')} "
                       f"(decreasing={regret.get('decreasing')})")


def tab_events(cfg: dict) -> None:
    st.subheader("Persisted fatigue events")
    if st.button("refresh"):
        st.rerun()
    if cfg["engine"] == "In-process":
        from src.event_logger import get_event_logger

        logger = get_event_logger()
        st.caption(f"store: `{logger.describe()}` · total {logger.count()} events")
        rows = logger.get_recent(None, 200)
        sess = logger.get_recent(cfg["session_id"], 60)
    else:
        payload = api_get("/events", limit=200) or {}
        rows = payload.get("events", [])
        st.caption(f"store: `{payload.get('backend', '?')}` · total {payload.get('count', 0)} events")
        sess = (api_get(f"/events/{cfg['session_id']}", limit=60) or {}).get("events", [])

    def show(data, label):
        st.markdown(f"**{label}**")
        if not data:
            st.write("_no events yet — run a video or the live tab_")
            return
        df = pd.DataFrame(data)
        if "features" in df:
            feat = pd.json_normalize(df["features"].fillna({}))
            keep = [c for c in ("perclos", "ear", "blink_rate", "pitch", "ear_raw") if c in feat]
            df = pd.concat([df.drop(columns=["features"]), feat[keep]], axis=1)
        st.dataframe(df, use_container_width=True, hide_index=True)

    show(rows, f"all sessions ({len(rows)})")
    show(sess, f"this session: {cfg['session_id']} ({len(sess)})")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("🎯 AURA — Real-Time Fatigue Detection")
    cfg = sidebar()
    st.caption(
        f"Engine: **{cfg['engine']}** · session `{cfg['session_id']}` · bands "
        f"low < {cfg['bands'][0]:.2f} ≤ medium < {cfg['bands'][1]:.2f} ≤ high · "
        f"features: {', '.join(FEATURES.names)}"
    )
    live, upload, rec, events = st.tabs(["🎥 Live webcam", "📤 Upload video", "🌱 Recommendations", "📊 Events"])
    with live:
        tab_live(cfg)
    with upload:
        tab_upload(cfg)
    with rec:
        tab_recommend(cfg)
    with events:
        tab_events(cfg)

    st.divider()
    st.caption(
        "AURA · MediaPipe Face Mesh → EAR/PERCLOS/head-pose → LightGBM → risk band → LinUCB tip. "
        "Events go to MongoDB when `MONGO_URI` is set, otherwise SQLite. "
        "This demo renders features from real pixels — the classifier is never bypassed."
    )


main()
