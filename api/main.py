"""AURA FastAPI service — real-time fatigue inference over HTTP.

Run:

    uvicorn api.main:app --host 0.0.0.0 --port 8000      # or: make api
    open  http://localhost:8000/docs                       # Swagger UI

Endpoints
---------
    GET    /                    service info + model status
    GET    /health              liveness + model/db/backend stats (used by the Docker HEALTHCHECK)
    POST   /detect              one image (multipart or base64 JSON) -> risk score/band/features
    POST   /stream              a video file -> risk timeline, events, tips, summary
    GET    /video/{name}        same pipeline for a clip already in data/videos/ (demo convenience)
    POST   /recommend           LinUCB wellness tip for a context
    POST   /feedback            reward the bandit for a tip that was shown
    GET    /tips                the whole action pool
    GET    /events              recent fatigue events (?session_id=&limit=)
    GET    /events/{session_id} one session's history
    DELETE /events/{session_id} purge a session (?all=1 purges everything)

Notes
-----
* The model bundle is loaded **once** in the lifespan handler; every request reuses it.
* OpenCV/MediaPipe calls block, so they run in a worker thread (``run_in_threadpool``)
  and never stall the event loop.
* Per-session temporal state lives inside ``FatigueDetector`` keyed by ``session_id``, so
  concurrent webcam streams cannot contaminate each other's windows.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from functools import partial
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from api.schemas import (  # noqa: E402
    ClearResponse,
    sanitize,
    DetectRequest,
    DetectResponse,
    EventListResponse,
    FeatureVector,
    FeedbackRequest,
    FeedbackResponse,
    FatigueEvent,
    HealthResponse,
    RecommendRequest,
    RecommendResponse,
    ServiceInfo,
    StreamResponse,
    StreamSummary,
    TimelinePoint,
    TipOut,
)
from src.config import FEATURES, SETTINGS, get_logger  # noqa: E402
from src.event_logger import get_event_logger  # noqa: E402
from src.fatigue_detector import FatigueDetector  # noqa: E402
from src.recommendations import TIP_POOL, context_from_detector_features  # noqa: E402

log = get_logger("aura.api")
START_TS = time.time()
APP_VERSION = "1.0.0"


# --------------------------------------------------------------------------- #
# Lifespan: load everything exactly once
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    detector = FatigueDetector()
    if not detector.model_loaded:
        log.error("starting WITHOUT a model: run `python src/train.py`")
    from src.recommendations import LinUCB

    bandit = LinUCB.load(rounds=SETTINGS.bandit_rounds if detector.model_loaded else 0)
    events = get_event_logger()
    app.state.detector = detector
    app.state.bandit = bandit
    app.state.events = events
    app.state.detections = 0
    app.state.streams = 0
    app.state.start_ts = START_TS
    log.info(
        "ready in %.2fs | model=%s | events=%s | bandit rounds=%d",
        time.perf_counter() - t0,
        detector.model_loaded,
        events.describe(),
        bandit.total_rounds,
    )
    try:
        yield
    finally:
        detector.close()
        log.info("shutdown: %d detections, %d streams", app.state.detections, app.state.streams)


class AuraJSONResponse(JSONResponse):
    """Response renderer that never emits bare NaN (``json.dumps`` rejects it)."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            sanitize(content),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")


app = FastAPI(
    default_response_class=AuraJSONResponse,
    title="AURA — Real-Time Fatigue Detection API",
    version=APP_VERSION,
    description=(
        "MediaPipe Face Mesh features (EAR / PERCLOS / blink rate / head pose) scored by a "
        "LightGBM fatigue classifier, with LinUCB personalised wellness tips and event logging "
        "to MongoDB (SQLite fallback)."
    ),
    lifespan=lifespan,
)

_origins = [o.strip() for o in (SETTINGS.cors_allow_origins or "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """API is JSON-only; keep the surface boring."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-AURA-Version"] = APP_VERSION
    return response


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _det(app_state: Any) -> FatigueDetector:
    detector = getattr(app_state, "detector", None)
    if detector is None or not detector.model_loaded:
        raise HTTPException(status_code=503, detail="model not loaded — run `python src/train.py` and restart")
    return detector


def _decode_image(data: bytes) -> np.ndarray:
    if not data:
        # cv2.imdecode raises a raw assertion on an empty buffer; answer 400 instead.
        raise HTTPException(status_code=400, detail="empty image payload")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise HTTPException(status_code=400, detail="could not decode image (send JPEG/PNG bytes)")
    return img


def _encode_jpeg_b64(img: np.ndarray, quality: int = 80) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:  # pragma: no cover
        return ""
    return base64.b64encode(buf.tobytes()).decode()


def _limits_check(upload: Optional[UploadFile], size: int) -> None:
    if size > SETTINGS.max_upload_bytes:
        raise HTTPException(status_code=413, detail=f"upload exceeds MAX_UPLOAD_MB ({SETTINGS.max_upload_bytes / 1e6:.0f} MB)")


def _event_from_dict(d: dict[str, Any]) -> FatigueEvent:
    return FatigueEvent(
        event_id=str(d.get("event_id", "")),
        timestamp=str(d.get("timestamp", "")),
        session_id=str(d.get("session_id", "")),
        risk_score=float(d.get("risk_score", 0.0)),
        risk_band=str(d.get("risk_band", "low")),
        features=dict(d.get("features") or {}),
        source=str(d.get("source") or "api"),
        action_taken=d.get("action_taken"),
        duration_s=d.get("duration_s"),
        device=d.get("device"),
        sustained_seconds=d.get("sustained_seconds"),
    )


def _versions() -> dict[str, str]:
    import fastapi
    import lightgbm
    import mediapipe
    import numpy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "fastapi": fastapi.__version__,
        "mediapipe": getattr(mediapipe, "__version__", "?"),
        "opencv": cv2.__version__,
        "lightgbm": lightgbm.__version__,
        "scikit-learn": sklearn.__version__,
        "numpy": numpy.__version__,
    }


# --------------------------------------------------------------------------- #
# Meta endpoints
# --------------------------------------------------------------------------- #
@app.get("/", response_model=ServiceInfo, tags=["meta"])
def info() -> Any:
    """Service identity, endpoint map and the current model status."""
    detector: Optional[FatigueDetector] = getattr(app.state, "detector", None)
    metrics: dict[str, Any] = {}
    mpath = SETTINGS.metrics_path
    if mpath.exists():
        import json

        try:
            metrics = json.loads(mpath.read_text())
        except Exception:  # pragma: no cover
            metrics = {}
    ho = (metrics.get("holdout") or {}).get("metrics") or {}
    return {
        "name": "AURA — Real-Time Fatigue Detection API",
        "description": "EAR/PERCLOS/head-pose features from MediaPipe Face Mesh scored by LightGBM, "
        "with LinUCB wellness recommendations and event persistence.",
        "version": APP_VERSION,
        "endpoints": [
            {"method": "GET", "path": "/health", "purpose": "liveness, model + DB status"},
            {"method": "POST", "path": "/detect", "purpose": "single image -> risk score/band/features"},
            {"method": "POST", "path": "/stream", "purpose": "video upload -> timeline, events, tips, summary"},
            {"method": "GET", "path": "/video/{name}", "purpose": "run /stream on a clip already in data/videos"},
            {"method": "POST", "path": "/recommend", "purpose": "LinUCB wellness tip for a context"},
            {"method": "POST", "path": "/feedback", "purpose": "reward the bandit (implicit or explicit)"},
            {"method": "GET", "path": "/tips", "purpose": "wellness action pool"},
            {"method": "GET", "path": "/events", "purpose": "recent fatigue events"},
            {"method": "GET", "path": "/events/{session_id}", "purpose": "one session's history"},
            {"method": "DELETE", "path": "/events/{session_id}", "purpose": "purge a session"},
        ],
        "risk_bands": {"low_lt": SETTINGS.risk_band_low, "medium_lt": SETTINGS.risk_band_high, "high_gte": SETTINGS.risk_band_high},
        "features": list(FEATURES.names),
        "model": {
            "loaded": bool(detector and detector.model_loaded),
            "path": str(SETTINGS.model_path),
            "algorithm": (metrics.get("training") or {}).get("algorithm", "LightGBM binary"),
            "holdout_f1": ho.get("f1"),
            "holdout_roc_auc": ho.get("roc_auc"),
            "operating_threshold": (metrics.get("holdout") or {}).get("operating_threshold"),
        },
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> Any:
    """Liveness/readiness for humans, `curl` and the Docker HEALTHCHECK."""
    detector: Optional[FatigueDetector] = getattr(app.state, "detector", None)
    events = get_event_logger()
    bandit = getattr(app.state, "bandit", None)
    stats = detector.stats if detector else {}
    warnings: list[str] = []
    if detector is None or not detector.model_loaded:
        warnings.append("model not loaded")
    if not events.health()["reachable"]:
        warnings.append("event store unreachable")
    if detector and detector.extractor.backend != "mediapipe":
        warnings.append("mediapipe unavailable, using heuristic haar backend")
    return {
        "status": "ok" if not warnings else "degraded",
        "model_loaded": bool(detector and detector.model_loaded),
        "model_path": str(SETTINGS.model_path),
        "fps_estimate": float(stats.get("fps_estimate", 0.0) or 0.0),
        "db_backend": events.backend,
        "db_reachable": events.health()["reachable"],
        "events_stored": events.count(),
        "bandit_rounds": int(getattr(bandit, "total_rounds", 0)),
        "uptime_seconds": round(time.time() - START_TS, 1),
        "detections": int(getattr(app.state, "detections", 0)),
        "config": SETTINGS.describe(),
        "versions": _versions(),
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
def _detect_payload(detector: FatigueDetector, img: np.ndarray, req: DetectRequest) -> DetectResponse:
    if req.transient:
        det = detector.score_image(img, session_id=req.session_id, transient=True)
    else:
        det = detector.process_frame(img, session_id=req.session_id)
    model_info = {
        "model": detector.model_path.name,
        "feature_names": detector.feature_names,
        "bands": {"low_lt": detector.risk_band_low, "high_gte": detector.risk_band_high},
    }
    payload = DetectResponse(
        session_id=req.session_id,
        risk_score=det.risk_score,
        smoothed_score=det.smoothed_score,
        risk_band=det.risk_band,
        features=FeatureVector(**det.features),
        face_detected=det.face_detected,
        latency_ms=det.latency_ms,
        timestamp=det.timestamp,
        sustained_seconds=det.sustained_seconds,
        event=_event_from_dict(det.event) if det.event else None,
        model=model_info,
    )
    if req.return_annotated:
        from src.face_mesh import FaceMeshExtractor

        face = detector.extractor.detect(img)
        payload.annotated_b64 = _encode_jpeg_b64(FaceMeshExtractor.draw(img, face, show_mesh=False))
    if det.event:
        get_event_logger().log_event(
            session_id=req.session_id,
            risk_score=det.event["risk_score"],
            risk_band=det.event["risk_band"],
            features=det.event["features"],
            source="api",
            event_time=det.event["timestamp"],
            duration_s=det.event.get("sustained_seconds"),
        )
    return payload


@app.post("/detect", response_model=DetectResponse, tags=["detect"], response_model_exclude_none=True)
async def detect_image(
    request: Request,
    file: Optional[UploadFile] = File(None, description="JPEG/PNG frame"),
    session_id: str = Query("default", max_length=120),
    transient: bool = Query(True, description="single-frame mode: no temporal state kept"),
    return_annotated: bool = Query(False),
) -> Any:
    """Score one frame.

    Two content types are supported, so browsers, `curl -F` and JSON clients all work:

    ```bash
    curl -F 'file=@frame.jpg' 'http://localhost:8000/detect?session_id=web-1'
    curl -s -X POST http://localhost:8000/detect -H 'content-type: application/json' \\
         -d '{"image_b64":"<base64>","session_id":"web-1","transient":true}'
    ```
    """
    detector = _det(app.state)

    # A File() parameter makes FastAPI parse the body as form data, so a JSON client
    # never reaches a typed body parameter -- read the raw body ourselves instead.
    payload: dict[str, Any] = {}
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if ctype in {"application/json", "text/json"}:
        try:
            payload = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object")
    defaults = {"session_id": session_id, "transient": transient, "return_annotated": return_annotated}
    try:
        req = DetectRequest.model_validate({**defaults, **payload})
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=json.loads(exc.json())) from exc

    if file is not None:
        raw = await file.read()
        _limits_check(file, len(raw))
        img = _decode_image(raw)
    elif req.image_b64:
        try:
            # validate=True matters here: the permissive mode silently drops characters
            # that are not in the base64 alphabet, so garbage decodes to b"" and then
            # fails deeper down (inside cv2) with a far less useful 500.
            raw = base64.b64decode(req.image_b64, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"image_b64 is not valid base64: {exc}") from exc
        if not raw:
            raise HTTPException(status_code=400, detail="image_b64 decoded to zero bytes")
        _limits_check(None, len(raw))
        img = _decode_image(raw)
    else:
        raise HTTPException(status_code=422, detail="send an image: multipart field 'file' or JSON 'image_b64'")
    out = await run_in_threadpool(_detect_payload, detector, img, req)
    app.state.detections += 1
    return out


def _process_video(detector: FatigueDetector, bandit: Any, path: Path, session_id: str, *, fps: float | None,
                   max_frames: int, sample_every: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    if sample_every > 1:
        # Read only every Nth frame: constant-rate decoupling of cost vs. time resolution.
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail=f"cannot decode video {path.name}")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or detector.fps
        i, kept = 0, []
        while len(kept) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if i % sample_every == 0:
                kept.append((i / src_fps, frame))
            i += 1
        cap.release()
        eff_fps = src_fps * sample_every
        dets = []
        for t, frame in kept:
            dets.append(detector.process_frame(frame, t=t, session_id=session_id))
        summary = detector.summarise(session_id, dets, fps=eff_fps)
        summary["frames"] = len(kept)
        timeline = [d for d in dets]
    else:
        dets, summary = detector.process_video(
            path, session_id=session_id, fps=fps, max_frames=max_frames
        )
        timeline = dets
    summary["processing_seconds"] = round(time.perf_counter() - t0, 3)

    events = []
    logger = get_event_logger()
    tips: list[dict[str, Any]] = []
    for ev in summary["events"]:
        feats = ev["features"]
        rec = bandit.recommend(
            context_from_detector_features(feats, risk=ev["risk_score"], session_length_min=summary["duration_seconds"] / 60.0)
        )
        doc = logger.log_event(
            session_id=session_id,
            risk_score=ev["risk_score"],
            risk_band=ev["risk_band"],
            features=feats,
            source="stream",
            action_taken=rec.tip_id,
            event_time=ev["timestamp"],
            duration_s=ev.get("sustained_seconds"),
        )
        events.append({**doc, "sustained_seconds": ev.get("sustained_seconds")})
        tips.append(
            {
                "at": ev["timestamp"],
                "risk_score": ev["risk_score"],
                **rec.to_dict(),
            }
        )
    step = max(1, len(timeline) // 240)  # cap the payload at ~240 points
    return {
        "session_id": session_id,
        "video": path.name,
        "summary": {k: summary[k] for k in (
            "frames", "frames_with_face", "duration_seconds", "fps", "mean_risk", "max_risk", "p95_risk",
            "high_count", "high_seconds", "band_counts", "mean_latency_ms", "processing_seconds")},
        "events": events,
        "tips": tips,
        "timeline": [{"t": round(d.timestamp, 3), "score": round(d.smoothed_score, 4), "band": d.risk_band}
                     for d in timeline[::step]],
        "feature_summary": summary["summary_features"],
    }


@app.post("/stream", response_model=StreamResponse, tags=["detect"])
async def stream_video(
    file: UploadFile = File(..., description="MP4/AVI/MOV video"),
    session_id: str = Query("stream", max_length=120),
    max_frames: int = Query(1500, ge=1, le=20000),
    sample_every: int = Query(1, ge=1, le=10, description="process every Nth frame (speed vs. resolution)"),
    fps: Optional[float] = Query(None, gt=0, description="override the file's frame rate"),
) -> Any:
    """Upload a video, get back the full risk timeline, events and tips."""
    detector = _det(app.state)
    bandit = app.state.bandit
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    raw = await file.read()
    _limits_check(file, len(raw))
    tmp = ROOT / "data" / "videos" / f"_upload_{int(time.time()*1000)}{suffix}"
    tmp.write_bytes(raw)
    try:
        out = await run_in_threadpool(
            partial(_process_video, detector, bandit, tmp, session_id,
                    fps=fps, max_frames=max_frames, sample_every=sample_every)
        )
    finally:
        try:
            tmp.unlink()
        except OSError:  # pragma: no cover
            pass
    app.state.streams += 1
    return out


@app.get("/video/{name}", response_model=StreamResponse, tags=["detect"])
def stream_local_video(
    name: str,
    session_id: str = Query("local", max_length=120),
    max_frames: int = Query(2000, ge=1, le=20000),
    sample_every: int = Query(1, ge=1, le=10),
) -> Any:
    """Run the streaming pipeline on a clip that already ships in ``data/videos``."""
    detector = _det(app.state)
    candidate = Path(SETTINGS.videos_dir) / (Path(name).name if name.endswith(".mp4") else f"{name}.mp4")
    if not candidate.exists():
        available = sorted(p.stem for p in Path(SETTINGS.videos_dir).glob("*.mp4"))
        raise HTTPException(status_code=404, detail=f"no such clip. available: {available}")
    return _process_video(detector, app.state.bandit, candidate, session_id, fps=None,
                          max_frames=max_frames, sample_every=sample_every)


# --------------------------------------------------------------------------- #
# Recommendations
# --------------------------------------------------------------------------- #
@app.get("/tips", response_model=list[TipOut], tags=["recommend"])
def tips() -> Any:
    """The wellness action pool the bandit chooses from."""
    return [
        {"tip_id": t.tip_id, "title": t.title, "text": t.text, "category": t.category, "duration_s": t.duration_s}
        for t in TIP_POOL
    ]


@app.post("/recommend", response_model=RecommendResponse, tags=["recommend"])
def recommend(req: RecommendRequest) -> Any:
    """LinUCB: best tip for this fatigue context + its confidence and ranking."""
    bandit = app.state.bandit
    ctx = req.context.model_dump()
    x = context_from_detector_features(
        {"perclos": ctx["perclos"], "blink_rate": ctx["blink_rate"], "ear": ctx["eye_openness"], "pitch": ctx["pitch"]},
        risk=ctx["risk"],
        time_of_day=ctx["time_of_day"],
        session_length_min=ctx["session_length_min"],
    )
    rec = bandit.recommend(x, top_k=req.top_k)
    if req.record:
        # attach the chosen tip to the session's most recent event
        logger = get_event_logger()
        recent = logger.get_recent(req.session_id, 1)
        if recent:
            ev = recent[0]
            logger.log_event(
                session_id=req.session_id,
                risk_score=ev["risk_score"],
                risk_band=ev["risk_band"],
                features=ev.get("features") or {},
                source=ev.get("source") or "api",
                action_taken=rec.tip_id,
                event_id=ev.get("event_id"),
                event_time=ev.get("timestamp"),
            )
    return {
        **rec.to_dict(),
        "round": int(bandit.total_rounds),
    }


@app.post("/feedback", response_model=FeedbackResponse, tags=["recommend"])
def feedback(req: FeedbackRequest) -> Any:
    """Online learning hook: reward an arm from a real interaction."""
    bandit = app.state.bandit
    r = bandit.report_feedback(
        req.arm,
        risk_before=req.risk_before,
        risk_after=req.risk_after,
        acknowledged=req.acknowledged,
    )
    if bandit.total_rounds % 50 == 0:
        bandit.save()
    return {"reward": round(r, 4), "total_rounds": int(bandit.total_rounds), "arm": req.arm}


@app.get("/bandit", tags=["recommend"])
def bandit_stats() -> Any:
    """Diagnostics for the recommendation policy (pulls, mean reward, regret)."""
    bandit = app.state.bandit
    out = bandit.stats()
    if bandit.regret_curve:
        out["regret_curve"] = bandit.regret_curve[-20:]
    out["regret"] = bandit.regret_stats()
    return out


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #
@app.get("/events", response_model=EventListResponse, tags=["events"])
def list_events(
    session_id: Optional[str] = Query(None, max_length=120),
    limit: int = Query(50, ge=1, le=1000),
) -> Any:
    """Most recent fatigue events (optionally filtered to one session)."""
    logger = get_event_logger()
    rows = logger.get_recent(session_id, limit)
    return {"backend": logger.describe(), "count": len(rows), "events": [_event_from_dict(r) for r in rows]}


@app.get("/events/{session_id}", response_model=EventListResponse, tags=["events"])
def session_events(session_id: str, limit: int = Query(200, ge=1, le=1000)) -> Any:
    """One session's event history."""
    logger = get_event_logger()
    rows = logger.get_recent(session_id, limit)
    return {"backend": logger.describe(), "count": len(rows), "events": [_event_from_dict(r) for r in rows]}


@app.delete("/events/{session_id}", response_model=ClearResponse, tags=["events"])
def clear_events(session_id: str, all: bool = Query(False, description="ignore session_id and purge everything")) -> Any:
    """Delete a session's events (UI's 'clear events' button)."""
    logger = get_event_logger()
    target = None if all else session_id
    removed = logger.clear_session(target)
    detector = getattr(app.state, "detector", None)
    if detector is not None and not all:
        detector.reset_session(session_id)
    return {"session_id": session_id, "removed": removed, "backend": logger.backend}


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover
    log.exception("unhandled error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=500, content={"detail": "internal error", "error": type(exc).__name__})


def run() -> None:
    """`python -m api.main` / `aura-api` entry point."""
    import uvicorn

    uvicorn.run("api.main:app", host=SETTINGS.api_host, port=SETTINGS.api_port, reload=False, log_level=SETTINGS.log_level.lower())


if __name__ == "__main__":
    run()
