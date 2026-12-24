"""Central configuration for the AURA fatigue-detection service.

Every tunable lives here (paths, thresholds, model hyper-parameters).  Values
may be overridden from the environment / a local ``.env`` file so the same code
runs unchanged in a notebook, the FastAPI service, Streamlit and Docker.

Usage::

    from src.config import SETTINGS
    SETTINGS.risk_band_high          # -> 0.67
    SETTINGS.models_dir              # -> PosixPath('<repo>/models')
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # optional: python-dotenv is in requirements.txt but not strictly required
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - only hit without python-dotenv
    pass


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LABELS_DIR = DATA_DIR / "labels"
VIDEOS_DIR = DATA_DIR / "videos"
IMAGES_DIR = DATA_DIR / "images"
EVAL_DIR = PROJECT_ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"

for _p in (MODELS_DIR, LABELS_DIR, VIDEOS_DIR, IMAGES_DIR, RESULTS_DIR, SCREENSHOTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Environment helpers
# --------------------------------------------------------------------------- #
def _env_str(key: str, default: str = "") -> str:
    val = os.getenv(key)
    return val.strip() if val and val.strip() else default


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env_str(key, str(default)))
    except (TypeError, ValueError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(float(_env_str(key, str(default))))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- #
# Landmark topology (MediaPipe Face Mesh)
# --------------------------------------------------------------------------- #
#: Standard 468-landmark layout; ``refine_landmarks=True`` appends 10 iris pts.
N_LANDMARKS = 468
N_LANDMARKS_REFINED = 478

#: (outer corner, upper lid x3, inner corner, lower lid x3) — vertical/horizontal ratio.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
#: Iris centres added by ``refine_landmarks`` (used for gaze / occlusion checks).
LEFT_IRIS = (468, 469, 470, 471)
RIGHT_IRIS = (473, 474, 475, 476)

LEFT_EYE_UPPER_LID = (33, 160, 158, 133)
RIGHT_EYE_UPPER_LID = (362, 385, 387, 263)

#: Mouth contour (outer corners + upper/lower lip mid-points).
MOUTH = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291)
LEFT_MOUTH_CORNER = 61
RIGHT_MOUTH_CORNER = 291
UPPER_LIP_MID = 13
LOWER_LIP_MID = 14

#: Canonical 3-D face model (mm) for ``cv2.solvePnP`` head-pose estimation.
#: Expressed in **image-aligned** axes (x right, y down, z into the screen) so a
#: frontal face yields R ~ I and pitch/yaw/roll are ~0 out of the box.
#: Order: nose tip, chin, image-left eye outer, image-right eye outer,
#:        image-left mouth corner, image-right mouth corner.
PnP_OBJECT_POINTS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),
    (0.0, 63.6, 12.5),
    (-43.3, -32.7, 26.0),
    (43.3, -32.7, 26.0),
    (-28.9, 28.9, 24.1),
    (28.9, 28.9, 24.1),
)
PNP_IMAGE_INDICES = (1, 152, 33, 263, 61, 291)
#: Maximum plausible in-plane head rotation before a solvePnP answer is treated
#: as a flipped/degenerate solution.
PnP_MAX_DEGREES = 80.0


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Settings:
    """Immutable, environment-aware runtime configuration."""

    # -- paths -------------------------------------------------------------- #
    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR
    models_dir: Path = MODELS_DIR
    labels_dir: Path = LABELS_DIR
    videos_dir: Path = VIDEOS_DIR
    images_dir: Path = IMAGES_DIR
    results_dir: Path = RESULTS_DIR
    screenshots_dir: Path = SCREENSHOTS_DIR

    # -- feature extraction ------------------------------------------------- #
    fps: float = field(default_factory=lambda: _env_float("ASSUMED_FPS", 25.0))
    #: length of the rolling temporal window used for PERCLOS / blink-rate.
    window_seconds: float = field(default_factory=lambda: _env_float("WINDOW_SECONDS", 6.0))
    #: EAR below this = eye considered closed (calibrated on the labelled clips:
    #: 0.20 sits between the measured "closed" cluster ~0.11-0.17 and "open" ~0.26+).
    ear_closed_threshold: float = field(default_factory=lambda: _env_float("EAR_CLOSED_THRESHOLD", 0.20))
    #: EAR above this = eye definitively open (hysteresis for blink detection).
    ear_open_threshold: float = field(default_factory=lambda: _env_float("EAR_OPEN_THRESHOLD", 0.26))
    # -- session self-calibration ------------------------------------------- #
    #: The model vector uses **REAR** = EAR / (this subject's open-eye baseline), so
    #: absolute eyelid geometry cancels out.  REAR ~1.0 open, ~0.35 fully closed.
    rear_closed_threshold: float = field(default_factory=lambda: _env_float("REAR_CLOSED_THRESHOLD", 0.65))
    rear_open_threshold: float = field(default_factory=lambda: _env_float("REAR_OPEN_THRESHOLD", 0.78))
    #: quantile of the session's EAR history taken as the "open eye" baseline
    ear_baseline_quantile: float = field(default_factory=lambda: _env_float("EAR_BASELINE_QUANTILE", 0.8))
    #: quantile of the session's pitch history taken as the "upright" baseline
    pitch_baseline_quantile: float = field(default_factory=lambda: _env_float("PITCH_BASELINE_QUANTILE", 0.25))
    #: how often (s) the baselines are resampled from the session history
    baseline_sample_seconds: float = field(default_factory=lambda: _env_float("BASELINE_SAMPLE_SECONDS", 0.2))
    #: minimum seconds of history before the baseline is trusted
    baseline_min_seconds: float = field(default_factory=lambda: _env_float("BASELINE_MIN_SECONDS", 1.5))
    #: EMA smoothing factor for per-frame features (higher = snappier, noisier).
    ema_alpha: float = field(default_factory=lambda: _env_float("EMA_ALPHA", 0.35))
    #: normalise geometric features by inter-ocular distance so risk is
    #: invariant to camera distance / face scale.
    #: a temporal window is only *decidable* when its drowsy share is >= this or
    #: <= 1-this; windows straddling an alert->drowsy transition have no ground truth.
    label_clear_fraction: float = field(default_factory=lambda: _env_float("LABEL_CLEAR_FRACTION", 0.6))
    normalise_by_ipd: bool = field(default_factory=lambda: _env_str("NORMALISE_IPD", "1") == "1")
    clahe_preprocess: bool = field(default_factory=lambda: _env_str("CLAHE_PREPROCESS", "1") == "1")
    #: canonical head-pose estimator used for the model vector. "geometric" needs
    #: no camera intrinsics, so synthetic and real rows land on the same scale and
    #: the feature contract never changes with resolution. "solvepnp"/"auto" use
    #: the 6-point PnP solver (more accurate, intrinsics approximated from size).
    pose_method: str = field(default_factory=lambda: _env_str("POSE_METHOD", "geometric").lower())
    max_faces: int = field(default_factory=lambda: _env_int("MAX_FACES", 3))
    min_detection_confidence: float = field(
        default_factory=lambda: _env_float("MIN_DETECTION_CONFIDENCE", 0.5)
    )
    refine_landmarks: bool = field(default_factory=lambda: _env_str("REFINE_LANDMARKS", "1") == "1")

    # -- classifier / risk bands ------------------------------------------- #
    model_path: Path = Path(_env_str("DETECTOR_MODEL_PATH", str(MODELS_DIR / "fatigue_lgbm.pkl")))
    scaler_path: Path = Path(_env_str("SCALER_MODEL_PATH", str(MODELS_DIR / "scaler.pkl")))
    metrics_path: Path = Path(_env_str("METRICS_PATH", str(MODELS_DIR / "metrics_summary.json")))
    risk_band_low: float = field(default_factory=lambda: _env_float("RISK_BAND_LOW", 0.34))
    risk_band_high: float = field(default_factory=lambda: _env_float("RISK_BAND_HIGH", 0.67))
    #: risk_score must stay >= this to count toward a fatigue episode.
    episode_score_threshold: float = field(default_factory=lambda: _env_float("EPISODE_SCORE_THRESHOLD", 0.67))
    #: how long (s) the score must stay high before an event is emitted.
    sustained_high_seconds: float = field(default_factory=lambda: _env_float("SUSTAINED_HIGH_SECONDS", 3.0))
    #: minimum seconds between two emitted events for the same session.
    event_cooldown_seconds: float = field(default_factory=lambda: _env_float("EVENT_COOLDOWN_SECONDS", 20.0))
    #: frames with no detected face before the session is marked "face_lost".
    face_lost_timeout: float = field(default_factory=lambda: _env_float("FACE_LOST_TIMEOUT", 2.0))

    # -- storage ------------------------------------------------------------ #
    mongo_uri: str = field(default_factory=lambda: _env_str("MONGO_URI"))
    mongo_db: str = field(default_factory=lambda: _env_str("MONGO_DB", "aura"))
    mongo_collection: str = field(default_factory=lambda: _env_str("MONGO_COLLECTION", "fatigue_events"))
    db_backend: str = field(default_factory=lambda: _env_str("DB_BACKEND", "auto").lower())
    sqlite_path: Path = Path(_env_str("SQLITE_PATH", str(DATA_DIR / "events.db")))

    # -- API ---------------------------------------------------------------- #
    api_host: str = field(default_factory=lambda: _env_str("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _env_int("API_PORT", 8000))
    api_url: str = field(default_factory=lambda: _env_str("API_URL", "http://localhost:8000"))
    cors_allow_origins: str = field(default_factory=lambda: _env_str("CORS_ALLOW_ORIGINS", "*"))
    max_upload_bytes: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 64) * 1024 * 1024)
    max_stream_frames: int = field(default_factory=lambda: _env_int("MAX_STREAM_FRAMES", 4000))
    alert_webhook_url: str = field(default_factory=lambda: _env_str("ALERT_WEBHOOK_URL"))

    # -- bandit ------------------------------------------------------------- #
    linucb_n_actions: int = 8
    linucb_d: int = 8  # context dimensionality (see recommendations.CONTEXT_FEATURES)
    linucb_alpha: float = field(default_factory=lambda: _env_float("LINUCB_ALPHA", 1.0))
    bandit_state_path: Path = Path(_env_str("BANDIT_STATE_PATH", str(MODELS_DIR / "linucb_state.json")))
    bandit_rounds: int = field(default_factory=lambda: _env_int("BANDIT_ROUNDS", 3000))

    # -- misc --------------------------------------------------------------- #
    log_level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO").upper())
    seed: int = field(default_factory=lambda: _env_int("RANDOM_SEED", 42))
    default_session_id: str = field(default_factory=lambda: _env_str("SESSION_ID", "default"))

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable snapshot (used by ``GET /health``)."""
        return {
            "ear_closed_threshold": self.ear_closed_threshold,
            "ear_open_threshold": self.ear_open_threshold,
            "window_seconds": self.window_seconds,
            "risk_band_low": self.risk_band_low,
            "risk_band_high": self.risk_band_high,
            "sustained_high_seconds": self.sustained_high_seconds,
            "db_backend": self.db_backend,
            "model_path": str(self.model_path),
            "model_exists": self.model_path.exists(),
        }


SETTINGS = Settings()

_FEATURE_NAMES = (
    "ear",
    "ear_min",
    "blink_rate",
    "perclos",
    "pitch",
    "yaw",
    "mar",
    "roll",
)


@dataclass(frozen=True)
class FeatureSpec:
    """Ordered, named model inputs — the single source of truth for feature order."""

    names: tuple[str, ...] = _FEATURE_NAMES

    @property
    def n_features(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def to_dict(self, values: Any) -> dict[str, float]:
        arr = list(values)
        if len(arr) != self.n_features:
            raise ValueError(f"expected {self.n_features} values, got {len(arr)}")
        return {n: round(float(v), 6) for n, v in zip(self.names, arr)}


FEATURES = FeatureSpec()


def get_logger(name: str = "aura") -> logging.Logger:
    """Return a module logger configured once with a stable format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, SETTINGS.log_level, logging.INFO))
        logger.propagate = False
    return logger


__all__ = [
    "SETTINGS",
    "FEATURES",
    "FeatureSpec",
    "Settings",
    "get_logger",
    "PROJECT_ROOT",
    "LEFT_EYE",
    "RIGHT_EYE",
    "MOUTH",
    "LEFT_MOUTH_CORNER",
    "RIGHT_MOUTH_CORNER",
    "UPPER_LIP_MID",
    "LOWER_LIP_MID",
    "LEFT_IRIS",
    "RIGHT_IRIS",
    "N_LANDMARKS",
    "N_LANDMARKS_REFINED",
    "PnP_OBJECT_POINTS",
    "PNP_IMAGE_INDICES",
]
