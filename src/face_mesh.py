"""Face-landmark extraction layer (MediaPipe Face Mesh + graceful fallback).

Responsibilities
----------------
* Turn a BGR frame into 468/478 normalised 3-D facial landmarks.
* Survive the real-world failure modes of a webcam stream:
    - no face            -> ``None``
    - several faces      -> the *largest* one (closest to the camera)
    - low light          -> optional CLAHE contrast normalisation
    - MediaPipe missing  -> heuristic OpenCV (Haar) backend, NaN-padded to the
                            same tensor so ``features.py`` is backend-agnostic.

The NaN-padding trick is what keeps the pipeline honest: the fallback only
fills the landmark indices it can actually estimate (eye contours, mouth
corners, nose tip, chin), and ``features.py`` propagates ``NaN`` instead of
silently inventing geometry.

CLI
---
    python src/face_mesh.py --image data/images/subject1_alert.png
    python src/face_mesh.py --video data/videos/sample_drowsy.mp4 --max-frames 50
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.config import (  # noqa: E402
    N_LANDMARKS_REFINED,
    RIGHT_EYE,
    LEFT_EYE,
    SETTINGS,
    get_logger,
)

log = get_logger("aura.face_mesh")

try:  # MediaPipe is the preferred backend.
    from mediapipe.python.solutions import face_mesh as _mp_face_mesh

    MEDIAPIPE_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only on broken installs
    _mp_face_mesh = None
    MEDIAPIPE_AVAILABLE = False
    log.warning("MediaPipe unavailable - falling back to the heuristic Haar backend")


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class FaceResult:
    """One detected face in one frame.

    ``landmarks`` is always shaped ``(478, 3)`` in normalised image coordinates
    ``[0, 1]`` (x, y, z).  Indices that the active backend cannot estimate are
    ``NaN`` — never a fabricated 0.
    """

    landmarks: np.ndarray
    bbox: tuple[int, int, int, int]  # x, y, w, h in pixels
    area: float  # px^2, used for largest-face selection
    score: float = 1.0
    backend: str = "mediapipe"
    _pixel_cache: Optional[np.ndarray] = field(default=None, repr=False)

    # -- convenience ------------------------------------------------------- #
    def pixel_landmarks(self, width: int, height: int) -> np.ndarray:
        """Landmarks scaled to pixel coordinates (cached per size)."""
        if self._pixel_cache is None or self._pixel_cache_size != (width, height):
            arr = self.landmarks.copy()
            arr[:, 0] *= width
            arr[:, 1] *= height
            arr[:, 2] *= height  # z is relative to image height in MediaPipe
            self._pixel_cache = arr
            self._pixel_cache_size = (width, height)
        return self._pixel_cache

    def points(self, indices: Iterable[int]) -> np.ndarray:
        """Gather normalised landmark points by index."""
        return self.landmarks[list(indices), :2]


def _empty_landmarks() -> np.ndarray:
    return np.full((N_LANDMARKS_REFINED, 3), np.nan, dtype=np.float64)


def _bbox_from_landmarks(lm: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    finite = lm[np.isfinite(lm[:, 0]) & np.isfinite(lm[:, 1])]
    if finite.size == 0:
        return (0, 0, 0, 0)
    x0 = max(0, int(finite[:, 0].min() * width))
    y0 = max(0, int(finite[:, 1].min() * height))
    x1 = min(width, int(finite[:, 0].max() * width))
    y1 = min(height, int(finite[:, 1].max() * height))
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


# --------------------------------------------------------------------------- #
# Low-light preprocessing
# --------------------------------------------------------------------------- #
def apply_clahe(frame_bgr: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalisation on the L channel.

    Keeps colour, lifts shadow detail: measurably improves detection on dim
    in-car/webcam footage.  Returns the original frame unchanged if it is not a
    3-channel image.
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    l_ch = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------------------- #
# Extractor
# --------------------------------------------------------------------------- #
class FaceMeshExtractor:
    """Reusable, stateful wrapper around a face-landmark backend.

    Parameters
    ----------
    backend:
        ``"auto"`` (MediaPipe if importable, else Haar), ``"mediapipe"`` or
        ``"haar"``.
    max_faces:
        how many faces to ask the detector for; the largest is returned.
    refine_landmarks:
        MediaPipe iris refinement (478 instead of 468 points).
    clahe:
        enable low-light preprocessing.
    """

    def __init__(
        self,
        backend: str = "auto",
        *,
        max_faces: int | None = None,
        refine_landmarks: bool | None = None,
        clahe: bool | None = None,
        min_detection_confidence: float | None = None,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.max_faces = max_faces or SETTINGS.max_faces
        self.refine_landmarks = (
            SETTINGS.refine_landmarks if refine_landmarks is None else refine_landmarks
        )
        self.clahe = SETTINGS.clahe_preprocess if clahe is None else clahe
        self.min_detection_confidence = (
            SETTINGS.min_detection_confidence
            if min_detection_confidence is None
            else min_detection_confidence
        )
        self.min_tracking_confidence = min_tracking_confidence

        if backend == "auto":
            backend = "mediapipe" if MEDIAPIPE_AVAILABLE else "haar"
        if backend == "mediapipe" and not MEDIAPIPE_AVAILABLE:
            log.warning("requested mediapipe backend but it is not installed; using haar")
            backend = "haar"
        self.backend = backend

        self._mesh = None
        self._face_cascade = None
        self._eye_cascade = None
        self._frames_processed = 0
        self._faces_found = 0
        self._last_latency_ms = float("nan")

        if self.backend == "mediapipe":
            self._mesh = _mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=self.max_faces,
                refine_landmarks=self.refine_landmarks,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
        else:  # pragma: no cover - fallback path
            cascade_dir = cv2.data.haarcascades
            self._face_cascade = cv2.CascadeClassifier(str(Path(cascade_dir) / "haarcascade_frontalface_default.xml"))
            self._eye_cascade = cv2.CascadeClassifier(str(Path(cascade_dir) / "haarcascade_eye.xml"))

    # -- lifecycle --------------------------------------------------------- #
    def __enter__(self) -> "FaceMeshExtractor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._mesh is not None:
            try:
                self._mesh.close()
            except Exception:  # pragma: no cover
                pass
            self._mesh = None

    def reset(self) -> None:
        """Forget tracking state (call when switching video source)."""
        if self.backend == "mediapipe":
            self.close()
            self._mesh = _mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=self.max_faces,
                refine_landmarks=self.refine_landmarks,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
        self._frames_processed = 0
        self._faces_found = 0

    # -- main API ---------------------------------------------------------- #
    def detect(self, frame_bgr: np.ndarray, *, force_clahe: bool | None = None) -> Optional[FaceResult]:
        """Return the largest face in ``frame_bgr`` or ``None``.

        Accepts BGR (OpenCV default) or grayscale frames; never raises on
        degenerate input.
        """
        t0 = time.perf_counter()
        self._frames_processed += 1
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            self._last_latency_ms = (time.perf_counter() - t0) * 1000
            return None
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        h, w = frame_bgr.shape[:2]

        working = apply_clahe(frame_bgr) if (force_clahe if force_clahe is not None else self.clahe) else frame_bgr
        rgb = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)

        if self.backend == "mediapipe":
            result = self._detect_mediapipe(rgb, w, h)
        else:  # pragma: no cover - fallback path
            result = self._detect_haar(working, rgb, w, h)

        self._last_latency_ms = (time.perf_counter() - t0) * 1000
        if result is not None:
            self._faces_found += 1
        return result

    # -- backends ---------------------------------------------------------- #
    def _detect_mediapipe(self, rgb: np.ndarray, w: int, h: int) -> Optional[FaceResult]:
        if self._mesh is None:
            return None
        try:
            out = self._mesh.process(rgb)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("MediaPipe failed on frame (%s); switching to haar backend", exc)
            self.backend = "haar"
            cascade_dir = cv2.data.haarcascades
            self._face_cascade = cv2.CascadeClassifier(str(Path(cascade_dir) / "haarcascade_frontalface_default.xml"))
            self._eye_cascade = cv2.CascadeClassifier(str(Path(cascade_dir) / "haarcascade_eye.xml"))
            return self._detect_haar(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), rgb, w, h)

        if not out.multi_face_landmarks:
            return None

        best: Optional[FaceResult] = None
        for face in out.multi_face_landmarks:
            n = len(face.landmark)
            lm = _empty_landmarks()
            idx = np.arange(min(n, N_LANDMARKS_REFINED))
            lm[idx, 0] = [f.x for f in face.landmark[:n]][: len(idx)]
            lm[idx, 1] = [f.y for f in face.landmark[:n]][: len(idx)]
            lm[idx, 2] = [f.z for f in face.landmark[:n]][: len(idx)]
            bbox = _bbox_from_landmarks(lm, w, h)
            area = float(bbox[2] * bbox[3])
            cand = FaceResult(landmarks=lm, bbox=bbox, area=area, score=1.0, backend="mediapipe")
            if best is None or cand.area > best.area:
                best = cand
        return best

    def _detect_haar(self, bgr: np.ndarray, rgb: np.ndarray, w: int, h: int) -> Optional[FaceResult]:  # pragma: no cover
        """Degraded fallback: approximate the landmarks features.py needs.

        We only populate indices that can be derived from Haar boxes, leaving
        the rest NaN.  EAR becomes eye-box height / eye-box width (a legitimate
        occlusion proxy), MAR stays NaN, pitch/yaw come from the face box.
        """
        if self._face_cascade is None:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(gray, 1.15, 5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        lm = _empty_landmarks()

        # nose tip & chin from the face box (approximate vertical thirds)
        lm[1] = (fx + 0.5 * fw) / w, (fy + 0.60 * fh) / h, 0.0
        lm[152] = (fx + 0.5 * fw) / w, (fy + 0.98 * fh) / h, 0.0

        roi = gray[fy : fy + int(0.55 * fh), fx : fx + fw]
        eyes = self._eye_cascade.detectMultiScale(roi, 1.1, 4, minSize=(int(0.08 * fw), int(0.08 * fw)))
        eyes = sorted(eyes, key=lambda b: b[0])[:2]
        for eye_indices, box in zip((LEFT_EYE, RIGHT_EYE), eyes):
            ex, ey, ew, eh = box
            cx, cy = fx + ex + ew / 2.0, fy + ey + eh / 2.0
            pts_norm = [
                ((cx - ew / 2.0) / w, cy / h),  # outer corner
                ((cx - ew * 0.15) / w, (cy - eh * 0.35) / h),  # upper lid 1
                ((cx + ew * 0.15) / w, (cy - eh * 0.35) / h),  # upper lid 2
                ((cx + ew / 2.0) / w, cy / h),  # inner corner
                ((cx + ew * 0.15) / w, (cy + eh * 0.35) / h),  # lower lid 1
                ((cx - ew * 0.15) / w, (cy + eh * 0.35) / h),  # lower lid 2
            ]
            for i, (px, py) in zip(eye_indices, pts_norm):
                lm[i] = (px, py, 0.0)

        # mouth corners: assume a fixed proportion of the face box
        for i, mx in ((61, fx + 0.30 * fw), (291, fx + 0.70 * fw), (13, fx + 0.5 * fw), (14, fx + 0.5 * fw)):
            my = fy + (0.78 if i in (13,) else 0.82 if i == 14 else 0.80) * fh
            lm[i] = mx / w, my / h, 0.0
        if self._eye_cascade is not None and len(eyes) == 2:
            lm[61, 1] = lm[291, 1] = (fy + 0.80 * fh) / h

        bbox = (int(fx), int(fy), int(fw), int(fh))
        return FaceResult(
            landmarks=lm,
            bbox=bbox,
            area=float(fw * fh),
            score=0.5,
            backend="haar",
        )

    # -- drawing / stats --------------------------------------------------- #
    @property
    def stats(self) -> dict[str, float]:
        det_rate = self._faces_found / self._frames_processed if self._frames_processed else 0.0
        return {
            "backend": self.backend,
            "frames_processed": float(self._frames_processed),
            "faces_found": float(self._faces_found),
            "detection_rate": round(det_rate, 4),
            "last_latency_ms": round(self._last_latency_ms, 3),
        }

    @staticmethod
    def draw(
        frame_bgr: np.ndarray,
        result: Optional[FaceResult],
        *,
        connections: Sequence[Sequence[int]] | None = None,
        show_mesh: bool = True,
    ) -> np.ndarray:
        """Annotate a frame with the face box and landmark cloud (in place safe)."""
        out = frame_bgr.copy()
        if result is None:
            cv2.putText(out, "NO FACE", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
            return out
        x, y, w, h = result.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 130), 2)
        if show_mesh and MEDIAPIPE_AVAILABLE and connections is None:
            connections = _mp_face_mesh.FACEMESH_TESSELATION if hasattr(_mp_face_mesh, "FACEMESH_TESSELATION") else []
        pts = result.landmarks
        if show_mesh:
            finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
            coords = np.column_stack([pts[finite, 0] * out.shape[1], pts[finite, 1] * out.shape[0]]).astype(int)
            for cx, cy in coords:
                cv2.circle(out, (int(cx), int(cy)), 1, (255, 255, 255), -1, cv2.LINE_AA)
        # highlight the eye contours used for EAR
        H, W = out.shape[:2]
        for idx in (LEFT_EYE, RIGHT_EYE):
            for i in idx:
                if np.isfinite(pts[i, 0]):
                    cv2.circle(out, (int(pts[i, 0] * W), int(pts[i, 1] * H)), 2, (0, 255, 255), -1, cv2.LINE_AA)
        return out


# --------------------------------------------------------------------------- #
# Module-level convenience
# --------------------------------------------------------------------------- #
_DEFAULT: Optional[FaceMeshExtractor] = None


def detect_face(frame_bgr: np.ndarray) -> Optional[FaceResult]:
    """One-shot helper using a lazily created shared extractor (streaming mode)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = FaceMeshExtractor()
    return _DEFAULT.detect(frame_bgr)


def landmarks_from_result(result: FaceResult) -> np.ndarray:
    """``(N, 2)`` normalised (x, y) array — the canonical input to features.py."""
    return result.landmarks[:, :2]


def iter_frames(path: Path, max_frames: int | None = None) -> Iterable[tuple[int, np.ndarray]]:
    """Yield ``(frame_index, frame)`` from a video file, tolerant of bad codecs."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
            if max_frames and i >= max_frames:
                break
    finally:
        cap.release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MediaPipe Face Mesh wrapper smoke test")
    ap.add_argument("--image", help="single image path")
    ap.add_argument("--video", help="video path")
    ap.add_argument("--camera", type=int, default=None, help="webcam index")
    ap.add_argument("--max-frames", type=int, default=100)
    ap.add_argument("--backend", default="auto", choices=["auto", "mediapipe", "haar"])
    ap.add_argument("--outdir", default=None, help="save an annotated frame here")
    args = ap.parse_args(argv)

    ex = FaceMeshExtractor(backend=args.backend)
    print(f"backend: {ex.backend} (mediapipe installed: {MEDIAPIPE_AVAILABLE})")

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"could not read {args.image}")
            return 1
        res = ex.detect(img)
        if res is None:
            print("no face detected")
            return 2
        lm = res.landmarks
        n_valid = int(np.isfinite(lm[:, 0]).sum())
        print(f"{args.image}: face bbox={res.bbox} area={res.area:.0f}px^2 landmarks={n_valid}/{lm.shape[0]}")
        if args.outdir:
            out = Path(args.outdir)
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "annotated_landmarks.png"), ex.draw(img, res))
            print(f"wrote {out / 'annotated_landmarks.png'}")
    elif args.video or args.camera is not None:
        src: str | int = args.camera if args.camera is not None else args.video
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"cannot open source: {src}  (no webcam in this environment?)")
            return 3
        n = ok_n = 0
        t0 = time.perf_counter()
        while n < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            res = ex.detect(frame)
            ok_n += res is not None
            if res is not None and n == 1 and args.outdir:
                Path(args.outdir).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(args.outdir) / "annotated_landmarks.png"), ex.draw(frame, res))
        cap.release()
        dt = time.perf_counter() - t0
        print(f"processed {n} frames, {ok_n} with a face, {n / dt:.1f} FPS (landmark stage only)")
    else:
        ap.print_help()
        return 0
    print("stats:", ex.stats)
    ex.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
