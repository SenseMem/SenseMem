"""Local YuNet detection and SFace identity exemplars through OpenCV."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from importlib import import_module
from itertools import islice
from numbers import Real
from pathlib import Path
from threading import RLock
from typing import Protocol, cast

from sensemem._telemetry import mark_model_requests, record_unmetered_model_usage
from sensemem._validation import positive_int, unit_interval
from sensemem.content import AssetRef
from sensemem.exceptions import ModelError, ValidationError
from sensemem.perception import FaceAnalysis, FaceEmbedding
from sensemem.types import Modality


class _Image(Protocol):
    shape: tuple[int, ...]


class _Matrix(Protocol):
    def __iter__(self) -> Iterator[object]: ...

    def reshape(self, *shape: int) -> _Matrix: ...

    def tolist(self) -> object: ...


class _FaceDetector(Protocol):
    def setInputSize(self, size: tuple[int, int]) -> None: ...

    def detect(self, image: _Image) -> tuple[object, _Matrix | None]: ...


class _FaceRecognizer(Protocol):
    def alignCrop(self, image: _Image, face: object) -> _Image: ...

    def feature(self, image: _Image) -> _Matrix: ...


class _Capture(Protocol):
    def isOpened(self) -> bool: ...

    def get(self, property_id: int) -> float: ...

    def set(self, property_id: int, value: float) -> bool: ...

    def read(self) -> tuple[bool, _Image | None]: ...

    def release(self) -> None: ...


class _Factory(Protocol):
    def create(self, *args: object) -> object: ...


class _OpenCV(Protocol):
    FaceDetectorYN: _Factory
    FaceRecognizerSF: _Factory
    CAP_PROP_FPS: int
    CAP_PROP_FRAME_COUNT: int
    CAP_PROP_POS_MSEC: int

    def imread(self, path: str) -> _Image | None: ...

    def VideoCapture(self, path: str) -> _Capture: ...


class OpenCVFaceAnalyzer:
    """Extract normalized face exemplars locally with explicit YuNet and SFace weights."""

    def __init__(
        self,
        detector_model: str | Path,
        recognizer_model: str | Path,
        *,
        score_threshold: float = 0.9,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        frame_interval_ms: int = 1000,
        max_video_frames: int = 300,
    ) -> None:
        self._detector_model = _model_path(detector_model, "detector_model")
        self._recognizer_model = _model_path(recognizer_model, "recognizer_model")
        self._score_threshold = unit_interval(score_threshold, "score_threshold")
        self._nms_threshold = unit_interval(nms_threshold, "nms_threshold")
        self._top_k = positive_int(top_k, "top_k")
        self._frame_interval_ms = positive_int(frame_interval_ms, "frame_interval_ms")
        self._max_video_frames = positive_int(max_video_frames, "max_video_frames")
        detector_digest = _file_digest(self._detector_model)
        recognizer_digest = _file_digest(self._recognizer_model)
        self._model = f"opencv-sface:{recognizer_digest[:16]}"
        self._space = f"opencv-sface-v1:{recognizer_digest[:16]}"
        analysis = json.dumps(
            {
                "detector": detector_digest,
                "frame_interval_ms": self._frame_interval_ms,
                "max_video_frames": self._max_video_frames,
                "nms_threshold": self._nms_threshold,
                "score_threshold": self._score_threshold,
                "top_k": self._top_k,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        self._analysis_space = (
            f"opencv-yunet-sface-v1:{hashlib.sha256(analysis.encode()).hexdigest()[:16]}"
        )
        self._cv: _OpenCV | None = None
        self._detector: _FaceDetector | None = None
        self._recognizer: _FaceRecognizer | None = None
        # OpenCV DNN objects mutate input shape and are not documented as thread-safe.
        self._lock = RLock()
        self._closed = False

    @property
    def face_capabilities(self) -> frozenset[Modality]:
        return frozenset({Modality.IMAGE, Modality.VIDEO})

    @property
    def face_model(self) -> str:
        return self._model

    @property
    def face_space(self) -> str:
        return self._space

    @property
    def face_analysis_space(self) -> str:
        return self._analysis_space

    def analyze(self, assets: Sequence[AssetRef]) -> tuple[FaceAnalysis, ...]:
        if isinstance(assets, (str, bytes)):
            raise ValidationError("assets must contain resolved image or video AssetRef values")
        batch = tuple(assets)
        if any(
            not isinstance(asset, AssetRef)
            or not asset.is_resolved
            or asset.modality not in self.face_capabilities
            for asset in batch
        ):
            raise ValidationError("assets must contain resolved image or video AssetRef values")
        if not batch:
            mark_model_requests(0, token_usage_expected=0)
            return ()
        mark_model_requests(len(batch), token_usage_expected=0)
        with self._lock:
            if self._closed:
                raise ModelError("face backend is closed")
            cv, detector, recognizer = self._load()
            analyses = tuple(
                self._analyze_asset(cv, detector, recognizer, asset) for asset in batch
            )
        record_unmetered_model_usage(request_count=len(batch))
        return analyses

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._detector = None
            self._recognizer = None
            self._cv = None

    def _load(self) -> tuple[_OpenCV, _FaceDetector, _FaceRecognizer]:
        if self._cv is not None and self._detector is not None and self._recognizer is not None:
            return self._cv, self._detector, self._recognizer
        try:
            cv = cast(_OpenCV, import_module("cv2"))
            detector = cast(
                _FaceDetector,
                cv.FaceDetectorYN.create(
                    str(self._detector_model),
                    "",
                    (320, 320),
                    self._score_threshold,
                    self._nms_threshold,
                    self._top_k,
                ),
            )
            recognizer = cast(
                _FaceRecognizer,
                cv.FaceRecognizerSF.create(str(self._recognizer_model), ""),
            )
        except ImportError:
            raise ModelError(
                "OpenCV is unavailable; install SenseMem with the face extra"
            ) from None
        except Exception:
            raise ModelError("failed to load the OpenCV face recipe") from None
        self._cv, self._detector, self._recognizer = cv, detector, recognizer
        return cv, detector, recognizer

    def _analyze_asset(
        self,
        cv: _OpenCV,
        detector: _FaceDetector,
        recognizer: _FaceRecognizer,
        asset: AssetRef,
    ) -> FaceAnalysis:
        faces: list[FaceEmbedding] = []
        tracks: list[_TrackState] = []
        next_track_index = 0
        is_video = asset.modality is Modality.VIDEO
        try:
            frames = list(self._frames(cv, asset))
        except ModelError:
            raise
        except Exception:
            raise ModelError("OpenCV face analysis failed") from None
        for observed_at_ms, image in frames:
            detections = _detect_frame_faces(detector, recognizer, image)
            if not detections:
                continue
            assignments = _match_tracks(tracks, detections)
            for det_index, det in enumerate(detections):
                matched_track = assignments.get(det_index)
                if matched_track is None:
                    track_id = f"track_{next_track_index}"
                    next_track_index += 1
                    tracks.append(
                        _TrackState(
                            track_id=track_id,
                            box=det.box,
                            vector=det.vector,
                            landmarks=det.landmarks,
                            crop_grid=det.crop_grid,
                        )
                    )
                    mouth_activity: float | None = 0.0 if is_video else None
                else:
                    track_id = matched_track.track_id
                    mouth_activity = (
                        _compute_mouth_activity(
                            prev_landmarks=matched_track.landmarks,
                            curr_landmarks=det.landmarks,
                            prev_crop=matched_track.crop_grid,
                            curr_crop=det.crop_grid,
                        )
                        if is_video
                        else None
                    )
                    matched_track.box = det.box
                    matched_track.vector = det.vector
                    matched_track.landmarks = det.landmarks
                    matched_track.crop_grid = det.crop_grid
                faces.append(
                    FaceEmbedding(
                        face_label=track_id,
                        values=det.vector,
                        bounding_box=det.box,
                        observed_at_ms=observed_at_ms,
                        track_id=track_id,
                        mouth_activity=mouth_activity,
                    )
                )
        return FaceAnalysis(tuple(faces))

    def _frames(self, cv: _OpenCV, asset: AssetRef) -> Iterator[tuple[int | None, _Image]]:
        path = cast(Path, asset.path)
        if asset.modality is Modality.IMAGE:
            image = cv.imread(str(path))
            if image is None:
                raise ModelError("OpenCV could not decode the image")
            yield None, image
            return
        capture = cv.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ModelError("OpenCV could not open the video")
            fps = capture.get(cv.CAP_PROP_FPS)
            frame_count = capture.get(cv.CAP_PROP_FRAME_COUNT)
            if (
                not math.isfinite(fps)
                or not math.isfinite(frame_count)
                or fps <= 0
                or frame_count <= 0
            ):
                raise ModelError("OpenCV returned invalid video timing")
            duration_ms = max(0, round((frame_count - 1) * 1000 / fps))
            sample_count = min(
                self._max_video_frames,
                duration_ms // self._frame_interval_ms + 1,
            )
            times: tuple[int, ...]
            if sample_count == 1:
                times = (0,)
            else:
                times = tuple(
                    round(index * duration_ms / (sample_count - 1)) for index in range(sample_count)
                )
            decoded = False
            for observed_at_ms in times:
                capture.set(cv.CAP_PROP_POS_MSEC, float(observed_at_ms))
                ok, image = capture.read()
                if ok and image is not None:
                    decoded = True
                    yield observed_at_ms, image
            if not decoded:
                raise ModelError("OpenCV could not decode any sampled video frame")
        finally:
            capture.release()


def _model_path(value: str | Path, name: str) -> Path:
    try:
        path = Path(value).expanduser().resolve(strict=True)
    except (OSError, TypeError):
        raise ValidationError(f"{name} must be an existing model file") from None
    if not path.is_file():
        raise ValidationError(f"{name} must be an existing model file")
    return path


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        raise ValidationError("face model file could not be read") from None
    return digest.hexdigest()


def _image_size(image: _Image) -> tuple[int, int]:
    shape = image.shape
    if len(shape) < 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ModelError("OpenCV returned an invalid image")
    return int(shape[0]), int(shape[1])


def _feature_vector(value: _Matrix) -> tuple[float, ...]:
    flattened = value.reshape(-1).tolist()
    if not isinstance(flattened, list) or not flattened:
        raise ModelError("OpenCV returned an invalid face embedding")
    if any(isinstance(item, bool) or not isinstance(item, int | float) for item in flattened):
        raise ModelError("OpenCV returned an invalid face embedding")
    numbers = cast(list[int | float], flattened)
    vector = tuple(float(item) for item in numbers)
    magnitude = math.sqrt(math.fsum(item * item for item in vector))
    if not math.isfinite(magnitude) or magnitude == 0.0:
        raise ModelError("OpenCV returned an invalid face embedding")
    return tuple(item / magnitude for item in vector)


@dataclass(slots=True)
class _FrameDetection:
    box: tuple[float, float, float, float]
    vector: tuple[float, ...]
    landmarks: tuple[float, float, float, float] | None
    crop_grid: tuple[float, ...] | None


@dataclass(slots=True)
class _TrackState:
    track_id: str
    box: tuple[float, float, float, float]
    vector: tuple[float, ...]
    landmarks: tuple[float, float, float, float] | None
    crop_grid: tuple[float, ...] | None


def _bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def _match_tracks(
    tracks: Sequence[_TrackState],
    detections: Sequence[_FrameDetection],
) -> dict[int, _TrackState]:
    if not tracks or not detections:
        return {}
    scored: list[tuple[float, int, int]] = []
    for track_idx, track in enumerate(tracks):
        for det_idx, det in enumerate(detections):
            if len(track.vector) != len(det.vector):
                continue
            iou = _bbox_iou(track.box, det.box)
            cosine = math.fsum(a * b for a, b in zip(track.vector, det.vector, strict=True))
            if cosine < 0.20:
                continue
            if cosine < 0.35 and iou < 0.30:
                continue
            score = 0.40 * iou + 0.60 * max(0.0, cosine)
            scored.append((score, track_idx, det_idx))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_tracks: set[int] = set()
    used_dets: set[int] = set()
    assignments: dict[int, _TrackState] = {}
    for _score, track_idx, det_idx in scored:
        if track_idx in used_tracks or det_idx in used_dets:
            continue
        used_tracks.add(track_idx)
        used_dets.add(det_idx)
        assignments[det_idx] = tracks[track_idx]
    return assignments


def _detection_row(value: object) -> tuple[float, ...]:
    if not isinstance(value, Iterable):
        raise ModelError("OpenCV returned an invalid face detection")
    raw = tuple(islice(value, 15))
    if len(raw) < 4 or any(isinstance(item, bool) or not isinstance(item, Real) for item in raw):
        raise ModelError("OpenCV returned an invalid face detection")
    row = tuple(float(item) for item in cast(tuple[Real, ...], raw))
    if any(not math.isfinite(item) for item in row):
        raise ModelError("OpenCV returned an invalid face detection")
    return row


def _bounding_box_from_row(
    row: tuple[float, ...],
    *,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    left = min(float(width), max(0.0, row[0]))
    top = min(float(height), max(0.0, row[1]))
    right = min(float(width), max(left, row[0] + row[2]))
    bottom = min(float(height), max(top, row[1] + row[3]))
    if right <= left or bottom <= top:
        raise ModelError("OpenCV returned an empty face detection")
    return left / width, top / height, (right - left) / width, (bottom - top) / height


def _mouth_landmarks(row: tuple[float, ...]) -> tuple[float, float, float, float] | None:
    if len(row) < 14 or row[2] <= 0.0 or row[3] <= 0.0:
        return None
    bx, by, bw, bh = row[0], row[1], row[2], row[3]
    rx, ry, lx, ly = row[10], row[11], row[12], row[13]
    if rx == 0.0 and ry == 0.0 and lx == 0.0 and ly == 0.0:
        return None
    return (
        (rx - bx) / bw,
        (ry - by) / bh,
        (lx - bx) / bw,
        (ly - by) / bh,
    )


def _detect_frame_faces(
    detector: _FaceDetector,
    recognizer: _FaceRecognizer,
    image: _Image,
) -> list[_FrameDetection]:
    height, width = _image_size(image)
    try:
        detector.setInputSize((width, height))
        detected = detector.detect(image)[1]
    except ModelError:
        raise
    except Exception:
        raise ModelError("OpenCV face analysis failed") from None
    if detected is None:
        return []
    detections: list[_FrameDetection] = []
    for row in detected:
        try:
            aligned = recognizer.alignCrop(image, row)
            raw_feature = recognizer.feature(aligned)
        except ModelError:
            raise
        except Exception:
            raise ModelError("OpenCV face analysis failed") from None
        row_values = _detection_row(row)
        box = _bounding_box_from_row(row_values, width=width, height=height)
        values = _feature_vector(raw_feature)
        landmarks = _mouth_landmarks(row_values)
        crop_grid = _lower_third_luminance_grid(image, box, width=width, height=height)
        detections.append(_FrameDetection(box, values, landmarks, crop_grid))
    return detections


def _lower_third_luminance_grid(
    image: _Image,
    box: tuple[float, float, float, float],
    *,
    width: int,
    height: int,
) -> tuple[float, ...] | None:
    if not hasattr(image, "__getitem__"):
        return None
    nx, ny, nw, nh = box
    y0 = max(0, min(height - 1, round((ny + 0.65 * nh) * height)))
    y1 = max(y0 + 1, min(height, round((ny + nh) * height)))
    x0 = max(0, min(width - 1, round((nx + 0.20 * nw) * width)))
    x1 = max(x0 + 1, min(width, round((nx + 0.80 * nw) * width)))
    try:
        rows_slice = slice(y0, y1)
        cols_slice = slice(x0, x1)
        crop = image[rows_slice, cols_slice]
        crop_shape = getattr(crop, "shape", None)
        if not isinstance(crop_shape, tuple) or len(crop_shape) < 2:
            return None
        ch, cw = int(crop_shape[0]), int(crop_shape[1])
        if ch <= 0 or cw <= 0:
            return None
        grid_values: list[float] = []
        for gy in range(4):
            r0 = (gy * ch) // 4
            r1 = max(r0 + 1, ((gy + 1) * ch) // 4)
            for gx in range(4):
                c0 = (gx * cw) // 4
                c1 = max(c0 + 1, ((gx + 1) * cw) // 4)
                cell = crop[r0:r1, c0:c1]
                mean_fn = getattr(cell, "mean", None)
                if not callable(mean_fn):
                    return None
                val = float(mean_fn()) / 255.0
                if not math.isfinite(val):
                    return None
                grid_values.append(val)
        return tuple(grid_values)
    except (TypeError, IndexError, ValueError, AttributeError):
        return None


def _compute_mouth_activity(
    *,
    prev_landmarks: tuple[float, float, float, float] | None,
    curr_landmarks: tuple[float, float, float, float] | None,
    prev_crop: tuple[float, ...] | None,
    curr_crop: tuple[float, ...] | None,
) -> float:
    landmark_activity = 0.0
    if prev_landmarks is not None and curr_landmarks is not None:
        rms = math.sqrt(
            math.fsum((a - b) ** 2 for a, b in zip(curr_landmarks, prev_landmarks, strict=True))
            / 4.0
        )
        landmark_activity = min(1.0, rms * 8.0)
    crop_activity = 0.0
    if prev_crop is not None and curr_crop is not None and len(prev_crop) == len(curr_crop):
        mad = math.fsum(abs(a - b) for a, b in zip(curr_crop, prev_crop, strict=True)) / len(
            curr_crop
        )
        crop_activity = min(1.0, mad * 4.0)
    return min(1.0, max(0.0, round(max(landmark_activity, crop_activity), 6)))
