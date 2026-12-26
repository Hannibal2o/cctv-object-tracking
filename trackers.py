"""Independent OpenCV CSRT and KCF object trackers (Apache License 2.0)."""

from typing import Optional, Tuple
import cv2
import numpy as np

BBox = Tuple[int, int, int, int]


def validate_bbox(
    bbox: Tuple[float, float, float, float],
    frame_shape: Tuple[int, ...],
    min_size: int = 4,
) -> Optional[BBox]:
    """Clamp and validate a (x, y, w, h) bounding box against frame bounds."""
    if bbox is None or len(bbox) != 4:
        return None

    height, width = frame_shape[:2]
    x, y, w, h = bbox

    if not all(np.isfinite(v) for v in (x, y, w, h)):
        return None

    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(width, int(round(x + w)))
    y2 = min(height, int(round(y + h)))

    clamped_w = x2 - x1
    clamped_h = y2 - y1

    if clamped_w < min_size or clamped_h < min_size:
        return None

    return (x1, y1, clamped_w, clamped_h)


def _create_csrt():
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    raise RuntimeError(
        "OpenCV CSRT tracker is unavailable. Install opencv-contrib-python."
    )


def _create_kcf():
    if hasattr(cv2, "TrackerKCF_create"):
        return cv2.TrackerKCF_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerKCF_create"):
        return cv2.legacy.TrackerKCF_create()
    raise RuntimeError(
        "OpenCV KCF tracker is unavailable. Install opencv-contrib-python."
    )


class CSRTTracker:
    """Wrapper around OpenCV's Discriminative Correlation Filter with Channel and Spatial Reliability (CSRT)."""

    name = "CSRT"

    def __init__(self) -> None:
        self._tracker = None
        self._initialized = False

    @property
    def confidence(self) -> Optional[float]:
        # OpenCV's TrackerCSRT Python API does not expose a confidence score.
        return None

    def init(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> bool:
        valid = validate_bbox(bbox, frame.shape)
        if valid is None:
            self._tracker = None
            self._initialized = False
            return False

        try:
            tracker = _create_csrt()
            ok = tracker.init(frame, valid)
            # OpenCV 4.x Python bindings may return None on success for init().
            self._initialized = True if ok is None else bool(ok)
            self._tracker = tracker if self._initialized else None
            return self._initialized
        except Exception:
            self._tracker = None
            self._initialized = False
            return False

    def update(self, frame: np.ndarray) -> Tuple[bool, Optional[BBox]]:
        if not self._initialized or self._tracker is None:
            return False, None

        try:
            ok, bbox = self._tracker.update(frame)
            if not ok:
                return False, None
            valid = validate_bbox(bbox, frame.shape, min_size=2)
            if valid is None:
                return False, None
            return True, valid
        except Exception:
            return False, None

    def reset(self) -> None:
        self._tracker = None
        self._initialized = False


class KCFTracker:
    """Wrapper around OpenCV's Kernelized Correlation Filters (KCF) tracker."""

    name = "KCF"

    def __init__(self) -> None:
        self._tracker = None
        self._initialized = False

    @property
    def confidence(self) -> Optional[float]:
        # OpenCV's TrackerKCF Python API does not expose a confidence score.
        return None

    def init(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> bool:
        valid = validate_bbox(bbox, frame.shape)
        if valid is None:
            self._tracker = None
            self._initialized = False
            return False

        try:
            tracker = _create_kcf()
            ok = tracker.init(frame, valid)
            # OpenCV 4.x Python bindings may return None on success for init().
            self._initialized = True if ok is None else bool(ok)
            self._tracker = tracker if self._initialized else None
            return self._initialized
        except Exception:
            self._tracker = None
            self._initialized = False
            return False

    def update(self, frame: np.ndarray) -> Tuple[bool, Optional[BBox]]:
        if not self._initialized or self._tracker is None:
            return False, None

        try:
            ok, bbox = self._tracker.update(frame)
            if not ok:
                return False, None
            valid = validate_bbox(bbox, frame.shape, min_size=2)
            if valid is None:
                return False, None
            return True, valid
        except Exception:
            return False, None

    def reset(self) -> None:
        self._tracker = None
        self._initialized = False


def create_tracker(tracker_type: str):
    """Instantiate an independent tracker by name ('csrt' or 'kcf')."""
    key = tracker_type.strip().lower()
    if key == "csrt":
        return CSRTTracker()
    if key == "kcf":
        return KCFTracker()
    raise ValueError(f"Unsupported tracker '{tracker_type}'. Choose 'csrt' or 'kcf'.")
