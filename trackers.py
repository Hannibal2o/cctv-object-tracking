"""Independent OpenCV CSRT, KCF, and Enhanced CSRT object trackers (Apache License 2.0)."""

import time
from typing import Optional, Tuple
import cv2
import numpy as np

from enhanced_tracking import (
    AppearanceConfidence,
    AppearanceValidator,
    EnhancedCSRTConfig,
    MotionKalmanFilter,
    TargetRecovery,
    TrackingState,
    TrackingStateMachine,
)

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


class EnhancedCSRTTracker:
    """CSRT extended with HSV appearance validation, Kalman prediction, and local recovery."""

    name = "CSRT-Enhanced"

    def __init__(self, config: Optional[EnhancedCSRTConfig] = None) -> None:
        self.config = config or EnhancedCSRTConfig()
        self._csrt = CSRTTracker()
        self._appearance = AppearanceValidator(self.config)
        self._kalman = MotionKalmanFilter(self.config)
        self._recovery = TargetRecovery(self.config, self._appearance)
        self._sm = TrackingStateMachine(self.config)
        self._last_time: Optional[float] = None
        self._last_similarity: Optional[float] = None
        self._last_pred_center: Optional[Tuple[float, float]] = None

    @property
    def confidence(self) -> Optional[float]:
        return self._last_similarity

    @property
    def state(self) -> TrackingState:
        return self._sm.state

    @property
    def predicted_center(self) -> Optional[Tuple[float, float]]:
        return self._last_pred_center

    def init(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> bool:
        valid = validate_bbox(bbox, frame.shape)
        if valid is None:
            self.reset()
            return False

        if not self._csrt.init(frame, valid):
            self.reset()
            return False

        if not self._appearance.set_reference(frame, valid):
            self.reset()
            return False

        cx = valid[0] + valid[2] / 2.0
        cy = valid[1] + valid[3] / 2.0
        self._kalman.init(cx, cy)
        self._sm.on_initialized(valid)
        self._last_time = time.perf_counter()
        self._last_similarity = 1.0
        self._last_pred_center = (cx, cy)
        return True

    def update(self, frame: np.ndarray, dt: Optional[float] = None) -> Tuple[bool, Optional[BBox]]:
        if self._sm.state in (TrackingState.IDLE, TrackingState.LOST):
            return False, None

        now = time.perf_counter()
        if dt is None:
            dt = (now - self._last_time) if self._last_time is not None else (1.0 / 30.0)
        self._last_time = now

        pred_center = self._kalman.predict(dt)
        self._last_pred_center = pred_center

        if self._sm.state == TrackingState.RECOVERING:
            return self._attempt_recovery(frame, pred_center)

        ok_csrt, new_bbox = self._csrt.update(frame)
        if ok_csrt and new_bbox is not None:
            sim, conf = self._appearance.score(frame, new_bbox, update_ema=True)
            self._last_similarity = sim
        else:
            sim, conf = 0.0, AppearanceConfidence.UNRELIABLE
            self._last_similarity = 0.0

        new_state = self._sm.on_csrt_update(ok_csrt, new_bbox, conf)

        if new_state in (TrackingState.TRACKING, TrackingState.UNCERTAIN):
            assert new_bbox is not None
            cx = new_bbox[0] + new_bbox[2] / 2.0
            cy = new_bbox[1] + new_bbox[3] / 2.0
            # Gate Kalman updates so unreliable or jumpy CSRT measurements do not corrupt velocity.
            if conf == AppearanceConfidence.HIGH or (
                conf == AppearanceConfidence.LOW
                and self._kalman.within_gate(cx, cy, new_bbox[2], new_bbox[3])
            ):
                self._kalman.correct(cx, cy)
            return True, new_bbox

        if new_state == TrackingState.RECOVERING:
            return self._attempt_recovery(frame, pred_center)

        return False, None

    def _attempt_recovery(
        self,
        frame: np.ndarray,
        pred_center: Optional[Tuple[float, float]],
    ) -> Tuple[bool, Optional[BBox]]:
        last_bbox = self._sm.last_reliable_bbox
        if last_bbox is None:
            self._sm.on_recovery_result(None)
            return False, None

        if pred_center is None:
            pred_center = (
                last_bbox[0] + last_bbox[2] / 2.0,
                last_bbox[1] + last_bbox[3] / 2.0,
            )

        cand, best_score = self._recovery.search(frame, pred_center, last_bbox)
        self._last_similarity = best_score

        if cand is not None and self._csrt.init(frame, cand):
            cx = cand[0] + cand[2] / 2.0
            cy = cand[1] + cand[3] / 2.0
            self._kalman.correct(cx, cy)
            self._sm.on_recovery_result(cand)
            return True, cand

        self._sm.on_recovery_result(None)
        return False, None

    def reset(self) -> None:
        self._csrt.reset()
        self._appearance.clear()
        self._kalman.clear()
        self._sm.reset()
        self._last_time = None
        self._last_similarity = None
        self._last_pred_center = None


def create_tracker(tracker_type: str, config: Optional[EnhancedCSRTConfig] = None):
    """Instantiate an independent tracker by name ('csrt', 'kcf', or 'csrt_enhanced')."""
    key = tracker_type.strip().lower()
    if key == "csrt":
        return CSRTTracker()
    if key == "kcf":
        return KCFTracker()
    if key in ("csrt_enhanced", "enhanced", "csrt+"):
        return EnhancedCSRTTracker(config=config)
    raise ValueError(
        f"Unsupported tracker '{tracker_type}'. Choose 'csrt', 'kcf', or 'csrt_enhanced'."
    )
