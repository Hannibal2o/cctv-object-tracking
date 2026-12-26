"""Modular appearance validation, Kalman motion prediction, recovery, and state machine for Enhanced CSRT."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple
import cv2
import numpy as np


BBox = Tuple[int, int, int, int]


class TrackingState(str, Enum):
    IDLE = "IDLE"
    TRACKING = "TRACKING"
    UNCERTAIN = "UNCERTAIN"
    LOST = "LOST"
    RECOVERING = "RECOVERING"
    REINITIALIZED = "REINITIALIZED"


class AppearanceConfidence(str, Enum):
    HIGH = "HIGH"
    LOW = "LOW"
    UNRELIABLE = "UNRELIABLE"


@dataclass
class EnhancedCSRTConfig:
    """Configurable thresholds and parameters for Enhanced CSRT."""

    # Appearance validation (HSV histogram similarity in [0.0, 1.0])
    high_conf_threshold: float = 0.65
    low_conf_threshold: float = 0.42
    adaptive_alpha: float = 0.02  # Very conservative EMA only on HIGH confidence
    hsv_h_bins: int = 12
    hsv_s_bins: int = 6
    hsv_v_bins: int = 4

    # State hysteresis (prevents unstable state flapping)
    unreliable_patience: int = 3  # Consecutive UNRELIABLE frames before RECOVERING

    # Kalman filter
    kalman_process_noise: float = 25.0
    kalman_measurement_noise: float = 4.0
    kalman_gate_factor: float = 2.5  # Max innovation in multiples of box size

    # Recovery
    recovery_threshold: float = 0.58
    recovery_timeout_frames: int = 60
    max_search_radius: int = 200
    search_radius_scale: float = 2.0
    min_aspect_ratio_scale: float = 0.6
    max_aspect_ratio_scale: float = 1.6


class AppearanceValidator:
    """HSV color histogram appearance model for drift detection and candidate scoring."""

    def __init__(self, config: EnhancedCSRTConfig) -> None:
        self.config = config
        self._ref_h: Optional[np.ndarray] = None
        self._ref_s: Optional[np.ndarray] = None
        self._ref_v: Optional[np.ndarray] = None
        self._ema_h: Optional[np.ndarray] = None

    def _extract_hist(self, frame: np.ndarray, bbox: BBox) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        h_img, w_img = frame.shape[:2]
        x, y, w, h = bbox
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(w_img, int(x + w))
        y2 = min(h_img, int(y + h))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None

        # Crop only the small ROI before color conversion to avoid full-frame overhead.
        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Suppress very dark / desaturated pixels where hue is noisy.
        mask = cv2.inRange(hsv, (0, 20, 25), (180, 255, 255))
        if cv2.countNonZero(mask) < max(16, (x2 - x1) * (y2 - y1) // 10):
            mask = None

        h_hist = cv2.calcHist([hsv], [0], mask, [self.config.hsv_h_bins], [0, 180])
        cv2.normalize(h_hist, h_hist, alpha=1.0, norm_type=cv2.NORM_L1)

        s_hist = cv2.calcHist([hsv], [1], None, [self.config.hsv_s_bins], [0, 256])
        cv2.normalize(s_hist, s_hist, alpha=1.0, norm_type=cv2.NORM_L1)

        v_hist = cv2.calcHist([hsv], [2], None, [self.config.hsv_v_bins], [0, 256])
        cv2.normalize(v_hist, v_hist, alpha=1.0, norm_type=cv2.NORM_L1)
        return h_hist, s_hist, v_hist

    def set_reference(self, frame: np.ndarray, bbox: BBox) -> bool:
        extracted = self._extract_hist(frame, bbox)
        if extracted is None:
            return False
        self._ref_h, self._ref_s, self._ref_v = extracted
        self._ema_h = self._ref_h.copy()
        return True

    def clear(self) -> None:
        self._ref_h = None
        self._ref_s = None
        self._ref_v = None
        self._ema_h = None

    def score(self, frame: np.ndarray, bbox: BBox, update_ema: bool = False) -> Tuple[float, AppearanceConfidence]:
        if self._ref_h is None or self._ref_s is None or self._ref_v is None:
            return 0.0, AppearanceConfidence.UNRELIABLE

        extracted = self._extract_hist(frame, bbox)
        if extracted is None:
            return 0.0, AppearanceConfidence.UNRELIABLE

        h_hist, s_hist, v_hist = extracted

        # Bhattacharyya distance in [0, 1]; similarity = 1 - distance.
        # Hue is weighted highest (0.60) for lighting/brightness invariance.
        sim_h = 1.0 - cv2.compareHist(self._ref_h, h_hist, cv2.HISTCMP_BHATTACHARYYA)
        sim_s = 1.0 - cv2.compareHist(self._ref_s, s_hist, cv2.HISTCMP_BHATTACHARYYA)
        sim_v = 1.0 - cv2.compareHist(self._ref_v, v_hist, cv2.HISTCMP_BHATTACHARYYA)
        sim_ref = 0.60 * sim_h + 0.25 * sim_s + 0.15 * sim_v

        # Blend conservatively with EMA only if EMA exists, anchored 80% to original reference.
        if self._ema_h is not None:
            sim_ema_h = 1.0 - cv2.compareHist(self._ema_h, h_hist, cv2.HISTCMP_BHATTACHARYYA)
            sim_ema = 0.60 * sim_ema_h + 0.25 * sim_s + 0.15 * sim_v
            similarity = float(max(sim_ref, 0.80 * sim_ref + 0.20 * sim_ema))
        else:
            similarity = float(sim_ref)

        if similarity >= self.config.high_conf_threshold:
            conf = AppearanceConfidence.HIGH
            # Only adapt EMA on HIGH confidence to avoid background drift.
            if update_ema and self._ema_h is not None and self.config.adaptive_alpha > 0.0:
                a = self.config.adaptive_alpha
                self._ema_h = cv2.addWeighted(h_hist, a, self._ema_h, 1.0 - a, 0.0)
        elif similarity >= self.config.low_conf_threshold:
            conf = AppearanceConfidence.LOW
        else:
            conf = AppearanceConfidence.UNRELIABLE

        return similarity, conf


class MotionKalmanFilter:
    """4D constant-velocity Kalman Filter [x, y, vx, vy] with variable dt support."""

    def __init__(self, config: EnhancedCSRTConfig) -> None:
        self.config = config
        self._kf = cv2.KalmanFilter(4, 2)
        self._kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32
        )
        self._kf.measurementNoiseCov = (
            np.eye(2, dtype=np.float32) * config.kalman_measurement_noise
        )
        self._initialized = False

    def init(self, cx: float, cy: float) -> None:
        self._kf.statePre = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
        self._kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
        self._kf.errorCovPost = np.diag([10.0, 10.0, 100.0, 100.0]).astype(np.float32)
        self._initialized = True

    def clear(self) -> None:
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def predict(self, dt: float) -> Optional[Tuple[float, float]]:
        if not self._initialized:
            return None

        dt = float(np.clip(dt, 1e-3, 0.5))
        self._kf.transitionMatrix = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        q = self.config.kalman_process_noise * max(dt, 0.01)
        self._kf.processNoiseCov = np.diag([q * 0.25, q * 0.25, q, q]).astype(np.float32)

        pred = self._kf.predict()
        return float(pred[0, 0]), float(pred[1, 0])

    def within_gate(self, cx: float, cy: float, box_w: int, box_h: int) -> bool:
        if not self._initialized:
            return True
        px = float(self._kf.statePre[0, 0])
        py = float(self._kf.statePre[1, 0])
        max_dist = self.config.kalman_gate_factor * max(box_w, box_h, 20)
        return ((cx - px) ** 2 + (cy - py) ** 2) <= (max_dist ** 2)

    def correct(self, cx: float, cy: float) -> Tuple[float, float]:
        if not self._initialized:
            self.init(cx, cy)
            return cx, cy
        meas = np.array([[np.float32(cx)], [np.float32(cy)]])
        post = self._kf.correct(meas)
        return float(post[0, 0]), float(post[1, 0])


class TargetRecovery:
    """Lightweight local recovery around Kalman-predicted target position."""

    def __init__(self, config: EnhancedCSRTConfig, appearance: AppearanceValidator) -> None:
        self.config = config
        self.appearance = appearance

    def search(
        self,
        frame: np.ndarray,
        pred_center: Tuple[float, float],
        last_bbox: BBox,
    ) -> Tuple[Optional[BBox], float]:
        """Search a bounded local region around pred_center for a validated candidate."""
        h_img, w_img = frame.shape[:2]
        _, _, lw, lh = last_bbox
        px, py = pred_center

        radius = int(
            min(
                self.config.max_search_radius,
                max(lw, lh) * self.config.search_radius_scale,
            )
        )
        radius = max(radius, 30)

        # Bound local search region to frame
        min_cx = max(lw // 2, int(round(px - radius)))
        max_cx = min(w_img - lw // 2, int(round(px + radius)))
        min_cy = max(lh // 2, int(round(py - radius)))
        max_cy = min(h_img - lh // 2, int(round(py + radius)))

        if min_cx > max_cx or min_cy > max_cy:
            return None, 0.0

        step = max(8, min(lw, lh) // 3)
        best_bbox: Optional[BBox] = None
        best_score = 0.0

        # Evaluate direct Kalman prediction first, then coarse local grid
        candidates = [(int(round(px)), int(round(py)))]
        for cy in range(min_cy, max_cy + 1, step):
            for cx in range(min_cx, max_cx + 1, step):
                candidates.append((cx, cy))

        for cx, cy in candidates:
            x = int(max(0, min(w_img - lw, cx - lw // 2)))
            y = int(max(0, min(h_img - lh, cy - lh // 2)))
            cand: BBox = (x, y, lw, lh)

            # Aspect-ratio and size sanity check
            if not self._valid_geometry(cand, last_bbox):
                continue

            sim, _ = self.appearance.score(frame, cand, update_ema=False)
            if sim > best_score:
                best_score = sim
                best_bbox = cand

        if best_bbox is not None and best_score >= self.config.recovery_threshold:
            return best_bbox, best_score
        return None, best_score

    def _valid_geometry(self, cand: BBox, ref: BBox) -> bool:
        _, _, cw, ch = cand
        _, _, rw, rh = ref
        if cw < 4 or ch < 4 or rw < 4 or rh < 4:
            return False
        cand_ar = cw / ch
        ref_ar = rw / rh
        ratio = cand_ar / ref_ar
        return self.config.min_aspect_ratio_scale <= ratio <= self.config.max_aspect_ratio_scale


class TrackingStateMachine:
    """Explicit state machine with hysteresis to prevent unstable state switching."""

    def __init__(self, config: EnhancedCSRTConfig) -> None:
        self.config = config
        self.state = TrackingState.IDLE
        self.unreliable_streak = 0
        self.recovery_attempts = 0
        self.last_reliable_bbox: Optional[BBox] = None

    def reset(self) -> None:
        self.state = TrackingState.IDLE
        self.unreliable_streak = 0
        self.recovery_attempts = 0
        self.last_reliable_bbox = None

    def on_initialized(self, bbox: BBox) -> TrackingState:
        self.state = TrackingState.TRACKING
        self.unreliable_streak = 0
        self.recovery_attempts = 0
        self.last_reliable_bbox = bbox
        return self.state

    def on_csrt_update(
        self,
        ok: bool,
        bbox: Optional[BBox],
        conf: AppearanceConfidence,
    ) -> TrackingState:
        if not ok or bbox is None:
            self.unreliable_streak += 1
            self.state = TrackingState.RECOVERING
            return self.state

        if conf == AppearanceConfidence.HIGH:
            self.unreliable_streak = 0
            self.recovery_attempts = 0
            self.last_reliable_bbox = bbox
            self.state = TrackingState.TRACKING
            return self.state

        if conf == AppearanceConfidence.LOW:
            self.unreliable_streak = 0
            self.state = TrackingState.UNCERTAIN
            return self.state

        # UNRELIABLE appearance: require patience before declaring drift -> recovery
        self.unreliable_streak += 1
        if self.unreliable_streak >= self.config.unreliable_patience:
            self.state = TrackingState.RECOVERING
        else:
            self.state = TrackingState.UNCERTAIN
        return self.state

    def on_recovery_result(self, recovered_bbox: Optional[BBox]) -> TrackingState:
        if recovered_bbox is not None:
            self.state = TrackingState.REINITIALIZED
            self.unreliable_streak = 0
            self.recovery_attempts = 0
            self.last_reliable_bbox = recovered_bbox
            return self.state

        self.recovery_attempts += 1
        if self.recovery_attempts >= self.config.recovery_timeout_frames:
            self.state = TrackingState.LOST
        else:
            self.state = TrackingState.RECOVERING
        return self.state
