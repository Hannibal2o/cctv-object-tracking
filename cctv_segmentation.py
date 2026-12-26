"""CPU-only, class-agnostic CCTV object tracking using OpenCV CSRT and KCF."""

import argparse
import csv
import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2

from enhanced_tracking import EnhancedCSRTConfig, TrackingState
from trackers import BBox, create_tracker, validate_bbox

WINDOW_NAME = "OpenCV CSRT / KCF / Enhanced CSRT - CCTV Object Tracking"

COLOR_TRACKING = (0, 220, 0)
COLOR_UNCERTAIN = (0, 200, 255)
COLOR_REINITIALIZED = (255, 255, 0)
COLOR_RECOVERING = (255, 100, 255)
COLOR_LOST = (0, 0, 255)
COLOR_DRAG = (255, 200, 0)
COLOR_CENTER = (0, 0, 255)

STATE_COLORS = {
    "TRACKING": COLOR_TRACKING,
    "UNCERTAIN": COLOR_UNCERTAIN,
    "REINITIALIZED": COLOR_REINITIALIZED,
    "RECOVERING": COLOR_RECOVERING,
    "LOST": COLOR_LOST,
    "IDLE": (0, 200, 255),
}


class SharedState:
    """Thread-safe state shared between capture, tracking, and display loops."""

    def __init__(self, initial_tracker: str) -> None:
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.latest_frame = None
        self.latest_frame_id = 0

        self.capture_finished = False
        self.processing_finished = False

        # Display -> original frame coordinate scale
        self.display_scale_x = 1.0
        self.display_scale_y = 1.0

        # Mouse drag state in original frame coordinates
        self.dragging = False
        self.drag_start: Optional[Tuple[int, int]] = None
        self.drag_current: Optional[Tuple[int, int]] = None

        # Pending user actions consumed by processing thread
        self.pending_init_bbox: Optional[BBox] = None
        self.pending_command: Optional[str] = None
        self.last_valid_bbox: Optional[BBox] = None

        # Output state read by display thread
        self.tracker_type = initial_tracker.lower()
        if self.tracker_type == "csrt":
            self.tracker_name = "CSRT"
        elif self.tracker_type == "kcf":
            self.tracker_name = "KCF"
        else:
            self.tracker_name = "CSRT-Enhanced"
        self.tracking_status = "IDLE"  # IDLE | TRACKING | UNCERTAIN | RECOVERING | REINITIALIZED | LOST
        self.bbox: Optional[BBox] = None
        self.center: Optional[Tuple[int, int]] = None
        self.predicted_center: Optional[Tuple[float, float]] = None
        self.confidence: Optional[float] = None
        self.processing_fps = 0.0
        self.update_ms = 0.0
        self.frame_dims: Optional[Tuple[int, int]] = None
        self.error: Optional[str] = None


def parse_source(source_arg: str):
    if source_arg.isdigit():
        return int(source_arg), True
    return source_arg, False


def parse_bbox_arg(bbox_str: str) -> BBox:
    parts = [p.strip() for p in bbox_str.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox must be formatted as x,y,w,h")
    x, y, w, h = (int(float(p)) for p in parts)
    if w <= 0 or h <= 0:
        raise ValueError("--bbox width and height must be positive")
    return (x, y, w, h)


def bbox_center(bbox: Optional[BBox]) -> Optional[Tuple[int, int]]:
    if bbox is None:
        return None
    x, y, w, h = bbox
    return (x + w // 2, y + h // 2)


# ============================================================
# CAPTURE THREAD
# ============================================================

def capture_worker(cap: cv2.VideoCapture, is_camera: bool, state: SharedState) -> None:
    """Continuously read frames and keep only the newest frame available."""
    target_interval = 0.0
    if not is_camera:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps and fps > 0:
            target_interval = 1.0 / min(fps, 120.0)
        else:
            target_interval = 1.0 / 30.0

    try:
        while not state.stop_event.is_set():
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_camera:
                    time.sleep(0.01)
                    continue
                break

            h, w = frame.shape[:2]
            with state.lock:
                state.latest_frame = frame
                state.latest_frame_id += 1
                state.frame_dims = (w, h)

            if target_interval > 0.0:
                elapsed = time.perf_counter() - t0
                remaining = target_interval - elapsed
                if remaining > 0:
                    time.sleep(remaining)
    except Exception as exc:
        with state.lock:
            state.error = f"Capture error: {exc}"
    finally:
        with state.lock:
            state.capture_finished = True


# ============================================================
# TRACKING THREAD
# ============================================================

def processing_worker(state: SharedState, enhanced_config: Optional[EnhancedCSRTConfig] = None) -> None:
    """Process each unique captured frame with the active tracker."""
    with state.lock:
        active_type = state.tracker_type

    tracker = create_tracker(active_type, config=enhanced_config)
    last_processed_id = -1

    proc_count = 0
    proc_window_start = time.perf_counter()
    processing_fps = 0.0

    try:
        while not state.stop_event.is_set():
            with state.lock:
                frame = state.latest_frame
                frame_id = state.latest_frame_id
                cap_done = state.capture_finished
                has_pending = (
                    state.pending_init_bbox is not None
                    or state.pending_command is not None
                )

                if frame is None or (frame_id == last_processed_id and not has_pending):
                    init_bbox = None
                    cmd = None
                    last_valid = None
                    should_wait = True
                else:
                    init_bbox = state.pending_init_bbox
                    cmd = state.pending_command
                    last_valid = state.last_valid_bbox
                    state.pending_init_bbox = None
                    state.pending_command = None
                    should_wait = False

            if should_wait:
                if cap_done:
                    break
                time.sleep(0.002)
                continue

            is_new_frame = frame_id != last_processed_id
            last_processed_id = frame_id

            # Handle tracker switch / clear / reset commands
            if cmd is not None:
                if cmd == "clear":
                    tracker.reset()
                    with state.lock:
                        state.tracking_status = "IDLE"
                        state.bbox = None
                        state.center = None
                        state.update_ms = 0.0
                        state.error = None
                elif cmd == "reset":
                    if last_valid is not None:
                        ok_init = tracker.init(frame, last_valid)
                        with state.lock:
                            if ok_init:
                                state.tracking_status = "TRACKING"
                                state.bbox = last_valid
                                state.center = bbox_center(last_valid)
                                state.error = None
                            else:
                                state.tracking_status = "LOST"
                                state.bbox = None
                                state.center = None
                                state.error = "Tracker reinit failed"
                    else:
                        with state.lock:
                            state.error = "No bounding box to reset"
                elif cmd.startswith("switch:"):
                    new_type = cmd.split(":", 1)[1]
                    if new_type != active_type:
                        active_type = new_type
                        tracker = create_tracker(active_type, config=enhanced_config)
                    with state.lock:
                        state.tracker_type = active_type
                        state.tracker_name = tracker.name
                        state.confidence = tracker.confidence
                        state.predicted_center = None
                        state.error = None

                    if init_bbox is None and last_valid is not None:
                        ok_init = tracker.init(frame, last_valid)
                        with state.lock:
                            if ok_init:
                                state.tracking_status = "TRACKING"
                                state.bbox = last_valid
                                state.center = bbox_center(last_valid)
                            else:
                                state.tracking_status = "LOST"
                                state.bbox = None
                                state.center = None
                                state.error = f"{tracker.name} init failed"
                    elif init_bbox is None:
                        with state.lock:
                            state.tracking_status = "IDLE"
                            state.bbox = None
                            state.center = None

            # Handle newly drawn bounding box
            if init_bbox is not None:
                valid = validate_bbox(init_bbox, frame.shape)
                if valid is None:
                    with state.lock:
                        state.error = "Invalid bounding box (too small)"
                else:
                    ok_init = tracker.init(frame, valid)
                    with state.lock:
                        if ok_init:
                            state.last_valid_bbox = valid
                            state.tracking_status = "TRACKING"
                            state.bbox = valid
                            state.center = bbox_center(valid)
                            state.update_ms = 0.0
                            state.error = None
                        else:
                            state.tracking_status = "LOST"
                            state.bbox = None
                            state.center = None
                            state.error = f"{tracker.name} init failed"
            else:
                # Normal per-frame update when active (including UNCERTAIN / RECOVERING / REINITIALIZED)
                with state.lock:
                    currently_active = state.tracking_status in (
                        "TRACKING",
                        "UNCERTAIN",
                        "RECOVERING",
                        "REINITIALIZED",
                    )

                if currently_active:
                    t0 = time.perf_counter()
                    ok_upd, new_bbox = tracker.update(frame)
                    update_ms = (time.perf_counter() - t0) * 1000.0

                    tracker_state = getattr(tracker, "state", None)
                    pred_c = getattr(tracker, "predicted_center", None)
                    conf_val = tracker.confidence

                    with state.lock:
                        state.update_ms = update_ms
                        state.confidence = conf_val
                        state.predicted_center = pred_c

                        if tracker_state is not None:
                            state.tracking_status = tracker_state.value
                        else:
                            state.tracking_status = "TRACKING" if (ok_upd and new_bbox is not None) else "LOST"

                        if ok_upd and new_bbox is not None:
                            state.bbox = new_bbox
                            state.center = bbox_center(new_bbox)
                            if state.tracking_status in ("TRACKING", "REINITIALIZED"):
                                state.last_valid_bbox = new_bbox
                            state.error = None
                        else:
                            state.center = None

            # Processing FPS counts unique frames handled by this loop
            if is_new_frame:
                proc_count += 1
                now = time.perf_counter()
                elapsed = now - proc_window_start
                if elapsed >= 1.0:
                    processing_fps = proc_count / elapsed
                    proc_count = 0
                    proc_window_start = now

                with state.lock:
                    state.processing_fps = processing_fps

    except Exception as exc:
        with state.lock:
            state.error = f"Tracking error: {exc}"
    finally:
        with state.lock:
            state.processing_finished = True


# ============================================================
# MOUSE & HUD
# ============================================================

def mouse_callback(event: int, x: int, y: int, flags: int, param: SharedState) -> None:
    state = param
    with state.lock:
        sx = state.display_scale_x
        sy = state.display_scale_y

    ox = int(round(x * sx))
    oy = int(round(y * sy))

    if event == cv2.EVENT_LBUTTONDOWN:
        with state.lock:
            state.dragging = True
            state.drag_start = (ox, oy)
            state.drag_current = (ox, oy)

    elif event == cv2.EVENT_MOUSEMOVE:
        with state.lock:
            if state.dragging:
                state.drag_current = (ox, oy)

    elif event == cv2.EVENT_LBUTTONUP:
        with state.lock:
            was_dragging = state.dragging
            start = state.drag_start
            state.dragging = False
            state.drag_start = None
            state.drag_current = None

        if was_dragging and start is not None:
            x0, y0 = start
            bx = min(x0, ox)
            by = min(y0, oy)
            bw = abs(ox - x0)
            bh = abs(oy - y0)
            with state.lock:
                state.pending_init_bbox = (bx, by, bw, bh)


def draw_overlays(
    display_frame,
    output_fps: float,
    snapshot: dict,
    scale_x: float,
    scale_y: float,
):
    h, w = display_frame.shape[:2]

    # Draw active rubber-band selection
    if snapshot["dragging"] and snapshot["drag_start"] and snapshot["drag_current"]:
        x0, y0 = snapshot["drag_start"]
        x1, y1 = snapshot["drag_current"]
        p1 = (int(round(min(x0, x1) / scale_x)), int(round(min(y0, y1) / scale_y)))
        p2 = (int(round(max(x0, x1) / scale_x)), int(round(max(y0, y1) / scale_y)))
        cv2.rectangle(display_frame, p1, p2, COLOR_DRAG, 2)

    # Draw tracked bounding box with state-specific color
    status_str = snapshot["tracking_status"]
    box_color = STATE_COLORS.get(status_str, COLOR_TRACKING)

    if snapshot["bbox"] is not None and status_str in ("TRACKING", "UNCERTAIN", "REINITIALIZED"):
        bx, by, bw, bh = snapshot["bbox"]
        p1 = (int(round(bx / scale_x)), int(round(by / scale_y)))
        p2 = (int(round((bx + bw) / scale_x)), int(round((by + bh) / scale_y)))
        cv2.rectangle(display_frame, p1, p2, box_color, 2)

        if snapshot["center"] is not None:
            cx, cy = snapshot["center"]
            dc = (int(round(cx / scale_x)), int(round(cy / scale_y)))
            cv2.circle(display_frame, dc, 4, COLOR_CENTER, -1)

    # Draw Kalman predicted center during UNCERTAIN or RECOVERING
    if snapshot["predicted_center"] is not None and status_str in ("UNCERTAIN", "RECOVERING"):
        px, py = snapshot["predicted_center"]
        dpc = (int(round(px / scale_x)), int(round(py / scale_y)))
        cv2.drawMarker(display_frame, dpc, COLOR_RECOVERING, cv2.MARKER_CROSS, 14, 2)

    dims_str = (
        f"{snapshot['frame_dims'][0]}x{snapshot['frame_dims'][1]}"
        if snapshot["frame_dims"]
        else "N/A"
    )
    center_str = (
        f"({snapshot['center'][0]}, {snapshot['center'][1]})"
        if snapshot["center"] is not None
        else "N/A"
    )
    conf_str = (
        f"  |  App. Score: {snapshot['confidence']:.2f}"
        if snapshot["confidence"] is not None
        else ""
    )

    lines = [
        f"Tracker: {snapshot['tracker_name']}  |  Status: {status_str}{conf_str}",
        f"Output FPS: {output_fps:.1f}  |  Processing FPS: {snapshot['processing_fps']:.1f}",
        f"Update time: {snapshot['update_ms']:.2f} ms  |  Frame: {dims_str}",
        f"Center: {center_str}",
        "LMB: Box | 1: CSRT | 2: KCF | 3: CSRT-Enh | R: Reset | C: Clear | Q/ESC: Exit",
    ]
    if snapshot["error"]:
        lines.append(f"Note: {snapshot['error'][:60]}")

    panel_w = min(680, w)
    panel_h = min(22 + len(lines) * 24, h)

    overlay = display_frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (15, 15, 15), -1)
    display_frame = cv2.addWeighted(overlay, 0.72, display_frame, 0.28, 0)

    for idx, text in enumerate(lines):
        y_pos = 22 + idx * 24
        if y_pos >= h:
            break
        color = (255, 255, 255)
        if idx == 0:
            color = box_color
        elif idx == 1:
            color = (255, 255, 0)
        elif idx == 4:
            color = (200, 200, 200)

        cv2.putText(
            display_frame,
            text,
            (10, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )

    return display_frame


# ============================================================
# BENCHMARK MODE
# ============================================================

def run_single_tracker_benchmark(
    tracker_type: str,
    source,
    initial_bbox: BBox,
    max_frames: int = 0,
    show_display: bool = True,
    display_width: int = 1280,
    enhanced_config: Optional[EnhancedCSRTConfig] = None,
) -> dict:
    """Run one tracker sequentially from frame 0 with the exact same initial bbox."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source for benchmark: {source}")

    try:
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise RuntimeError("Failed to read first frame for benchmark.")

        valid_bbox = validate_bbox(initial_bbox, first_frame.shape)
        if valid_bbox is None:
            raise ValueError(f"Initial bounding box {initial_bbox} is invalid for frame {first_frame.shape[:2]}.")

        tracker = create_tracker(tracker_type, config=enhanced_config)
        if not tracker.init(first_frame, valid_bbox):
            raise RuntimeError(f"Failed to initialize {tracker.name} on first frame.")

        total_frames = 1
        processed_frames = 0
        successful_updates = 0
        failed_updates = 0
        update_times_ms = []

        bench_start = time.perf_counter()

        while True:
            if max_frames > 0 and total_frames >= max_frames:
                break

            ok_read, frame = cap.read()
            if not ok_read or frame is None:
                break

            total_frames += 1
            t0 = time.perf_counter()
            ok_upd, bbox = tracker.update(frame)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            processed_frames += 1
            update_times_ms.append(dt_ms)

            if ok_upd and bbox is not None:
                successful_updates += 1
                status_text = "TRACKING"
                box_color = COLOR_TRACKING
            else:
                failed_updates += 1
                status_text = "LOST"
                box_color = COLOR_LOST

            if show_display:
                fh, fw = frame.shape[:2]
                scale = min(1.0, display_width / fw, 900 / fh)
                disp = cv2.resize(
                    frame,
                    (max(1, int(fw * scale)), max(1, int(fh * scale))),
                    interpolation=cv2.INTER_LINEAR,
                )
                if ok_upd and bbox is not None:
                    bx, by, bw, bh = bbox
                    p1 = (int(round(bx * scale)), int(round(by * scale)))
                    p2 = (int(round((bx + bw) * scale)), int(round((by + bh) * scale)))
                    cv2.rectangle(disp, p1, p2, box_color, 2)
                cv2.putText(
                    disp,
                    f"Benchmark: {tracker.name} | {status_text} | Frame {total_frames} | {dt_ms:.1f} ms",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_NAME, disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

        total_elapsed = max(1e-6, time.perf_counter() - bench_start)
        avg_ms = sum(update_times_ms) / len(update_times_ms) if update_times_ms else 0.0
        min_ms = min(update_times_ms) if update_times_ms else 0.0
        max_ms = max(update_times_ms) if update_times_ms else 0.0
        proc_fps = processed_frames / total_elapsed

        return {
            "tracker": tracker.name,
            "source": str(source),
            "initial_bbox": f"{valid_bbox[0]},{valid_bbox[1]},{valid_bbox[2]},{valid_bbox[3]}",
            "total_frames": total_frames,
            "processed_frames": processed_frames,
            "successful_updates": successful_updates,
            "failed_updates": failed_updates,
            "processing_fps": round(proc_fps, 2),
            "avg_update_ms": round(avg_ms, 3),
            "min_update_ms": round(min_ms, 3),
            "max_update_ms": round(max_ms, 3),
        }
    finally:
        cap.release()


def run_benchmark(args) -> None:
    """Run sequential CSRT then KCF benchmark on the same source and initial bbox."""
    source, is_camera = parse_source(args.source)
    if is_camera:
        print("[WARN] Benchmark on a live camera cannot replay identical frames; a video file is recommended.")

    if args.bbox:
        initial_bbox = parse_bbox_arg(args.bbox)
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        ok, first_frame = cap.read()
        cap.release()
        if not ok or first_frame is None:
            raise RuntimeError("Cannot read first frame to select ROI.")
        print("[INFO] Draw initial bounding box and press ENTER or SPACE (C to cancel).")
        roi = cv2.selectROI(WINDOW_NAME, first_frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow(WINDOW_NAME)
        initial_bbox = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        if initial_bbox[2] <= 0 or initial_bbox[3] <= 0:
            raise RuntimeError("Benchmark cancelled: no valid bounding box selected.")

    enhanced_config = build_enhanced_config(args)
    tracker_list = [t.strip() for t in args.benchmark_trackers.split(",") if t.strip()]

    results = []
    try:
        for tracker_type in tracker_list:
            print(f"[BENCHMARK] Running {tracker_type.upper()}...")
            res = run_single_tracker_benchmark(
                tracker_type=tracker_type,
                source=source,
                initial_bbox=initial_bbox,
                max_frames=args.max_frames,
                show_display=not args.no_display,
                display_width=args.display_width,
                enhanced_config=enhanced_config,
            )
            results.append(res)
    finally:
        if not args.no_display:
            cv2.destroyAllWindows()

    csv_path = Path(args.benchmark_csv).resolve()
    fieldnames = [
        "tracker",
        "source",
        "initial_bbox",
        "total_frames",
        "processed_frames",
        "successful_updates",
        "failed_updates",
        "processing_fps",
        "avg_update_ms",
        "min_update_ms",
        "max_update_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n================ BENCHMARK SUMMARY ================")
    for r in results:
        print(
            f"{r['tracker']:4s} | Proc FPS: {r['processing_fps']:6.2f} | "
            f"Avg: {r['avg_update_ms']:6.2f} ms | "
            f"OK: {r['successful_updates']} | Failed: {r['failed_updates']}"
        )
    print(f"CSV saved to: {csv_path}")
    print("===================================================\n")


# ============================================================
# INTERACTIVE APPLICATION
# ============================================================

def run_interactive(args) -> None:
    source, is_camera = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    state = SharedState(initial_tracker=args.tracker)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback, state)

    enhanced_config = build_enhanced_config(args)

    capture_thread = threading.Thread(
        target=capture_worker,
        args=(cap, is_camera, state),
        daemon=True,
    )
    processing_thread = threading.Thread(
        target=processing_worker,
        args=(state, enhanced_config),
        daemon=True,
    )

    capture_thread.start()
    processing_thread.start()

    print("\n====================================")
    print("OpenCV CSRT / KCF / Enhanced CSRT Tracking")
    print(f"Initial tracker: {state.tracker_name}")
    print("Left-click & drag: Select object")
    print("1: CSRT | 2: KCF | 3: CSRT-Enhanced")
    print("R: Reset tracker  | C: Clear selection")
    print("Q / ESC: Exit")
    print("====================================\n")

    output_count = 0
    output_start = time.perf_counter()
    output_fps = 0.0
    display_interval = (1.0 / args.display_fps) if args.display_fps > 0 else 0.0

    try:
        while not state.stop_event.is_set():
            loop_start = time.perf_counter()

            with state.lock:
                frame = state.latest_frame
                done = state.processing_finished
                snapshot = {
                    "tracker_name": state.tracker_name,
                    "tracking_status": state.tracking_status,
                    "bbox": state.bbox,
                    "center": state.center,
                    "predicted_center": state.predicted_center,
                    "confidence": state.confidence,
                    "processing_fps": state.processing_fps,
                    "update_ms": state.update_ms,
                    "frame_dims": state.frame_dims,
                    "error": state.error,
                    "dragging": state.dragging,
                    "drag_start": state.drag_start,
                    "drag_current": state.drag_current,
                }

            if frame is not None:
                fh, fw = frame.shape[:2]
                scale = min(1.0, args.display_width / fw, 900 / fh)
                disp_w = max(1, int(fw * scale))
                disp_h = max(1, int(fh * scale))

                scale_x = fw / disp_w
                scale_y = fh / disp_h
                with state.lock:
                    state.display_scale_x = scale_x
                    state.display_scale_y = scale_y

                display_frame = cv2.resize(
                    frame,
                    (disp_w, disp_h),
                    interpolation=cv2.INTER_LINEAR,
                )

                output_count += 1
                now = time.perf_counter()
                elapsed = now - output_start
                if elapsed >= 1.0:
                    output_fps = output_count / elapsed
                    output_count = 0
                    output_start = now

                display_frame = draw_overlays(
                    display_frame,
                    output_fps,
                    snapshot,
                    scale_x,
                    scale_y,
                )
                cv2.imshow(WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("c") or key == ord("C"):
                with state.lock:
                    state.pending_command = "clear"
            elif key == ord("r") or key == ord("R"):
                with state.lock:
                    state.pending_command = "reset"
            elif key == ord("1"):
                with state.lock:
                    state.pending_command = "switch:csrt"
            elif key == ord("2"):
                with state.lock:
                    state.pending_command = "switch:kcf"
            elif key == ord("3"):
                with state.lock:
                    state.pending_command = "switch:csrt_enhanced"

            if done:
                break

            if display_interval > 0:
                remaining = display_interval - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        state.stop_event.set()
        capture_thread.join(timeout=3)
        processing_thread.join(timeout=3)
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Application stopped.")


def build_enhanced_config(args) -> EnhancedCSRTConfig:
    return EnhancedCSRTConfig(
        high_conf_threshold=args.high_conf_thresh,
        low_conf_threshold=args.low_conf_thresh,
        recovery_threshold=args.recovery_thresh,
        recovery_timeout_frames=args.recovery_timeout,
        max_search_radius=args.max_search_radius,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CPU-only class-agnostic CCTV object tracking (OpenCV CSRT, KCF & Enhanced CSRT)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Webcam index (e.g. 0) or video file path",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        choices=["csrt", "kcf", "csrt_enhanced"],
        default="csrt_enhanced",
        help="Initial tracker (csrt, kcf, or csrt_enhanced)",
    )
    parser.add_argument(
        "--display-width",
        type=int,
        default=1280,
        help="Maximum display width in pixels",
    )
    parser.add_argument(
        "--display-fps",
        type=float,
        default=30.0,
        help="Target display refresh rate",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run sequential tracker benchmark on the same source and initial bbox",
    )
    parser.add_argument(
        "--benchmark-trackers",
        type=str,
        default="csrt,csrt_enhanced",
        help="Comma-separated trackers for benchmark mode (e.g. csrt,csrt_enhanced,kcf)",
    )
    parser.add_argument(
        "--bbox",
        type=str,
        default=None,
        help="Initial bounding box x,y,w,h for benchmark mode (optional; prompts ROI if omitted)",
    )
    parser.add_argument(
        "--benchmark-csv",
        type=str,
        default="benchmark_results.csv",
        help="Output CSV path for benchmark results",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit for benchmark mode (0 = entire video)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run benchmark mode without GUI window",
    )
    parser.add_argument(
        "--high-conf-thresh",
        type=float,
        default=0.65,
        help="Enhanced CSRT high appearance confidence threshold",
    )
    parser.add_argument(
        "--low-conf-thresh",
        type=float,
        default=0.42,
        help="Enhanced CSRT low appearance confidence threshold",
    )
    parser.add_argument(
        "--recovery-thresh",
        type=float,
        default=0.58,
        help="Enhanced CSRT recovery candidate similarity threshold",
    )
    parser.add_argument(
        "--recovery-timeout",
        type=int,
        default=60,
        help="Enhanced CSRT recovery timeout in frames",
    )
    parser.add_argument(
        "--max-search-radius",
        type=int,
        default=200,
        help="Enhanced CSRT maximum local search radius in pixels",
    )

    args = parser.parse_args()
    if args.benchmark:
        run_benchmark(args)
    else:
        run_interactive(args)


if __name__ == "__main__":
    main()
