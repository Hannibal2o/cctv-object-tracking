
import cv2
import torch
import numpy as np
import threading
import time
import argparse
import sys

from pathlib import Path


# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

WINDOW_NAME = "Q-TinySAM - CCTV Segmentation"

MASK_COLOR = (255, 150, 30)  # BGR
MASK_ALPHA = 0.40
CENTER_COLOR = (0, 0, 255)

state_lock = threading.Lock()
stop_event = threading.Event()

latest_frame = None
latest_frame_id = 0

latest_output = None
pending_click = None

capture_finished = False
processing_finished = False
worker_error = None

display_scale_x = 1.0
display_scale_y = 1.0

status = {
    "processing_fps": 0.0,
    "inference_ms": 0.0,
    "process_ms": 0.0,
    "center": None,
    "selected": False,
    "error": None
}


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(model_path, repo_path, torch_threads):

    model_path = Path(model_path).resolve()
    repo_path = Path(repo_path).resolve()

    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}"
        )

    if not repo_path.exists():
        raise FileNotFoundError(
            f"TinySAM repository not found: {repo_path}"
        )

    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    # The Q-TinySAM checkpoint pickles quantization_layer as a top-level module
    # (matching TinySAM/demo_quant.py, which appends ./tinysam to sys.path).
    tinysam_pkg_path = repo_path / "tinysam"
    if tinysam_pkg_path.exists() and str(tinysam_pkg_path) not in sys.path:
        sys.path.insert(1, str(tinysam_pkg_path))

    print("[INFO] Importing TinySAM...")

    from tinysam import SamPredictor

    torch.set_num_threads(max(1, torch_threads))
    torch.set_num_interop_threads(1)

    # Configure CPU quantization backend.
    if hasattr(torch.backends, "quantized"):

        supported = torch.backends.quantized.supported_engines

        if "fbgemm" in supported:
            torch.backends.quantized.engine = "fbgemm"

        elif "qnnpack" in supported:
            torch.backends.quantized.engine = "qnnpack"

        print(
            "[INFO] Quantization backend:",
            torch.backends.quantized.engine
        )

    print("[INFO] Loading Q-TinySAM checkpoint...")
    print("[INFO] Device: CPU")

    # Only load the trusted checkpoint obtained from
    # the official Q-TinySAM Hugging Face repository.
    try:

        model = torch.load(
            str(model_path),
            map_location="cpu",
            weights_only=False
        )

    except TypeError:

        # Compatibility with PyTorch versions without
        # the weights_only argument.
        model = torch.load(
            str(model_path),
            map_location="cpu"
        )

    # --------------------------------------------------------
    # GELU COMPATIBILITY FIX
    # --------------------------------------------------------

    # Older serialized GELU objects may not contain the
    # approximate attribute expected by newer PyTorch code.

    import torch.nn as nn

    gelu_modules = [
        module
        for module in model.modules()
        if isinstance(module, nn.GELU)
    ]

    fixed_count = 0

    for module in gelu_modules:

        if not hasattr(module, "approximate"):

            module.approximate = "none"
            fixed_count += 1

    print(
        f"[INFO] GELU modules found: {len(gelu_modules)}"
    )

    print(
        f"[INFO] GELU compatibility fixes: {fixed_count}"
    )

    model.to("cpu")
    model.eval()

    predictor = SamPredictor(model)

    print("[INFO] Q-TinySAM loaded successfully.")

    return predictor


# ============================================================
# INITIAL SEGMENTATION
# ============================================================

def segment_point(predictor, frame, x, y):

    start = time.perf_counter()

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    rgb = np.ascontiguousarray(rgb)

    points = np.array(
        [[x, y]],
        dtype=np.float32
    )

    labels = np.array(
        [1],
        dtype=np.int32
    )

    with torch.no_grad():

        # Compute image embedding.
        predictor.set_image(rgb)

        # Generate masks from the positive point.
        masks, scores, logits = predictor.predict(
            point_coords=points,
            point_labels=labels
        )

    best_index = int(np.argmax(scores))

    mask = masks[best_index].astype(bool)

    inference_ms = (
        time.perf_counter() - start
    ) * 1000.0

    return mask, inference_ms


# ============================================================
# MASK CENTER COORDINATES
# ============================================================

def get_mask_center(mask):

    binary = mask.astype(np.uint8)

    moments = cv2.moments(binary)

    if moments["m00"] == 0:
        return None

    cx = int(
        moments["m10"] / moments["m00"]
    )

    cy = int(
        moments["m01"] / moments["m00"]
    )

    return cx, cy


# ============================================================
# OPTICAL FLOW TRACKING
# ============================================================

def propagate_mask(
    previous_gray,
    current_gray,
    previous_mask
):

    # Calculate backward optical flow:
    # Current frame -> Previous frame.

    flow = cv2.calcOpticalFlowFarneback(
        current_gray,
        previous_gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0
    )

    height, width = current_gray.shape

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32)
    )

    map_x = grid_x + flow[:, :, 0]
    map_y = grid_y + flow[:, :, 1]

    warped_mask = cv2.remap(
        previous_mask.astype(np.uint8),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return warped_mask.astype(bool)


# ============================================================
# DRAW SEGMENTATION
# ============================================================

def draw_segmentation(frame, mask):

    output = frame.copy()

    center = None

    if mask is None or not mask.any():
        return output, center

    # Draw mask overlay.
    overlay = output.copy()

    overlay[mask] = MASK_COLOR

    output = cv2.addWeighted(
        overlay,
        MASK_ALPHA,
        output,
        1.0 - MASK_ALPHA,
        0
    )

    # Draw mask boundaries.
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        output,
        contours,
        -1,
        MASK_COLOR,
        2
    )

    # Calculate center.
    center = get_mask_center(mask)

    if center is not None:

        cx, cy = center

        cv2.circle(
            output,
            (cx, cy),
            6,
            CENTER_COLOR,
            -1
        )

    return output, center


# ============================================================
# VIDEO CAPTURE THREAD
# ============================================================

def capture_worker(cap, is_camera):

    global latest_frame
    global latest_frame_id
    global capture_finished

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if not is_camera and 1 <= source_fps <= 120:

        frame_interval = 1.0 / source_fps

    else:

        frame_interval = 0.0

    try:

        while not stop_event.is_set():

            start = time.perf_counter()

            ret, frame = cap.read()

            if not ret:
                break

            with state_lock:

                latest_frame = frame
                latest_frame_id += 1

            # Preserve the original video playback speed.
            if frame_interval > 0:

                elapsed = time.perf_counter() - start

                remaining = frame_interval - elapsed

                if remaining > 0:
                    time.sleep(remaining)

    except Exception as e:

        print("[CAPTURE ERROR]", e)

    finally:

        with state_lock:
            capture_finished = True

        print("[INFO] Capture thread finished.")


# ============================================================
# PROCESSING THREAD
# ============================================================

def processing_worker(
    predictor,
    refresh_interval
):

    global latest_output
    global processing_finished
    global pending_click
    global worker_error

    mask = None

    previous_gray = None

    last_frame_id = -1

    frames_since_refresh = 0

    fps_frames = 0
    fps_start = time.perf_counter()

    processing_fps = 0.0
    inference_ms = 0.0

    try:

        while not stop_event.is_set():

            # Get the latest captured frame.
            with state_lock:

                frame = (
                    latest_frame.copy()
                    if latest_frame is not None
                    else None
                )

                frame_id = latest_frame_id

                click = pending_click

                pending_click = None

                done = capture_finished

            if frame is None:

                if done:
                    break

                time.sleep(0.001)
                continue

            # Do not process the same captured frame twice.
            if frame_id == last_frame_id:

                if done:
                    break

                time.sleep(0.001)
                continue

            last_frame_id = frame_id

            process_start = time.perf_counter()

            current_gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            # ------------------------------------------------
            # USER SELECTION / DESELECTION
            # ------------------------------------------------

            if click is not None:

                if click == (-1, -1):

                    mask = None
                    previous_gray = None

                    inference_ms = 0.0

                    frames_since_refresh = 0

                    print("[INFO] Selection cleared.")

                else:

                    x, y = click

                    height, width = frame.shape[:2]

                    if 0 <= x < width and 0 <= y < height:

                        try:

                            print(
                                f"[INFO] Selecting object at ({x}, {y})"
                            )

                            mask, inference_ms = segment_point(
                                predictor,
                                frame,
                                x,
                                y
                            )

                            frames_since_refresh = 0

                            with state_lock:
                                status["error"] = None

                            print(
                                "[INFO] Mask generated:",
                                mask.shape,
                                "Score:",
                                "generated"
                            )

                        except Exception as e:

                            print(
                                "[SEGMENTATION ERROR]",
                                repr(e)
                            )

                            mask = None

                            with state_lock:
                                status["error"] = str(e)

            # ------------------------------------------------
            # TRACK SELECTED OBJECT
            # ------------------------------------------------

            elif mask is not None and previous_gray is not None:

                mask = propagate_mask(
                    previous_gray,
                    current_gray,
                    mask
                )

                frames_since_refresh += 1

                # Detect tracking loss.
                if not mask.any():

                    print(
                        "[WARNING] Tracking lost. "
                        "Click the object again."
                    )

                    mask = None

                # ------------------------------------------------
                # PERIODIC SEGMENTATION CORRECTION
                # ------------------------------------------------

                elif (
                    refresh_interval > 0
                    and frames_since_refresh >= refresh_interval
                ):

                    center = get_mask_center(mask)

                    if center is not None:

                        try:

                            corrected_mask, inference_ms = segment_point(
                                predictor,
                                frame,
                                center[0],
                                center[1]
                            )

                            if corrected_mask.any():

                                mask = corrected_mask

                                print(
                                    "[INFO] Mask refreshed."
                                )

                            frames_since_refresh = 0

                        except Exception as e:

                            print(
                                "[WARNING] Mask refresh failed:",
                                repr(e)
                            )

            # ------------------------------------------------
            # UPDATE PREVIOUS FRAME
            # ------------------------------------------------

            previous_gray = current_gray.copy()

            # ------------------------------------------------
            # RENDER SEGMENTATION
            # ------------------------------------------------

            output, center = draw_segmentation(
                frame,
                mask
            )

            # ------------------------------------------------
            # PERFORMANCE MEASUREMENTS
            # ------------------------------------------------

            process_ms = (
                time.perf_counter() - process_start
            ) * 1000.0

            fps_frames += 1

            now = time.perf_counter()

            elapsed = now - fps_start

            if elapsed >= 1.0:

                processing_fps = fps_frames / elapsed

                fps_frames = 0
                fps_start = now

            # ------------------------------------------------
            # PUBLISH OUTPUT
            # ------------------------------------------------

            with state_lock:

                latest_output = output

                status["processing_fps"] = processing_fps
                status["inference_ms"] = inference_ms
                status["process_ms"] = process_ms

                status["center"] = center

                status["selected"] = (
                    mask is not None and mask.any()
                )

    except Exception as e:

        worker_error = repr(e)

        print("[PROCESSING THREAD ERROR]", repr(e))

    finally:

        with state_lock:
            processing_finished = True

        print("[INFO] Processing thread finished.")


# ============================================================
# MOUSE CALLBACK
# ============================================================

def mouse_callback(event, x, y, flags, param):

    global pending_click

    if event == cv2.EVENT_LBUTTONDOWN:

        original_x = int(
            x * display_scale_x
        )

        original_y = int(
            y * display_scale_y
        )

        with state_lock:

            pending_click = (
                original_x,
                original_y
            )

        print(
            f"[INFO] Click received: "
            f"({original_x}, {original_y})"
        )


# ============================================================
# DISPLAY HUD
# ============================================================

def draw_hud(
    frame,
    output_fps,
    current_status
):

    height, width = frame.shape[:2]

    lines = [

        f"Output FPS: {output_fps:.1f}",

        (
            f"Processing FPS: "
            f"{current_status['processing_fps']:.1f}"
        ),

        (
            f"Segmentation inference: "
            f"{current_status['inference_ms']:.1f} ms"
        ),

        (
            f"Processing time: "
            f"{current_status['process_ms']:.1f} ms"
        ),

        (
            f"Center: {current_status['center']}"
            if current_status["center"] is not None
            else "Center: Not selected"
        ),

        (
            "Tracking: ACTIVE"
            if current_status["selected"]
            else "Tracking: INACTIVE"
        )
    ]

    if current_status["error"]:

        lines.append(
            "Error: " + current_status["error"][:35]
        )

    panel_width = min(430, width)
    panel_height = min(215, height)

    # Dark translucent information panel.
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (panel_width, panel_height),
        (15, 15, 15),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.78,
        frame,
        0.22,
        0
    )

    for index, line in enumerate(lines):

        y = 25 + index * 27

        if y >= height:
            break

        color = (255, 255, 255)

        if index == 0:
            color = (255, 255, 0)

        elif index == 1:
            color = (0, 255, 0)

        elif index == 5:

            color = (
                (0, 255, 0)
                if current_status["selected"]
                else (0, 165, 255)
            )

        cv2.putText(
            frame,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA
        )

    return frame


# ============================================================
# MAIN
# ============================================================

def main():

    global display_scale_x
    global display_scale_y
    global pending_click

    parser = argparse.ArgumentParser(
        description="Q-TinySAM CPU CCTV segmentation"
    )

    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Webcam index or video file path"
    )

    parser.add_argument(
        "--refresh-interval",
        type=int,
        default=30,
        help="Processed frames between mask corrections"
    )

    parser.add_argument(
        "--torch-threads",
        type=int,
        default=6,
        help="PyTorch CPU threads"
    )

    parser.add_argument(
        "--display-fps",
        type=float,
        default=30,
        help="Target display refresh rate"
    )

    parser.add_argument(
        "--display-width",
        type=int,
        default=1280,
        help="Maximum display width"
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # VIDEO SOURCE
    # --------------------------------------------------------

    source = (
        int(args.source)
        if args.source.isdigit()
        else args.source
    )

    is_camera = isinstance(source, int)

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open video source: {source}"
        )

    print("[INFO] Video source opened.")

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    base_dir = Path(__file__).resolve().parent

    repo_path = base_dir / "TinySAM"

    model_path = (
        base_dir
        / "weights"
        / "tinysam_w8a8.pth"
    )

    predictor = load_model(
        model_path,
        repo_path,
        args.torch_threads
    )

    # --------------------------------------------------------
    # WINDOW
    # --------------------------------------------------------

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_AUTOSIZE
    )

    cv2.setMouseCallback(
        WINDOW_NAME,
        mouse_callback
    )

    # --------------------------------------------------------
    # START THREADS
    # --------------------------------------------------------

    capture_thread = threading.Thread(
        target=capture_worker,
        args=(cap, is_camera),
        daemon=True
    )

    processing_thread = threading.Thread(
        target=processing_worker,
        args=(
            predictor,
            args.refresh_interval
        ),
        daemon=True
    )

    capture_thread.start()
    processing_thread.start()

    print("\n====================================")
    print("Q-TinySAM CCTV started")
    print("Device: CPU")
    print("Click an object to select it.")
    print("Click another object to switch.")
    print("C: Clear selection")
    print("Q / ESC: Exit")
    print("====================================\n")

    # --------------------------------------------------------
    # DISPLAY LOOP
    # --------------------------------------------------------

    output_count = 0

    output_start = time.perf_counter()

    output_fps = 0.0

    if args.display_fps > 0:

        display_interval = (
            1.0 / args.display_fps
        )

    else:

        display_interval = 0

    try:

        while not stop_event.is_set():

            loop_start = time.perf_counter()

            with state_lock:

                frame = (
                    latest_output.copy()
                    if latest_output is not None
                    else None
                )

                current_status = status.copy()

                done = processing_finished

            if frame is not None:

                height, width = frame.shape[:2]

                # Maintain aspect ratio.
                scale = min(
                    1.0,
                    args.display_width / width,
                    900 / height
                )

                display_width = max(
                    1,
                    int(width * scale)
                )

                display_height = max(
                    1,
                    int(height * scale)
                )

                display_frame = cv2.resize(
                    frame,
                    (display_width, display_height),
                    interpolation=cv2.INTER_LINEAR
                )

                # Map display coordinates to original coordinates.
                display_scale_x = (
                    width / display_width
                )

                display_scale_y = (
                    height / display_height
                )

                # Output rendering FPS.
                output_count += 1

                now = time.perf_counter()

                elapsed = now - output_start

                if elapsed >= 1.0:

                    output_fps = (
                        output_count / elapsed
                    )

                    output_count = 0
                    output_start = now

                # Draw one information panel.
                display_frame = draw_hud(
                    display_frame,
                    output_fps,
                    current_status
                )

                cv2.imshow(
                    WINDOW_NAME,
                    display_frame
                )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:

                print("[INFO] Exit requested.")
                break

            if key == ord("c"):

                with state_lock:
                    pending_click = (-1, -1)

            if done:
                break

            # Control display refresh rate.
            remaining = (
                display_interval
                - (time.perf_counter() - loop_start)
            )

            if remaining > 0:
                time.sleep(remaining)

    finally:

        stop_event.set()

        capture_thread.join(timeout=3)

        processing_thread.join(timeout=5)

        cap.release()

        cv2.destroyAllWindows()

        print("\n[INFO] Application stopped.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
