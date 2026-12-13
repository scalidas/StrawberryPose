"""
Live RealSense Strawberry 6D Pose Estimation Demo
=================================================

Performs real-time strawberry segmentation, instance prioritization by surface area,
and 6D pose estimation (with 3D bounding box and local coordinate axes) from an Intel
RealSense RGB-D camera.

Features:
- Live streaming from Intel RealSense (D415, D435, D435i, D455, etc.).
- Hardware/SDK depth-to-color alignment (rs.align).
- Selectable segmentation backend:
    - 'color': HSV/LAB red-pixel & calyx clustering (no neural network required).
    - 'yolo' : YOLOv8/v11-seg ONNX model in models/.
- Individual instance labeling (#0, #1, #2, ...) sorted descending by surface area
  (largest surface area gets index 0).
- Real-time 3D PCA pose estimation, volumetric centroid offset, and 3D Oriented Bounding Box.
- Fallback simulation mode if no physical camera is currently connected.

Keyboard Controls:
    'q' / ESC : Quit demo
    'y'       : Toggle segmentation mode (YOLO vs Color Clustering)
    's'       : Save screenshot snapshot of current frame
    'm'       : Toggle labeled segmentation mask Picture-in-Picture (PIP)
    'd'       : Toggle depth colormap Picture-in-Picture (PIP)
    'h'       : Toggle telemetry HUD display
"""

import os
import sys
import time
import argparse
from typing import Optional, List
import numpy as np
import cv2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import pyrealsense2 as rs
    PYREALSENSE_AVAILABLE = True
except ImportError:
    PYREALSENSE_AVAILABLE = False

from strawberry_pose import (
    StrawberryPoseEstimator,
    StrawberryInstance,
    StrawberryPoseResult,
    YOLOStrawberrySegmenter,
)


def check_connected_realsense_devices() -> List[str]:
    """Returns a list of connected RealSense device descriptions."""
    if not PYREALSENSE_AVAILABLE:
        return []
    try:
        ctx = rs.context()
        devices = ctx.query_devices()
        return [
            f"{dev.get_info(rs.camera_info.name)} (S/N: {dev.get_info(rs.camera_info.serial_number)})"
            for dev in devices
        ]
    except Exception as e:
        print(f"[RealSense Error] {e}")
        return []


class DemoRuntimeState:
    """Tracks interactive UI state and lazy-loaded YOLO segmenter."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.seg_mode: str = "color" if args.seg_mode == "algorithmic" else args.seg_mode
        self.reject_outliers: bool = not getattr(args, "no_reject", False)
        self.split_merged: bool = not getattr(args, "no_split", False)
        self.yolo_segmenter: Optional[YOLOStrawberrySegmenter] = None
        self.show_mask_pip: bool = True
        self.show_depth_pip: bool = False
        self.show_hud: bool = True
        self.snapshot_idx: int = 1
        os.makedirs(args.out_dir, exist_ok=True)

        if self.seg_mode == "yolo":
            self._ensure_yolo_loaded()

    def _ensure_yolo_loaded(self) -> bool:
        """Loads the YOLO ONNX model on demand; returns True if ready."""
        if self.yolo_segmenter is not None:
            return True
        try:
            print(f"Loading YOLO segmentation model from: {self.args.yolo_model}")
            self.yolo_segmenter = YOLOStrawberrySegmenter(
                model_path=self.args.yolo_model,
                conf_thresh=self.args.conf_thresh,
            )
            print("YOLO segmentation model ready.")
            return True
        except Exception as e:
            print(f"[YOLO Load Error] {e}. Falling back to color clustering.")
            self.seg_mode = "color"
            return False

    def toggle_seg_mode(self) -> None:
        """Switches between 'color' and 'yolo' segmentation modes."""
        if self.seg_mode == "color":
            if self._ensure_yolo_loaded():
                self.seg_mode = "yolo"
        else:
            self.seg_mode = "color"
        print(f"[Setting] Segmentation Mode: {self.seg_mode.upper()}")


def process_and_render_frame(
    color_img: np.ndarray,
    depth_img: np.ndarray,
    estimator: StrawberryPoseEstimator,
    state: DemoRuntimeState,
    fps_val: float,
    sample_label: str,
    mode_suffix: str = "",
) -> np.ndarray:
    """
    Runs segmentation, prioritizes instances by surface area, estimates 6D poses,
    and renders bounding boxes, instance labels, and PIP overlays.
    """
    args = state.args
    h, w = color_img.shape[:2]

    # 1. Segment instances sorted by surface area descending (#0 = largest)
    if state.seg_mode == "yolo" and state.yolo_segmenter is not None:
        instances: List[StrawberryInstance] = state.yolo_segmenter.segment(
            rgb_img=color_img,
            depth_img=depth_img,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            min_area=args.min_area,
            split_merged=state.split_merged,
        )
    else:
        instances = estimator.segment_strawberries_color(
            rgb_img=color_img,
            depth_img=depth_img,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            min_area=args.min_area,
            split_merged=state.split_merged,
        )

    # 2. Estimate 6D poses in batch, reject geometric outliers, and re-index valid berries
    valid_instances, valid_poses, rejected = estimator.estimate_batch(
        depth_img=depth_img,
        instances=instances,
        min_depth=max(50.0, args.min_depth - 50.0),
        max_depth=args.max_depth + 100.0,
        reject_outliers=state.reject_outliers,
    )

    # 3. Render masks, instance index labels, 3D OBBs, and HUD
    if valid_instances:
        vis = estimator.draw_multi_instance_visualization(
            rgb_img=color_img,
            instances=valid_instances,
            poses=valid_poses,
            axis_length=30.0,
            show_hud=state.show_hud,
            sample_label=sample_label,
            rejected_count=len(rejected),
        )
    elif instances:
        vis = color_img.copy()
        cv2.putText(
            vis,
            f"Rejected {len(rejected)} outlier(s) (occluded/head-on/oversized)",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        vis = color_img.copy()
        cv2.putText(
            vis,
            "Searching for Strawberry...",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

    # 4. Top-right FPS and active segmentation mode badge
    seg_badge = f"Seg: {state.seg_mode.upper()} | Filter: {'ON' if state.reject_outliers else 'OFF'}"
    fps_text = f"FPS: {fps_val:.1f}{mode_suffix}"
    cv2.putText(vis, fps_text, (w - 245, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
    badge_color = (255, 200, 0) if state.seg_mode == "yolo" else (180, 255, 180)
    cv2.putText(vis, seg_badge, (w - 245, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, badge_color, 2, cv2.LINE_AA)

    # 5. Optional Picture-In-Picture (PIP) overlays
    pip_w, pip_h = 160, 120
    if state.show_mask_pip and valid_instances:
        pip_title = "YOLO Masks" if state.seg_mode == "yolo" else "Cluster Masks"
        mask_pip = estimator.build_labeled_mask_pip(
            instances=valid_instances,
            frame_shape=(h, w),
            pip_size=(pip_w, pip_h),
            title=pip_title,
        )
        vis[h - pip_h - 10:h - 10, w - pip_w - 10:w - 10] = mask_pip

    elif state.show_depth_pip:
        depth_vis = cv2.convertScaleAbs(depth_img, alpha=255.0 / 1200.0)
        depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        depth_resized = cv2.resize(depth_colormap, (pip_w, pip_h))
        cv2.rectangle(depth_resized, (0, 0), (pip_w - 1, pip_h - 1), (255, 255, 0), 2)
        cv2.putText(depth_resized, "Depth Map", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        vis[h - pip_h - 10:h - 10, w - pip_w - 10:w - 10] = depth_resized

    return vis


def handle_common_key(key: int, vis: np.ndarray, state: DemoRuntimeState) -> bool:
    """Handles shared keyboard shortcuts; returns False when user requests exit."""
    if key == ord("q") or key == 27:
        return False
    if key == ord("y"):
        state.toggle_seg_mode()
    elif key == ord("r"):
        state.reject_outliers = not state.reject_outliers
        print(f"[Setting] Outlier Rejection: {state.reject_outliers}")
    elif key == ord("s"):
        snap_path = os.path.join(state.args.out_dir, f"snapshot_{state.snapshot_idx:03d}.png")
        cv2.imwrite(snap_path, vis)
        print(f"[Snapshot Saved] {snap_path}")
        state.snapshot_idx += 1
    elif key == ord("m"):
        state.show_mask_pip = not state.show_mask_pip
        print(f"[Setting] Mask PIP: {state.show_mask_pip}")
    elif key == ord("d"):
        state.show_depth_pip = not state.show_depth_pip
        print(f"[Setting] Depth PIP: {state.show_depth_pip}")
    elif key == ord("h"):
        state.show_hud = not state.show_hud
        print(f"[Setting] HUD: {state.show_hud}")
    return True


def run_live_realsense(args: argparse.Namespace) -> None:
    """Streams live from an Intel RealSense camera and performs 6D pose estimation."""
    print("=" * 78)
    print("          LIVE REALSENSE STRAWBERRY 6D POSE ESTIMATION")
    print("=" * 78)

    state = DemoRuntimeState(args)

    # 1. Initialize RealSense Pipeline
    pipeline = rs.pipeline()
    config = rs.config()

    width, height, fps = args.width, args.height, args.fps
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    print(f"Starting RealSense pipeline ({width}x{height} @ {fps} FPS)...")
    profile = pipeline.start(config)

    # 2. Extract Live Camera Intrinsics from Color Stream
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    color_intrinsics = color_stream.get_intrinsics()

    cam_K = np.array([
        [color_intrinsics.fx, 0.0, color_intrinsics.ppx],
        [0.0, color_intrinsics.fy, color_intrinsics.ppy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    print(f"Live Camera Intrinsics (K):\n{np.round(cam_K, 2)}")
    print(f"  Fx = {cam_K[0, 0]:.2f}, Fy = {cam_K[1, 1]:.2f}, Cx = {cam_K[0, 2]:.2f}, Cy = {cam_K[1, 2]:.2f}")

    # 3. Create Depth-to-Color Aligner (baseline offset = 0.0 mm after alignment)
    align_to_color = rs.align(rs.stream.color)
    estimator = StrawberryPoseEstimator(camera_intrinsics=cam_K, baseline_x=0.0, depth_scale=1.0)

    print("-" * 78)
    print(f"Active Segmentation Mode: {state.seg_mode.upper()}")
    print("Controls: [q] Quit | [y] Toggle YOLO/Color | [s] Snapshot | [m] Mask | [d] Depth | [h] HUD")
    print("-" * 78)

    prev_time = time.time()

    try:
        while True:
            frames = pipeline.wait_for_frames(timeout_ms=5000)

            aligned_frames = align_to_color.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            color_img = np.asanyarray(color_frame.get_data())
            depth_img = np.asanyarray(depth_frame.get_data())  # uint16 in mm

            curr_time = time.time()
            fps_val = 1.0 / max(1e-4, curr_time - prev_time)
            prev_time = curr_time

            vis = process_and_render_frame(
                color_img=color_img,
                depth_img=depth_img,
                estimator=estimator,
                state=state,
                fps_val=fps_val,
                sample_label="Live",
            )

            cv2.imshow("Live Strawberry 6D Pose Estimation", vis)
            key = cv2.waitKey(1) & 0xFF
            if not handle_common_key(key, vis, state):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("\nRealSense pipeline closed cleanly.")


def run_simulated_stream(args: argparse.Namespace) -> None:
    """
    Simulation mode that plays demo frames in an interactive loop.
    Allows testing both color clustering and YOLO segmentation when no camera is connected.
    """
    print("=" * 78)
    print("      SIMULATED STREAM MODE (Playing Demo Sequence in Real-Time)")
    print("=" * 78)
    print(f"Reading frames from: {args.data_dir}")

    state = DemoRuntimeState(args)

    cam_k_path = os.path.join(args.data_dir, "cam_K.txt")
    cam_K = np.loadtxt(cam_k_path)
    estimator = StrawberryPoseEstimator(camera_intrinsics=cam_K, baseline_x=15.0)

    sample_names = ["s1", "s2", "s3", "s4"]
    sample_idx = 0

    print(f"Active Segmentation Mode: {state.seg_mode.upper()}")
    print("Controls: [q] Quit | [y] Toggle YOLO/Color | [SPACE] Next | [s] Snapshot | [m] Mask | [d] Depth | [h] HUD")
    print("-" * 78)

    prev_time = time.time()

    while True:
        name = sample_names[sample_idx]
        rgb = cv2.imread(os.path.join(args.data_dir, "rgb", f"{name}.png"))
        depth = np.load(os.path.join(args.data_dir, "depth", f"{name}.npy"))

        curr_time = time.time()
        fps_val = 1.0 / max(1e-4, curr_time - prev_time)
        prev_time = curr_time

        vis = process_and_render_frame(
            color_img=rgb,
            depth_img=depth,
            estimator=estimator,
            state=state,
            fps_val=fps_val,
            sample_label=f"Sim: {name}",
            mode_suffix=" (Sim)",
        )

        cv2.imshow("Live Strawberry 6D Pose Estimation", vis)

        key = cv2.waitKey(30) & 0xFF
        if key == ord(" "):
            sample_idx = (sample_idx + 1) % len(sample_names)
        elif not handle_common_key(key, vis, state):
            break

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time Strawberry 6D Pose Estimation (RealSense / Simulated)")
    parser.add_argument(
        "--seg_mode",
        type=str,
        choices=["color", "algorithmic", "yolo"],
        default="color",
        help="Segmentation backend: 'color'/'algorithmic' (red pixel clustering) or 'yolo' (semantic segmentation model)",
    )
    parser.add_argument(
        "--yolo_model",
        type=str,
        default=os.path.join("models", "strawberry_segmentation_best.onnx"),
        help="Path to YOLO segmentation ONNX model",
    )
    parser.add_argument("--conf_thresh", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--simulated", action="store_true", help="Force simulated stream from demo data sequence")
    parser.add_argument("--data_dir", type=str, default=os.path.join("data", "demo_data"), help="Data directory for simulated mode")
    parser.add_argument("--out_dir", type=str, default=os.path.join("outputs", "live_snapshots"), help="Folder to save snapshots")
    parser.add_argument("--width", type=int, default=640, help="Camera resolution width")
    parser.add_argument("--height", type=int, default=480, help="Camera resolution height")
    parser.add_argument("--fps", type=int, default=30, help="Camera frame rate")
    parser.add_argument("--min_depth", type=float, default=150.0, help="Min depth in mm")
    parser.add_argument("--max_depth", type=float, default=700.0, help="Max depth in mm")
    parser.add_argument("--min_area", type=int, default=300, help="Min pixel cluster area")
    parser.add_argument("--no_reject", action="store_true", help="Disable geometric outlier rejection")
    parser.add_argument("--no_split", action="store_true", help="Disable merged-instance splitting")
    args = parser.parse_args()

    devices = check_connected_realsense_devices()

    if args.simulated:
        run_simulated_stream(args)
    elif len(devices) > 0:
        print(f"Found {len(devices)} connected RealSense device(s):")
        for d in devices:
            print(f"  - {d}")
        run_live_realsense(args)
    else:
        print("\n" + "!" * 78)
        print("NOTICE: No physical Intel RealSense camera was detected.")
        print("Falling back to interactive simulated live streaming using demo dataset.")
        print("To run with your camera, plug in the RealSense USB 3.0 cable and re-run.")
        print("!" * 78 + "\n")
        run_simulated_stream(args)


if __name__ == "__main__":
    main()
