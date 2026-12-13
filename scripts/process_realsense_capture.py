"""
Batch Strawberry Segmentation & 6D Pose Estimation on `data/realsense_capture/` Images
=====================================================================================

Processes all RGB (`rgb_*.png`) and aligned Depth (`depth_*.png`) image pairs in
`data/realsense_capture/` using the YOLO or algorithmic segmentation backend and 3D PCA pose
estimator, saving per-frame visualizations, a multi-frame summary grid, and an MP4 video.
"""

import os
import sys
import glob
import argparse
import numpy as np
import cv2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from strawberry_pose import (
    StrawberryPoseEstimator,
    YOLOStrawberrySegmenter,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO segmentation and 6D pose estimation on realsense_capture images")
    parser.add_argument("--capture_dir", type=str, default=os.path.join("data", "realsense_capture"), help="Directory containing rgb_*.png and depth_*.png")
    parser.add_argument("--out_dir", type=str, default=os.path.join("outputs", "realsense_capture_yolo"), help="Output directory for visualizations")
    parser.add_argument("--cam_k", type=str, default=os.path.join("data", "demo_data", "cam_K.txt"), help="Path to 3x3 camera intrinsics matrix")
    parser.add_argument("--seg_mode", type=str, choices=["yolo", "algorithmic", "color"], default="yolo",
                        help="Segmentation backend: 'yolo' or 'algorithmic'/'color' (HSV+LAB+depth clustering)")
    parser.add_argument("--yolo_model", type=str, default=os.path.join("models", "strawberry_segmentation_best.onnx"), help="Path to YOLO ONNX model")
    parser.add_argument("--conf_thresh", type=float, default=0.6, help="YOLO confidence threshold")
    parser.add_argument("--min_depth", type=float, default=100.0, help="Min depth in mm for foreground gating")
    parser.add_argument("--max_depth", type=float, default=800.0, help="Max depth in mm for foreground gating")
    parser.add_argument("--min_area", type=int, default=300, help="Minimum mask pixel area")
    parser.add_argument("--baseline", type=float, default=0.0, help="Depth-to-RGB baseline in mm (0.0 for aligned RealSense depth)")
    parser.add_argument("--no_reject", action="store_true", help="Disable geometric outlier rejection")
    parser.add_argument("--no_split", action="store_true", help="Disable merged-instance splitting")
    args = parser.parse_args()

    use_yolo = args.seg_mode == "yolo"
    frames_out_dir = os.path.join(args.out_dir, "frames")
    os.makedirs(frames_out_dir, exist_ok=True)

    cam_K = np.loadtxt(args.cam_k)
    estimator = StrawberryPoseEstimator(camera_intrinsics=cam_K, baseline_x=args.baseline, depth_scale=1.0)
    yolo = YOLOStrawberrySegmenter(model_path=args.yolo_model, conf_thresh=args.conf_thresh) if use_yolo else None

    rgb_files = sorted(glob.glob(os.path.join(args.capture_dir, "rgb_*.png")))
    depth_files = sorted(glob.glob(os.path.join(args.capture_dir, "depth_*.png")))

    if not rgb_files or len(rgb_files) != len(depth_files):
        raise RuntimeError(f"Expected matching rgb_*.png and depth_*.png files in {args.capture_dir}")

    mode_label = "YOLO" if use_yolo else "ALGORITHMIC (Color+Depth)"
    print("=" * 88)
    print(f"       REALSENSE CAPTURE: {mode_label} SEGMENTATION & 6D POSE ESTIMATION")
    print("=" * 88)
    print(f"Input directory : {args.capture_dir} ({len(rgb_files)} image pairs)")
    if use_yolo:
        print(f"YOLO model      : {args.yolo_model} (conf >= {args.conf_thresh})")
    print(f"Depth gating    : [{args.min_depth:.0f}, {args.max_depth:.0f}] mm | Baseline: {args.baseline:.1f} mm | Split merged: {not args.no_split}")
    print("-" * 88)

    all_vis = []
    total_raw = 0
    total_valid = 0
    total_rejected = 0
    sample_grid_indices = [0, 8, 16, 24, 35, 45, 55, 63, 70]
    grid_frames = []

    for idx, (rgb_path, depth_path) in enumerate(zip(rgb_files, depth_files)):
        rgb = cv2.imread(rgb_path)
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        frame_name = os.path.splitext(os.path.basename(rgb_path))[0]

        if use_yolo and yolo is not None:
            raw_instances = yolo.segment(
                rgb_img=rgb,
                depth_img=depth,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                min_area=args.min_area,
                split_merged=not args.no_split,
            )
        else:
            raw_instances = estimator.segment_strawberries_color(
                rgb_img=rgb,
                depth_img=depth,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                min_area=args.min_area,
                split_merged=not args.no_split,
            )

        valid_instances, valid_poses, rejected = estimator.estimate_batch(
            depth_img=depth,
            instances=raw_instances,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            reject_outliers=not args.no_reject,
        )

        total_raw += len(raw_instances)
        total_valid += len(valid_instances)
        total_rejected += len(rejected)

        if valid_instances:
            vis = estimator.draw_multi_instance_visualization(
                rgb_img=rgb,
                instances=valid_instances,
                poses=valid_poses,
                axis_length=30.0,
                show_hud=True,
                sample_label=frame_name,
                rejected_count=len(rejected),
            )
            h, w = vis.shape[:2]
            mask_pip = estimator.build_labeled_mask_pip(
                instances=valid_instances,
                frame_shape=(h, w),
                pip_size=(160, 120),
                title="YOLO Masks" if use_yolo else "Algo Masks",
            )
            vis[h - 130:h - 10, w - 170:w - 10] = mask_pip
        else:
            vis = rgb.copy()
            cv2.putText(vis, f"{frame_name}: No Valid Strawberry ({len(rejected)} rejected)", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)

        out_path = os.path.join(frames_out_dir, f"{frame_name}_pose.png")
        cv2.imwrite(out_path, vis)
        all_vis.append(vis)

        if idx in sample_grid_indices:
            grid_frames.append(vis)

        if idx % 10 == 0 or idx == len(rgb_files) - 1 or idx == 35:
            if valid_poses:
                primary = valid_poses[0]
                c = primary.centroid_volumetric
                v = primary.major_axis
                print(
                    f"{frame_name:<10} | valid={len(valid_instances):<2} rej={len(rejected):<2} | #0 area={primary.area_px:<5}px "
                    f"conf={primary.confidence:.2f} | Pos=[{c[0]:>5.1f}, {c[1]:>5.1f}, {c[2]:>5.1f}]mm "
                    f"| +Z=[{v[0]:+.2f}, {v[1]:+.2f}, {v[2]:+.2f}] | LxD={primary.length:.1f}x{primary.diameter:.1f}mm"
                )
            else:
                print(f"{frame_name:<10} | valid=0  rej={len(rejected):<2} | No valid pose")

    # Save 3x3 summary collage
    if len(grid_frames) == 9:
        rows = [np.hstack(grid_frames[r * 3:(r + 1) * 3]) for r in range(3)]
        grid = np.vstack(rows)
        grid_path = os.path.join(args.out_dir, "summary_grid.png")
        cv2.imwrite(grid_path, grid)
        print(f"\nSaved 3x3 summary grid to: {grid_path}")

    # Save MP4 video sequence
    if all_vis:
        h, w = all_vis[0].shape[:2]
        video_path = os.path.join(args.out_dir, "capture_pose.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(video_path, fourcc, 10.0, (w, h))
        for frame in all_vis:
            writer.write(frame)
        writer.release()
        print(f"Saved sequence video to  : {video_path}")

    print("-" * 88)
    print(f"Processed {len(rgb_files)} frames | Raw foreground: {total_raw} | Valid poses: {total_valid} | Outliers rejected: {total_rejected}")
    print(f"Per-frame PNGs saved in: {frames_out_dir}/")
    print("=" * 88)


if __name__ == "__main__":
    main()
