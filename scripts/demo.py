"""
Strawberry 6D Pose Estimation Demo
==================================

Runs 6D pose estimation on demo images in `data/demo_data/` and saves visualization
artifacts to `outputs/demo_output/`.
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

from strawberry_pose import StrawberryPoseEstimator


def rotation_matrix_to_euler_angles(R: np.ndarray) -> np.ndarray:
    """Computes roll, pitch, yaw in degrees (XYZ convention)."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0
    return np.degrees([x, y, z])


def main():
    parser = argparse.ArgumentParser(description="Strawberry 6D Pose Estimation Demo")
    parser.add_argument("--data_dir", type=str, default=os.path.join("data", "demo_data"), help="Path to demo data directory")
    parser.add_argument("--out_dir", type=str, default=os.path.join("outputs", "demo_output"), help="Output directory for visualizations")
    parser.add_argument("--baseline", type=float, default=15.0, help="Camera baseline in mm (15.0 for RealSense D435)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load Camera Intrinsics
    cam_k_path = os.path.join(args.data_dir, "cam_K.txt")
    if not os.path.exists(cam_k_path):
        raise FileNotFoundError(f"Could not find camera intrinsics at {cam_k_path}")
    cam_K = np.loadtxt(cam_k_path)

    print("=" * 78)
    print("           STRAWBERRY 6D POSE ESTIMATION DEMO")
    print("=" * 78)
    print(f"Loaded Camera Intrinsics K from: {cam_k_path}")
    print(f"  Fx = {cam_K[0, 0]:.2f}, Fy = {cam_K[1, 1]:.2f}, Cx = {cam_K[0, 2]:.2f}, Cy = {cam_K[1, 2]:.2f}")
    print(f"  Sensor Baseline Offset: {args.baseline} mm")
    print("-" * 78)

    estimator = StrawberryPoseEstimator(camera_intrinsics=cam_K, baseline_x=args.baseline)

    # 2. Find sample names
    rgb_files = sorted(glob.glob(os.path.join(args.data_dir, "rgb", "*.png")))
    sample_names = [os.path.splitext(os.path.basename(f))[0] for f in rgb_files]

    vis_images = []

    print(f"{'Sample':<8} | {'Pos (X, Y, Z) [mm]':<22} | {'Major Axis (+Z)':<20} | {'L x D [mm]':<14} | {'Euler (R,P,Y) [deg]':<20}")
    print("-" * 94)

    for name in sample_names:
        rgb_path = os.path.join(args.data_dir, "rgb", f"{name}.png")
        depth_path = os.path.join(args.data_dir, "depth", f"{name}.npy")
        mask_path = os.path.join(args.data_dir, "masks", f"{name}.png")

        if not os.path.exists(depth_path):
            depth_path = os.path.join(args.data_dir, "depth", f"{name}.png")

        rgb = cv2.imread(rgb_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if depth_path.endswith(".npy"):
            depth = np.load(depth_path)
        else:
            depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

        result = estimator.estimate_pose(depth_img=depth, mask_img=mask)

        if result is None:
            print(f"{name:<8} | FAILED TO ESTIMATE POSE")
            continue

        c = result.centroid_volumetric
        v = result.major_axis
        euler = rotation_matrix_to_euler_angles(result.rotation_matrix)

        pos_str = f"[{c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}]"
        axis_str = f"[{v[0]:+.2f}, {v[1]:+.2f}, {v[2]:+.2f}]"
        size_str = f"{result.length:.1f} x {result.diameter:.1f}"
        euler_str = f"[{euler[0]:.1f}, {euler[1]:.1f}, {euler[2]:.1f}]"

        print(f"{name:<8} | {pos_str:<22} | {axis_str:<20} | {size_str:<14} | {euler_str:<20}")

        # Render 3D bounding box and coordinate axes
        vis = estimator.draw_visualization(rgb, result, sample_label=name)
        out_path = os.path.join(args.out_dir, f"{name}_pose.png")
        cv2.imwrite(out_path, vis)
        vis_images.append(vis)

    # 3. Create a 2x2 comparison collage if 4 samples exist
    if len(vis_images) == 4:
        top_row = np.hstack([vis_images[0], vis_images[1]])
        bot_row = np.hstack([vis_images[2], vis_images[3]])
        collage = np.vstack([top_row, bot_row])
        collage_path = os.path.join(args.out_dir, "all_samples_grid.png")
        cv2.imwrite(collage_path, collage)
        print(f"\nSaved 2x2 collage to: {collage_path}")

    print(f"Individual visualization images saved to: {args.out_dir}/")
    print("=" * 94)


if __name__ == "__main__":
    main()

