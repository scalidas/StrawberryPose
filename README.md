# Strawberry 6D Pose Estimation

Semi-algorithmic 6D pose estimation (3D Position + 3D Orientation) and 3D Oriented Bounding Box (OBB) fitting for strawberries from RGB-D images.

---

## 📁 Repository Structure

```text
StrawberryPose/
├── strawberry_pose.py          # Core 6D pose estimation, PCA, segmentation & splitting library
├── requirements.txt            # Python dependencies
├── README.md
├── scripts/
│   ├── demo.py                 # Static demo on sample RGB-D images
│   ├── live_realsense_demo.py  # Real-time RealSense streaming demo (YOLO & algorithmic)
│   ├── process_realsense_capture.py  # Batch processor for recorded RGB-D image sequences
│   └── realsense_recording.py  # RealSense RGB-D & .db3 recording utility
├── models/                     # Pretrained YOLO segmentation weights (.onnx / .pt)
├── data/
│   ├── demo_data/              # Curated 4-sample RGB-D + mask dataset (tracked)
│   └── realsense_capture/      # Full RealSense capture sessions (gitignored)
└── outputs/                    # Generated 3D box renders, grids & MP4s (gitignored)
```

---

## 🍓 How the Pipeline Works

1. **Depth Deprojection & Sensor Baseline Compensation:**
   - Deprojects depth pixels into 3D camera coordinates using the camera intrinsic matrix $K$.
   - Automatically handles the horizontal stereo baseline offset between the RealSense depth sensor (left IR) and RGB sensor ($+15.0\text{ mm}$ along $X$), reprojecting depth points to accurately align with the RGB semantic mask.
2. **Foreground Isolation & Outlier Filtering:**
   - Filters background table/wall surfaces and depth noise using median absolute deviation (MAD) filtering.
3. **3D Principal Component Analysis (PCA):**
   - Computes the covariance of the strawberry surface point cloud. The largest eigenvector provides the strawberry's major elongation axis.
4. **Stem vs. Tip Disambiguation:**
   - Slices the point cloud along the major axis.
   - Evaluates the cross-sectional radius profile (a cone is wider at the calyx/stem shoulders and tapers towards the apex tip) combined with vertical frame posture to assign the $+Z$ axis pointing towards the **stem**.
5. **Volumetric Centroid Offset:**
   - Estimates the strawberry diameter $D$ and length $L$.
   - Shifts the visible surface point cloud centroid inward by the estimated radius $r = D/2$ along the camera line of sight to approximate the true volumetric center.
6. **Orthonormal Frame (SO(3)) Construction:**
   - $+Z_{obj}$: Major axis pointing towards the stem.
   - $+Y_{obj}$: Perpendicular to $+Z_{obj}$ and oriented closest to the camera 'up' vector (camera $-Y$).
   - $+X_{obj}$: Computed as $+Y_{obj} \times +Z_{obj}$ for a right-handed coordinate frame.
7. **3D Oriented Bounding Box (OBB) & 2D Projection:**
   - Defines the 8 3D box corners $(\pm D/2, \pm D/2, \pm L/2)$ in the object coordinate frame.
   - Transforms corners into the camera frame and projects them onto the RGB image.
   - Color-codes the **Stem Face** (Green), **Tip Face** (Orange), and **Pillars** (Yellow/Cyan), and renders local 3D coordinate axes (RGB = XYZ).

---

## 📹 Real-Time Live RealSense Streaming

A dedicated live demo script [`scripts/live_realsense_demo.py`](file:///c:/Users/calid/OneDrive/Documents/Purdue/Senior/research/StrawberryPose/scripts/live_realsense_demo.py) streams directly from an Intel RealSense camera (D415, D435, D435i, D455) and performs 6D pose estimation in real time.

### Segmentation Backends, Splitting & Instance Prioritization
You can choose between two segmentation backends (`--seg_mode algorithmic` / `color` or `--seg_mode yolo`) and switch dynamically at runtime in the live demo with the `y` key:
1. **YOLO Semantic Segmentation (`--seg_mode yolo`)**: Runs [`models/strawberry_segmentation_best.onnx`](file:///c:/Users/calid/OneDrive/Documents/Purdue/Senior/research/StrawberryPose/models/strawberry_segmentation_best.onnx) via OpenCV DNN for instance masks and confidence scores.
2. **Algorithmic Color + Depth Clustering (`--seg_mode algorithmic` or `--seg_mode color`)**: Combines normalized red chromaticity ($r = R / (R+G+B)$), CIELAB $a^*$, HSV saturation, depth gating, and green calyx aggregation without a neural network.

Both backends include **merged-instance splitting** (bimodal foreground depth separation + distance-transform watershed, disable with `--no_split`) and **geometric outlier rejection** (dimension, PCA elongation, viewing-angle, inlier-ratio, and contour solidity checks, disable with `--no_reject`). Valid strawberry instances are sorted in **descending order of visible mask surface area**, labeled `#0`, `#1`, `#2`, ... directly on the image and PIP mask overlay.

### Running Live with RealSense
Plug your RealSense camera into a USB 3.0 port and execute:

```powershell
# Using YOLO semantic segmentation:
.\venv\Scripts\python.exe scripts\live_realsense_demo.py --seg_mode yolo

# Using algorithmic color+depth segmentation:
.\venv\Scripts\python.exe scripts\live_realsense_demo.py --seg_mode algorithmic
```

### Batch Processing `data/realsense_capture/` Images
```powershell
# YOLO segmentation (default):
.\venv\Scripts\python.exe scripts\process_realsense_capture.py --seg_mode yolo

# Algorithmic segmentation:
.\venv\Scripts\python.exe scripts\process_realsense_capture.py --seg_mode algorithmic --out_dir outputs\realsense_capture_algo
```

### Interactive Controls
- `q` / `ESC`: Exit demo
- `y`: Toggle segmentation mode (`YOLO` vs. `ALGORITHMIC/COLOR`)
- `r`: Toggle geometric outlier rejection (`ON` / `OFF`)
- `s`: Save snapshot of current RGB image with 3D pose overlay to `outputs/live_snapshots/`
- `m`: Toggle labeled segmentation mask Picture-in-Picture (PIP)
- `d`: Toggle colorized depth map PIP
- `h`: Toggle telemetry HUD
- `SPACE` *(simulated mode)*: Advance to next demo sample

*Note: If no physical camera is detected, the script automatically falls back to an interactive simulated loop over the demo dataset.*

---

## 🚀 Running the Static Demo

Activate your environment and run:

```bash
.\venv\Scripts\python.exe scripts\demo.py
```

### Options
- `--data_dir`: Path to folder containing `cam_K.txt`, `rgb/`, `depth/`, and `masks/` (default: `data/demo_data`).
- `--out_dir`: Directory to save visualization images (default: `outputs/demo_output`).
- `--baseline`: Horizontal camera baseline offset in mm (default: `15.0`). Set to `0.0` if depth is already pre-aligned to color.

Outputs are saved in `outputs/demo_output/`:
- `s1_pose.png`, `s2_pose.png`, `s3_pose.png`, `s4_pose.png`
- `all_samples_grid.png` (2x2 comparison grid)

---

## 🐍 Python API Usage

```python
import numpy as np
import cv2
from strawberry_pose import StrawberryPoseEstimator

# 1. Load Camera Intrinsics
K = np.loadtxt("data/demo_data/cam_K.txt")

# 2. Instantiate Estimator
estimator = StrawberryPoseEstimator(camera_intrinsics=K, baseline_x=15.0)

# 3. Estimate Pose
rgb = cv2.imread("data/demo_data/rgb/s1.png")
depth = np.load("data/demo_data/depth/s1.npy")  # uint16 (mm)
mask = cv2.imread("data/demo_data/masks/s1.png", cv2.IMREAD_GRAYSCALE)

result = estimator.estimate_pose(depth_img=depth, mask_img=mask)

if result is not None:
    print("Volumetric Centroid [X, Y, Z] (mm):", result.centroid_volumetric)
    print("Stem Axis (+Z):", result.major_axis)
    print("Rotation Matrix R (3x3):\n", result.rotation_matrix)
    print(f"Dimensions: Length = {result.length:.1f} mm, Diameter = {result.diameter:.1f} mm")

    # 4. Draw 3D Box & Axes Visualization
    vis_img = estimator.draw_visualization(rgb, result, sample_label="s1")
    cv2.imwrite("output.png", vis_img)
```

