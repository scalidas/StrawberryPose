"""
6D Pose Estimation for Strawberries from RGB-D Images
=====================================================

This module provides an algorithmic pipeline to estimate the 6D pose (3D position + 3D orientation)
and 3D Oriented Bounding Box (OBB) of strawberries using depth deprojection and 3D PCA.

Conventions:
- Camera Coordinate System: Standard OpenCV camera frame (X right, Y down, Z forward).
- Object Coordinate System:
    - +Z axis: Points along the strawberry's major axis towards the STEM.
    - -Z axis: Points towards the TIP (apex).
    - +Y axis: Perpendicular to +Z, oriented closest to the camera 'up' vector (camera -Y).
    - +X axis: Orthonormal completion (+X = +Y x +Z) to form a right-handed SO(3) frame.
- Centroid: Volumetric centroid estimated by shifting visible surface point cloud inward
            by the estimated radius (D / 2) along the camera line of sight.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List
import os
import numpy as np
import cv2


# Distinct BGR palette for labeling multiple strawberry instances (#0, #1, #2, ...)
INSTANCE_COLORS: List[Tuple[int, int, int]] = [
    (0, 255, 0),     # #0: Bright Green (highest area / primary)
    (0, 215, 255),   # #1: Gold / Yellow
    (255, 180, 0),   # #2: Cyan-Blue
    (255, 0, 255),   # #3: Magenta
    (0, 128, 255),   # #4: Orange
    (200, 255, 100), # #5: Mint
]


@dataclass
class StrawberryInstance:
    """Holds an individual segmented strawberry instance prioritized by surface area."""
    index: int                         # 0-based priority index (0 = largest surface area)
    mask: np.ndarray                   # Binary mask (uint8, 0 or 255)
    area_px: int                       # Visible mask surface area in pixels
    confidence: float                  # Detection confidence (1.0 for color clustering)
    bbox: Tuple[int, int, int, int]    # (x, y, w, h) bounding box in pixel coordinates
    centroid_2d: Tuple[float, float]   # (cx, cy) 2D mask centroid in pixel coordinates
    solidity: float = 1.0              # Contour area / convex hull area (occlusion indicator)


@dataclass
class PoseFilterConfig:
    """Geometric thresholds for rejecting occluded, mis-oriented, or non-strawberry masks."""
    min_length: float = 22.0           # Min strawberry length (mm)
    max_length: float = 82.0           # Max strawberry length (mm) - rejects merged berries / hand
    min_diameter: float = 16.0         # Min diameter (mm) - rejects thin stems / slivers
    max_diameter: float = 52.0         # Max diameter (mm) - rejects hand / merged clusters
    min_elongation: float = 1.08       # Min PCA lambda_1 / lambda_2 - rejects isotropic caps
    max_elongation: float = 10.0       # Max PCA lambda_1 / lambda_2 - rejects thin stems
    min_inlier_ratio: float = 0.65     # Min depth MAD inlier fraction - rejects foreground occlusion
    max_view_cos: float = 0.85         # Max |z_obj . view_dir| - rejects head-on orientation (<~32 deg)
    min_solidity: float = 0.70         # Min 2D mask solidity - rejects notched/split occlusions


@dataclass
class StrawberryPoseResult:
    """Holds 6D pose estimation outputs and geometric metadata."""
    centroid_surface: np.ndarray       # [X, Y, Z] in mm (visible surface center)
    centroid_volumetric: np.ndarray    # [X, Y, Z] in mm (inward-shifted volumetric center)
    rotation_matrix: np.ndarray        # 3x3 rotation matrix R in SO(3) [x_obj, y_obj, z_obj]
    major_axis: np.ndarray             # Unit vector along +Z (stem direction)
    length: float                      # Strawberry length (mm)
    diameter: float                    # Strawberry diameter (mm)
    corners_3d: np.ndarray             # 8x3 array of 3D bounding box corners in camera frame (mm)
    corners_2d: np.ndarray             # 8x2 array of projected 2D corners in pixel space
    points_3d: np.ndarray              # Nx3 point cloud on the strawberry surface (mm)
    instance_index: int = 0            # Priority index (0 = largest area)
    area_px: int = 0                   # Mask pixel area
    confidence: float = 1.0            # Segmentation confidence
    elongation_ratio: float = 0.0      # PCA lambda_1 / lambda_2 (useful for occlusion/head-on check)
    inlier_ratio: float = 1.0          # Fraction of 3D mask points surviving MAD depth outlier check
    view_cos: float = 0.0              # |z_obj . view_dir| (1.0 = pointing straight at camera)
    solidity: float = 1.0              # 2D mask solidity (area / convex_hull_area)


def _compute_roi_solidity(roi_u8: np.ndarray) -> float:
    """Computes 2D contour solidity (area / convex_hull_area) inside a binary uint8 ROI."""
    cnts, _ = cv2.findContours(roi_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 1.0
    main_cnt = max(cnts, key=cv2.contourArea)
    c_area = cv2.contourArea(main_cnt)
    hull_area = cv2.contourArea(cv2.convexHull(main_cnt))
    return float(c_area / hull_area) if hull_area > 1.0 else 1.0


def _split_merged_roi(
    roi_u8: np.ndarray,
    depth_roi: Optional[np.ndarray] = None,
    min_area: int = 300,
    min_depth: float = 100.0,
    max_depth: float = 800.0,
    depth_scale: float = 1.0,
) -> List[Tuple[np.ndarray, int, int, int, int]]:
    """
    Splits a candidate binary ROI mask that may contain multiple merged strawberries.
    Uses:
      1) Bimodal foreground depth histogram separation (for front/back overlapping berries),
      2) Distance-transform peak detection + valley check + lossless watershed (for side-by-side touching berries).

    Returns list of `(sub_u8, rx, ry, rw, rh)` tuples relative to `roi_u8`.
    """
    candidates: List[np.ndarray] = [roi_u8]

    # 1. Bimodal foreground depth separation
    if depth_roi is not None and np.count_nonzero(roi_u8) >= 2 * min_area:
        z = depth_roi.astype(np.float32) * depth_scale
        fg_mask = (roi_u8 > 0) & (z >= min_depth) & (z <= max_depth)
        z_fg = z[fg_mask]
        if len(z_fg) >= 2 * min_area:
            z_lo, z_hi = float(z_fg.min()), float(z_fg.max())
            if z_hi - z_lo >= 35.0:
                bins = np.arange(z_lo, z_hi + 12.0, 10.0)
                hist, edges = np.histogram(z_fg, bins=bins)
                smooth_h = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
                peaks_idx = [
                    i for i in range(1, len(smooth_h) - 1)
                    if smooth_h[i] >= smooth_h[i - 1]
                    and smooth_h[i] >= smooth_h[i + 1]
                    and np.sum(hist[max(0, i - 1):min(len(hist), i + 2)]) >= min_area * 0.8
                ]
                if len(peaks_idx) >= 2:
                    peaks_idx.sort(key=lambda i: smooth_h[i], reverse=True)
                    p0 = peaks_idx[0]
                    p1 = next((p for p in peaks_idx[1:] if abs(p - p0) >= 3), None)
                    if p1 is not None:
                        lo_p, hi_p = min(p0, p1), max(p0, p1)
                        valley_bin = lo_p + 1 + int(np.argmin(smooth_h[lo_p + 1:hi_p]))
                        if smooth_h[valley_bin] < 0.35 * min(smooth_h[lo_p], smooth_h[hi_p]):
                            z_split = 0.5 * (edges[valley_bin] + edges[valley_bin + 1])
                            m_front = ((roi_u8 > 0) & (z >= min_depth) & (z < z_split)).astype(np.uint8) * 255
                            m_back = ((roi_u8 > 0) & (z >= z_split) & (z <= max_depth)).astype(np.uint8) * 255
                            new_cands: List[np.ndarray] = []
                            for m_sub in (m_front, m_back):
                                nl, lbs, sts, _ = cv2.connectedComponentsWithStats(m_sub)
                                for ci in range(1, nl):
                                    if sts[ci, cv2.CC_STAT_AREA] >= min_area:
                                        new_cands.append((lbs == ci).astype(np.uint8) * 255)
                            if len(new_cands) >= 2:
                                candidates = new_cands

    # 2. Distance-transform watershed for touching side-by-side berries
    results: List[Tuple[np.ndarray, int, int, int, int]] = []
    for cand in candidates:
        area = int(np.count_nonzero(cand))
        if area < min_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cand)
        if bw <= 0 or bh <= 0:
            continue
        sub = cand[by:by + bh, bx:bx + bw]
        solid = _compute_roi_solidity(sub)

        if area >= 5500 or solid < 0.84:
            dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
            dist_s = cv2.GaussianBlur(dist, (9, 9), 2.0)
            max_d = float(dist_s.max())
            if max_d >= 10.0:
                local_max = (dist_s == cv2.dilate(dist_s, np.ones((21, 21), np.uint8))) & (
                    dist_s >= max(10.0, 0.45 * max_d)
                )
                py, px = np.where(local_max)
                order = np.argsort(dist_s[py, px])[::-1]
                peaks = [(int(px[o]), int(py[o]), float(dist_s[py[o], px[o]])) for o in order]
                kept_peaks = []
                for p in peaks:
                    ok_sep = True
                    for kp in kept_peaks:
                        d_pix = float(np.hypot(p[0] - kp[0], p[1] - kp[1]))
                        if d_pix < 24.0:
                            ok_sep = False
                            break
                        ts = np.linspace(0.0, 1.0, max(10, int(d_pix)))
                        xs = np.round(p[0] + ts * (kp[0] - p[0])).astype(int)
                        ys = np.round(p[1] + ts * (kp[1] - p[1])).astype(int)
                        valley = float(dist_s[ys, xs].min())
                        min_pk = min(p[2], kp[2])
                        # Reject split unless there is a clear waist/neck between peaks
                        is_neck = valley < 0.78 * min_pk or (d_pix >= 1.9 * min_pk and valley < 0.88 * min_pk)
                        if not is_neck:
                            ok_sep = False
                            break
                    if ok_sep:
                        kept_peaks.append(p)

                if len(kept_peaks) >= 2:
                    relief = np.clip(255.0 * (1.0 - dist_s / (max_d + 1e-5)), 0, 255).astype(np.uint8)
                    relief[sub == 0] = 255
                    relief_bgr = cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR)
                    markers = np.zeros(sub.shape, dtype=np.int32)
                    for idx_p, (px_i, py_i, _) in enumerate(kept_peaks, start=2):
                        cv2.circle(markers, (px_i, py_i), 3, idx_p, -1)
                    cv2.watershed(relief_bgr, markers)
                    for idx_p in range(2, 2 + len(kept_peaks)):
                        split_part = ((markers == idx_p) & (sub > 0)).astype(np.uint8) * 255
                        if np.count_nonzero(split_part) >= min_area:
                            sbx, sby, sbw, sbh = cv2.boundingRect(split_part)
                            if sbw > 0 and sbh > 0:
                                results.append((split_part[sby:sby + sbh, sbx:sbx + sbw], bx + sbx, by + sby, sbw, sbh))
                    continue

        results.append((sub, bx, by, bw, bh))

    return results


def _append_roi_instances(
    out_list: List[StrawberryInstance],
    roi_u8: np.ndarray,
    ox: int,
    oy: int,
    orig_shape: Tuple[int, int],
    confidence: float,
    depth_img: Optional[np.ndarray],
    min_depth: float,
    max_depth: float,
    min_area: int,
    depth_scale: float,
    split_merged: bool,
) -> None:
    """Optionally splits a merged ROI mask and appends StrawberryInstance entries to `out_list`."""
    orig_h, orig_w = orig_shape
    rh, rw = roi_u8.shape[:2]
    depth_roi = depth_img[oy:oy + rh, ox:ox + rw] if depth_img is not None else None

    if split_merged:
        parts = _split_merged_roi(
            roi_u8=roi_u8,
            depth_roi=depth_roi,
            min_area=min_area,
            min_depth=min_depth,
            max_depth=max_depth,
            depth_scale=depth_scale,
        )
    else:
        bx, by, bw, bh = cv2.boundingRect(roi_u8)
        parts = [(roi_u8[by:by + bh, bx:bx + bw], bx, by, bw, bh)] if bw > 0 and bh > 0 else []

    for sub_u8, rx, ry, rw_s, rh_s in parts:
        area_px = int(np.count_nonzero(sub_u8))
        if area_px < min_area:
            continue
        ax, ay = ox + rx, oy + ry

        # Depth gating per split part when depth is aligned/available
        if depth_img is not None:
            d_vals = depth_img[ay:ay + rh_s, ax:ax + rw_s][sub_u8 > 0].astype(np.float32) * depth_scale
            d_valid = d_vals[d_vals > 0]
            if len(d_valid) >= 20:
                med_depth = float(np.median(d_valid))
                if med_depth < min_depth or med_depth > max_depth:
                    continue

        full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        full_mask[ay:ay + rh_s, ax:ax + rw_s] = sub_u8

        ys_r, xs_r = np.where(sub_u8 > 0)
        centroid_2d = (float(ax + np.mean(xs_r)), float(ay + np.mean(ys_r)))
        solidity = _compute_roi_solidity(sub_u8)

        out_list.append(
            StrawberryInstance(
                index=-1,
                mask=full_mask,
                area_px=area_px,
                confidence=confidence,
                bbox=(ax, ay, rw_s, rh_s),
                centroid_2d=centroid_2d,
                solidity=solidity,
            )
        )


def _deduplicate_and_prioritize_instances(
    instances: List[StrawberryInstance],
    overlap_thresh: float = 0.60,
) -> List[StrawberryInstance]:
    """
    Removes mask-level duplicate detections (e.g., when a split component overlaps
    a higher-confidence single detection), then sorts descending by surface area (#0 = largest).
    """
    if len(instances) > 1:
        # Prefer higher confidence first, then smaller/tighter mask if confidence matches
        ordered = sorted(instances, key=lambda inst: (inst.confidence, -inst.area_px), reverse=True)
        kept: List[StrawberryInstance] = []
        for cand in ordered:
            cx, cy, cw, ch = cand.bbox
            is_dup = False
            for prev in kept:
                px, py, pw, ph = prev.bbox
                ix1 = max(cx, px)
                iy1 = max(cy, py)
                ix2 = min(cx + cw, px + pw)
                iy2 = min(cy + ch, py + ph)
                if ix2 > ix1 and iy2 > iy1:
                    inter = np.count_nonzero(
                        (cand.mask[iy1:iy2, ix1:ix2] > 0) & (prev.mask[iy1:iy2, ix1:ix2] > 0)
                    )
                    if inter / float(max(1, min(cand.area_px, prev.area_px))) > overlap_thresh:
                        is_dup = True
                        break
            if not is_dup:
                kept.append(cand)
        instances = kept

    instances.sort(key=lambda inst: inst.area_px, reverse=True)
    for idx, inst in enumerate(instances):
        inst.index = idx
    return instances


class YOLOStrawberrySegmenter:
    """
    Semantic/instance segmentation for strawberries using a YOLOv8/YOLOv11-seg ONNX model
    via OpenCV DNN (no PyTorch/Ultralytics runtime required).
    """

    def __init__(
        self,
        model_path: str = "models/strawberry_segmentation_best.onnx",
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        mask_thresh: float = 0.5,
        input_size: Tuple[int, int] = (640, 640),
    ):
        if not os.path.exists(model_path):
            repo_rel = os.path.join(os.path.dirname(os.path.abspath(__file__)), model_path)
            if os.path.exists(repo_rel):
                model_path = repo_rel
            else:
                raise FileNotFoundError(f"YOLO segmentation model not found: {model_path}")

        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.mask_thresh = mask_thresh
        self.input_size = input_size  # (width, height)

        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.out_names = self.net.getUnconnectedOutLayersNames()

    @staticmethod
    def _letterbox(
        img: np.ndarray,
        new_shape: Tuple[int, int] = (640, 640),
        color: Tuple[int, int, int] = (114, 114, 114),
    ) -> Tuple[np.ndarray, float, Tuple[int, int], Tuple[int, int]]:
        """Resizes and pads image while preserving aspect ratio (matching Ultralytics)."""
        h, w = img.shape[:2]
        r = min(new_shape[1] / h, new_shape[0] / w)
        new_unpad = (int(round(w * r)), int(round(h * r)))
        dw = (new_shape[0] - new_unpad[0]) / 2.0
        dh = (new_shape[1] - new_unpad[1]) / 2.0

        if (w, h) != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return padded, r, (left, top), new_unpad

    def segment(
        self,
        rgb_img: np.ndarray,
        depth_img: Optional[np.ndarray] = None,
        min_depth: float = 100.0,
        max_depth: float = 800.0,
        min_area: int = 200,
        depth_scale: float = 1.0,
        split_merged: bool = True,
    ) -> List[StrawberryInstance]:
        """
        Runs YOLO instance segmentation, optionally splits merged berries using depth
        and distance-transform watershed, and returns instances sorted by surface area
        descending (index 0 = largest area).
        """
        orig_h, orig_w = rgb_img.shape[:2]
        in_w, in_h = self.input_size

        lb, ratio, (pad_w, pad_h), (unpad_w, unpad_h) = self._letterbox(rgb_img, (in_w, in_h))
        blob = cv2.dnn.blobFromImage(lb, 1.0 / 255.0, (in_w, in_h), swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.out_names)

        # Handle output order regardless of ONNX node naming
        if len(outputs[0].shape) == 3:
            preds, protos = outputs[0], outputs[1]
        else:
            protos, preds = outputs[0], outputs[1]

        # preds: (1, 4 + num_classes + num_protos, num_anchors) -> (num_anchors, C)
        preds = preds[0].T
        num_protos = protos.shape[1]
        num_classes = preds.shape[1] - 4 - num_protos

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:4 + num_classes]
        scores = np.max(class_scores, axis=1) if num_classes > 1 else class_scores[:, 0]
        mask_coefs = preds[:, 4 + num_classes:]

        keep = scores >= self.conf_thresh
        if not np.any(keep):
            return []

        boxes_cxcywh = boxes_cxcywh[keep]
        scores = scores[keep]
        mask_coefs = mask_coefs[keep]

        # Convert cx, cy, w, h -> top-left x, y, w, h for NMS
        xywh = boxes_cxcywh.copy()
        xywh[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5
        xywh[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5

        nms_indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf_thresh, self.iou_thresh)
        if len(nms_indices) == 0:
            return []

        kept_idx = np.array(nms_indices).flatten()
        proto_flat = protos[0].reshape(num_protos, -1)
        proto_h, proto_w = protos.shape[2], protos.shape[3]

        # Vectorized linear combination of mask coefficients and prototypes
        logits = mask_coefs[kept_idx] @ proto_flat
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        probs = probs.reshape(-1, proto_h, proto_w).astype(np.float32)

        sx = proto_w / float(in_w)
        sy = proto_h / float(in_h)
        scale_x = sx * ratio
        scale_y = sy * ratio

        raw_instances: List[StrawberryInstance] = []

        for k, det_i in enumerate(kept_idx):
            x1_lb, y1_lb, bw_lb, bh_lb = xywh[det_i]
            ox1 = max(0, int(np.floor((x1_lb - pad_w) / ratio)))
            oy1 = max(0, int(np.floor((y1_lb - pad_h) / ratio)))
            ox2 = min(orig_w, int(np.ceil((x1_lb + bw_lb - pad_w) / ratio)))
            oy2 = min(orig_h, int(np.ceil((y1_lb + bh_lb - pad_h) / ratio)))
            rw, rh = ox2 - ox1, oy2 - oy1
            if rw <= 0 or rh <= 0:
                continue

            # Direct inverse-affine warp from 160x160 prototype space to the ROI (rw, rh)
            M = np.array([
                [scale_x, 0.0, scale_x * (ox1 + 0.5) + pad_w * sx - 0.5],
                [0.0, scale_y, scale_y * (oy1 + 0.5) + pad_h * sy - 0.5],
            ], dtype=np.float32)
            roi_prob = cv2.warpAffine(
                probs[k],
                M,
                (rw, rh),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            roi_bool = roi_prob >= self.mask_thresh
            area_px = int(np.count_nonzero(roi_bool))
            if area_px < min_area:
                continue

            roi_u8 = roi_bool.astype(np.uint8) * 255
            _append_roi_instances(
                out_list=raw_instances,
                roi_u8=roi_u8,
                ox=ox1,
                oy=oy1,
                orig_shape=(orig_h, orig_w),
                confidence=float(scores[det_i]),
                depth_img=depth_img,
                min_depth=min_depth,
                max_depth=max_depth,
                min_area=min_area,
                depth_scale=depth_scale,
                split_merged=split_merged,
            )

        return _deduplicate_and_prioritize_instances(raw_instances)


class StrawberryPoseEstimator:
    """
    Algorithmic 6D pose estimator for strawberries.
    """

    def __init__(
        self,
        camera_intrinsics: np.ndarray,
        baseline_x: float = 15.0,
        depth_scale: float = 1.0,  # 1.0 if depth in mm, 1000.0 if depth in meters
    ):
        """
        Args:
            camera_intrinsics: 3x3 camera matrix K [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
            baseline_x: Horizontal offset (mm) between depth sensor (left IR) and RGB sensor.
                        For unaligned Intel RealSense D435 streams, this is ~15.0 mm.
                        Set to 0.0 if depth is already registered/aligned to RGB.
            depth_scale: Multiplier to convert depth values into millimeters (default 1.0 for uint16 mm).
        """
        self.K = np.array(camera_intrinsics, dtype=np.float64)
        self.fx = self.K[0, 0]
        self.fy = self.K[1, 1]
        self.cx = self.K[0, 2]
        self.cy = self.K[1, 2]
        self.baseline_x = baseline_x
        self.depth_scale = depth_scale

    def segment_strawberries_color(
        self,
        rgb_img: np.ndarray,
        depth_img: Optional[np.ndarray] = None,
        min_depth: float = 150.0,
        max_depth: float = 750.0,
        min_area: int = 400,
        split_merged: bool = True,
    ) -> List[StrawberryInstance]:
        """
        Algorithmic strawberry segmentation using HSV + LAB + Normalized Redness clustering,
        green calyx inclusion, depth gating, and merged-instance splitting.
        Instances are sorted by mask surface area descending (index 0 = largest area).
        """
        orig_h, orig_w = rgb_img.shape[:2]

        # 1. Color feature extraction
        b = rgb_img[:, :, 0].astype(np.float32)
        g = rgb_img[:, :, 1].astype(np.float32)
        r = rgb_img[:, :, 2].astype(np.float32)

        total = r + g + b + 1e-5
        r_norm = r / total

        hsv = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2LAB)

        # Strawberry red has high red chromaticity, distinct LAB a* (redness), and high saturation
        is_red = (r_norm > 0.45) & (lab[:, :, 1] > 145) & (hsv[:, :, 1] > 75) & (r > 40)

        # Pixel-level depth gating when depth is aligned to color (baseline == 0)
        use_aligned_depth_gate = depth_img is not None and abs(self.baseline_x) < 1e-6
        if use_aligned_depth_gate:
            depth_mm = depth_img.astype(np.float32) * self.depth_scale
            in_range = (depth_mm >= min_depth) & (depth_mm <= max_depth)
            is_red = is_red & in_range

        # 2. Morphological cleanup of red seeds/body
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean_red = cv2.morphologyEx(is_red.astype(np.uint8), cv2.MORPH_OPEN, kernel_open)

        # 3. Connected component clustering
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_red)
        if num_labels <= 1:
            return []

        valid_indices = [
            i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= min_area
        ]
        if not valid_indices:
            return []

        is_green = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 35)
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        raw_instances: List[StrawberryInstance] = []
        pad = 8

        for comp_idx in valid_indices:
            bx, by, bw, bh = [int(v) for v in stats[comp_idx, :4]]
            rx0 = max(0, bx - pad)
            ry0 = max(0, by - pad)
            rx1 = min(orig_w, bx + bw + pad)
            ry1 = min(orig_h, by + bh + pad)

            straw_core_roi = (labels[ry0:ry1, rx0:rx1] == comp_idx).astype(np.uint8) * 255

            # 4. Include attached green calyx / stem leaves inside ROI
            dilated_core = cv2.dilate(straw_core_roi, kernel_dilate)
            calyx_roi = is_green[ry0:ry1, rx0:rx1] & (dilated_core > 0)
            combined_roi = straw_core_roi | (calyx_roi.astype(np.uint8) * 255)

            # 5. Fill internal holes & smooth contour inside ROI
            closed_roi = cv2.morphologyEx(combined_roi, cv2.MORPH_CLOSE, kernel_close)
            contours, _ = cv2.findContours(closed_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            filled_roi = np.zeros_like(closed_roi)
            largest_cnt = max(contours, key=cv2.contourArea)
            cv2.drawContours(filled_roi, [largest_cnt], -1, 255, -1)

            _append_roi_instances(
                out_list=raw_instances,
                roi_u8=filled_roi,
                ox=rx0,
                oy=ry0,
                orig_shape=(orig_h, orig_w),
                confidence=1.0,
                depth_img=depth_img if use_aligned_depth_gate else None,
                min_depth=min_depth,
                max_depth=max_depth,
                min_area=min_area,
                depth_scale=self.depth_scale,
                split_merged=split_merged,
            )

        return _deduplicate_and_prioritize_instances(raw_instances)

    def segment_strawberry(
        self,
        rgb_img: np.ndarray,
        depth_img: Optional[np.ndarray] = None,
        min_depth: float = 150.0,
        max_depth: float = 750.0,
        min_area: int = 400,
    ) -> Optional[np.ndarray]:
        """
        Backwards-compatible single-instance segmentation helper.
        Returns the mask of the largest strawberry cluster (index 0) or None.
        """
        instances = self.segment_strawberries_color(
            rgb_img=rgb_img,
            depth_img=depth_img,
            min_depth=min_depth,
            max_depth=max_depth,
            min_area=min_area,
        )
        return instances[0].mask if instances else None

    def estimate_pose(
        self,
        depth_img: np.ndarray,
        mask_img: np.ndarray,
        min_depth: float = 100.0,
        max_depth: float = 800.0,
        instance_index: int = 0,
        confidence: float = 1.0,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        solidity: Optional[float] = None,
    ) -> Optional[StrawberryPoseResult]:
        """
        Estimates the 6D pose and dimensions of the strawberry using ROI-accelerated
        3D deprojection and 3D PCA.
        """
        # Ensure mask is 2D uint8 single channel
        if mask_img.ndim == 3:
            mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
        mask_u8 = mask_img if mask_img.dtype == np.uint8 else (mask_img > 0).astype(np.uint8) * 255
        binary_mask = mask_u8 > 0
        area_px = int(np.count_nonzero(binary_mask))
        if area_px < 30:
            return None

        h, w = mask_u8.shape[:2]
        if bbox is None:
            bx, by, bw, bh = cv2.boundingRect(mask_u8)
        else:
            bx, by, bw, bh = bbox
            bx = max(0, bx)
            by = max(0, by)
            bw = min(w - bx, bw)
            bh = min(h - by, bh)

        if bw <= 0 or bh <= 0:
            return None

        if solidity is None:
            cnts, _ = cv2.findContours(mask_u8[by:by + bh, bx:bx + bw], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                main_cnt = max(cnts, key=cv2.contourArea)
                c_area = cv2.contourArea(main_cnt)
                hull_area = cv2.contourArea(cv2.convexHull(main_cnt))
                solidity = float(c_area / hull_area) if hull_area > 1.0 else 1.0
            else:
                solidity = 1.0

        pts3d = np.empty((0, 3), dtype=np.float64)

        # 1. Fast ROI-restricted 3D deprojection
        if abs(self.baseline_x) < 1e-6:
            # Aligned depth (e.g., rs.align / realsense_capture): direct ROI lookup
            ry, rx = np.where(binary_mask[by:by + bh, bx:bx + bw])
            z_m = depth_img[by + ry, bx + rx].astype(np.float64) * self.depth_scale
            valid_m = (z_m > min_depth) & (z_m < max_depth)
            if np.count_nonzero(valid_m) >= 30:
                z_v = z_m[valid_m]
                x_v = (rx[valid_m] + bx).astype(np.float64)
                y_v = (ry[valid_m] + by).astype(np.float64)
                pts3d = np.column_stack([
                    (x_v - self.cx) * z_v / self.fx,
                    (y_v - self.cy) * z_v / self.fy,
                    z_v,
                ])
        else:
            # Unaligned stereo depth (e.g., demo_data): crop to horizontal parallax strip
            max_shift = int(np.ceil(self.fx * abs(self.baseline_x) / max(1.0, min_depth))) + 4
            sx0 = max(0, bx - max_shift)
            sx1 = min(w, bx + bw + max_shift)
            depth_strip = depth_img[by:by + bh, sx0:sx1].astype(np.float64) * self.depth_scale
            ry, rx = np.where((depth_strip > min_depth) & (depth_strip < max_depth))

            if len(ry) >= 50:
                z_d = depth_strip[ry, rx]
                x_d = (rx + sx0).astype(np.float64)
                y_d = (ry + by).astype(np.float64)

                X_c = (x_d - self.cx) * z_d / self.fx + self.baseline_x
                Y_c = (y_d - self.cy) * z_d / self.fy
                Z_c = z_d

                u_c = np.round((self.fx * X_c / Z_c) + self.cx).astype(int)
                v_c = np.round((self.fy * Y_c / Z_c) + self.cy).astype(int)

                in_bounds = (u_c >= bx) & (u_c < bx + bw) & (v_c >= by) & (v_c < by + bh)
                matched = in_bounds & binary_mask[np.clip(v_c, 0, h - 1), np.clip(u_c, 0, w - 1)]
                pts3d = np.column_stack([X_c[matched], Y_c[matched], Z_c[matched]])

            if len(pts3d) < 30:
                # Direct mask fallback
                ry_m, rx_m = np.where(binary_mask[by:by + bh, bx:bx + bw])
                z_m = depth_img[by + ry_m, bx + rx_m].astype(np.float64) * self.depth_scale
                valid_m = (z_m > min_depth) & (z_m < max_depth)
                if np.count_nonzero(valid_m) >= 30:
                    z_fg = z_m[valid_m]
                    z_thresh = np.percentile(z_fg, 10) + 100.0
                    sel = valid_m & (z_m < z_thresh)
                    if np.count_nonzero(sel) >= 30:
                        z_v = z_m[sel]
                        x_v = (rx_m[sel] + bx).astype(np.float64)
                        y_v = (ry_m[sel] + by).astype(np.float64)
                        pts3d = np.column_stack([
                            (x_v - self.cx) * z_v / self.fx,
                            (y_v - self.cy) * z_v / self.fy,
                            z_v,
                        ])

        if len(pts3d) < 30:
            return None

        raw_pt_count = len(pts3d)

        # 2. Statistical / Range Outlier Removal on strawberry points
        med_z = np.median(pts3d[:, 2])
        mad_z = np.median(np.abs(pts3d[:, 2] - med_z))
        inliers = np.abs(pts3d[:, 2] - med_z) <= max(25.0, 3.0 * mad_z)
        pts3d = pts3d[inliers]

        if len(pts3d) < 30:
            return None

        inlier_ratio = float(len(pts3d) / max(1, raw_pt_count))

        # 3. 3D Principal Component Analysis (PCA)
        c_surf = np.mean(pts3d, axis=0)
        centered = pts3d - c_surf

        cov = np.cov(centered, rowvar=False)
        evals, evecs = np.linalg.eigh(cov)
        idx_desc = np.argsort(evals)[::-1]
        sorted_evals = evals[idx_desc]
        elongation_ratio = float(sorted_evals[0] / max(1e-6, sorted_evals[1]))
        v_major = evecs[:, idx_desc[0]]  # Unit vector of elongation axis

        # 4. Determine Axis Direction (Disambiguate Stem vs Tip)
        t = np.dot(centered, v_major)
        t_lo, t_hi = np.percentile(t, 5), np.percentile(t, 95)
        span = t_hi - t_lo

        pts_neg = centered[(t >= t_lo) & (t <= t_lo + 0.3 * span)]
        pts_pos = centered[(t >= t_hi - 0.3 * span) & (t <= t_hi)]

        r_neg = np.linalg.norm(pts_neg - np.outer(np.dot(pts_neg, v_major), v_major), axis=1) if len(pts_neg) > 5 else [0]
        r_pos = np.linalg.norm(pts_pos - np.outer(np.dot(pts_pos, v_major), v_major), axis=1) if len(pts_pos) > 5 else [0]

        mean_r_neg = np.mean(r_neg)
        mean_r_pos = np.mean(r_pos)

        mean_y_neg = np.mean(pts_neg[:, 1]) if len(pts_neg) > 0 else 0
        mean_y_pos = np.mean(pts_pos[:, 1]) if len(pts_pos) > 0 else 0

        is_stem_at_pos = (mean_r_pos > mean_r_neg) if abs(mean_r_pos - mean_r_neg) > 1.0 else (mean_y_pos < mean_y_neg)

        if not is_stem_at_pos:
            v_major = -v_major
            t = -t

        z_obj = v_major / np.linalg.norm(v_major)  # Unit vector towards STEM

        # 5. Build Orthonormal Coordinate Frame (SO(3))
        cam_up = np.array([0.0, -1.0, 0.0])
        y_proj = cam_up - np.dot(cam_up, z_obj) * z_obj
        if np.linalg.norm(y_proj) < 1e-4:
            y_proj = np.array([1.0, 0.0, 0.0])
        y_obj = y_proj / np.linalg.norm(y_proj)

        x_obj = np.cross(y_obj, z_obj)
        x_obj = x_obj / np.linalg.norm(x_obj)

        R = np.column_stack([x_obj, y_obj, z_obj])

        # 6. Physical Dimensions & Volumetric Centroid
        t_min, t_max = np.percentile(t, 2), np.percentile(t, 98)
        length = float(t_max - t_min)

        perp_dist = np.linalg.norm(centered - np.outer(t, z_obj), axis=1)
        radius = float(np.percentile(perp_dist, 90))
        diameter = float(2.0 * radius)

        view_dir = c_surf / np.linalg.norm(c_surf)
        view_cos = float(abs(np.dot(z_obj, view_dir)))
        c_vol = c_surf + radius * view_dir

        # 7. Compute 3D Oriented Bounding Box Corners
        c_box = c_vol + ((t_min + t_max) / 2.0) * z_obj

        hx = diameter / 2.0
        hy = diameter / 2.0
        hz = length / 2.0

        corners_local = np.array([
            [-hx, -hy, -hz],
            [ hx, -hy, -hz],
            [ hx,  hy, -hz],
            [-hx,  hy, -hz],
            [-hx, -hy,  hz],
            [ hx, -hy,  hz],
            [ hx,  hy,  hz],
            [-hx,  hy,  hz],
        ])

        corners_3d = c_box + (R @ corners_local.T).T
        corners_2d = self.project_3d_to_2d(corners_3d)

        return StrawberryPoseResult(
            centroid_surface=c_surf,
            centroid_volumetric=c_vol,
            rotation_matrix=R,
            major_axis=z_obj,
            length=length,
            diameter=diameter,
            corners_3d=corners_3d,
            corners_2d=corners_2d,
            points_3d=pts3d,
            instance_index=instance_index,
            area_px=area_px,
            confidence=confidence,
            elongation_ratio=elongation_ratio,
            inlier_ratio=inlier_ratio,
            view_cos=view_cos,
            solidity=solidity,
        )

    @staticmethod
    def validate_pose(
        result: StrawberryPoseResult,
        filter_cfg: Optional[PoseFilterConfig] = None,
    ) -> Tuple[bool, str]:
        """
        Validates a pose estimate against physical dimension, PCA elongation,
        depth consistency, viewing-angle, and 2D contour solidity bounds to
        reject occluded, mis-oriented, or non-strawberry outlier masks.
        """
        cfg = filter_cfg or PoseFilterConfig()

        if result.length < cfg.min_length or result.length > cfg.max_length:
            return False, f"length={result.length:.1f}mm"
        if result.diameter < cfg.min_diameter or result.diameter > cfg.max_diameter:
            return False, f"diameter={result.diameter:.1f}mm"
        if result.elongation_ratio < cfg.min_elongation:
            return False, f"isotropic(elong={result.elongation_ratio:.2f})"
        if result.elongation_ratio > cfg.max_elongation:
            return False, f"sliver(elong={result.elongation_ratio:.2f})"
        if result.inlier_ratio < cfg.min_inlier_ratio:
            return False, f"occluded(inlier={result.inlier_ratio:.2f})"
        if result.view_cos > cfg.max_view_cos:
            return False, f"head_on(cos={result.view_cos:.2f})"
        if result.solidity < cfg.min_solidity:
            return False, f"low_solidity({result.solidity:.2f})"

        return True, "ok"

    def estimate_batch(
        self,
        depth_img: np.ndarray,
        instances: List[StrawberryInstance],
        min_depth: float = 100.0,
        max_depth: float = 800.0,
        reject_outliers: bool = True,
        filter_cfg: Optional[PoseFilterConfig] = None,
    ) -> Tuple[List[StrawberryInstance], List[StrawberryPoseResult], List[Tuple[StrawberryInstance, str]]]:
        """
        Estimates 6D poses for all segmented instances, optionally rejects geometric
        outliers (occluded, head-on, oversized hand/merged clusters, stem slivers),
        and re-indexes valid instances by surface area descending (#0 = largest valid).

        Returns:
            (valid_instances, valid_poses, rejected_list_with_reasons)
        """
        valid_pairs: List[Tuple[StrawberryInstance, StrawberryPoseResult]] = []
        rejected: List[Tuple[StrawberryInstance, str]] = []

        for inst in instances:
            pose = self.estimate_pose(
                depth_img=depth_img,
                mask_img=inst.mask,
                min_depth=min_depth,
                max_depth=max_depth,
                instance_index=inst.index,
                confidence=inst.confidence,
                bbox=inst.bbox,
                solidity=inst.solidity,
            )
            if pose is None:
                rejected.append((inst, "insufficient_depth"))
                continue

            if reject_outliers:
                ok, reason = self.validate_pose(pose, filter_cfg=filter_cfg)
                if not ok:
                    rejected.append((inst, reason))
                    continue

            valid_pairs.append((inst, pose))

        # Keep area-descending order and assign clean sequential indices 0..N-1
        valid_pairs.sort(key=lambda pair: pair[0].area_px, reverse=True)
        valid_instances: List[StrawberryInstance] = []
        valid_poses: List[StrawberryPoseResult] = []
        for idx, (inst, pose) in enumerate(valid_pairs):
            inst.index = idx
            pose.instance_index = idx
            valid_instances.append(inst)
            valid_poses.append(pose)

        return valid_instances, valid_poses, rejected

    def project_3d_to_2d(self, pts_3d: np.ndarray) -> np.ndarray:
        """Projects Nx3 camera frame points to Nx2 pixel coordinates."""
        X, Y, Z = pts_3d[:, 0], pts_3d[:, 1], pts_3d[:, 2]
        u = (self.fx * X / Z) + self.cx
        v = (self.fy * Y / Z) + self.cy
        return np.column_stack([u, v])

    def _draw_pose_geometry(
        self,
        vis: np.ndarray,
        result: StrawberryPoseResult,
        axis_length: float = 30.0,
        show_axis_labels: bool = True,
    ) -> None:
        """Draws the 3D bounding box and local coordinate axes onto `vis` in-place."""
        pts2d = result.corners_2d.astype(int)

        color_tip = (0, 140, 255)     # Orange
        color_stem = (0, 255, 0)      # Green
        color_pillar = (255, 255, 0)  # Cyan/Yellow
        thickness = 2

        # Tip face (0-1, 1-2, 2-3, 3-0)
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]:
            cv2.line(vis, tuple(pts2d[i]), tuple(pts2d[j]), color_tip, thickness, cv2.LINE_AA)

        # Stem face (4-5, 5-6, 6-7, 7-4)
        for i, j in [(4, 5), (5, 6), (6, 7), (7, 4)]:
            cv2.line(vis, tuple(pts2d[i]), tuple(pts2d[j]), color_stem, thickness, cv2.LINE_AA)

        # Pillars (0-4, 1-5, 2-6, 3-7)
        for i, j in [(0, 4), (1, 5), (2, 6), (3, 7)]:
            cv2.line(vis, tuple(pts2d[i]), tuple(pts2d[j]), color_pillar, thickness, cv2.LINE_AA)

        # Local Coordinate Frame Axes at Volumetric Centroid
        c_vol = result.centroid_volumetric
        R = result.rotation_matrix

        axes_pts_3d = np.array([
            c_vol,
            c_vol + axis_length * R[:, 0],  # +X (Red)
            c_vol + axis_length * R[:, 1],  # +Y (Green)
            c_vol + axis_length * R[:, 2],  # +Z (Blue, points towards Stem)
        ])
        axes_pts_2d = self.project_3d_to_2d(axes_pts_3d).astype(int)
        o, x_p, y_p, z_p = [tuple(p) for p in axes_pts_2d]

        cv2.line(vis, o, x_p, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(vis, o, y_p, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.line(vis, o, z_p, (255, 80, 0), 3, cv2.LINE_AA)

        if show_axis_labels:
            cv2.putText(vis, "+X", x_p, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(vis, "+Y", y_p, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(vis, "+Z (Stem)", z_p, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1, cv2.LINE_AA)

    def _draw_hud(
        self,
        vis: np.ndarray,
        result: StrawberryPoseResult,
        sample_label: str = "",
        total_instances: int = 1,
        rejected_count: int = 0,
    ) -> None:
        """Draws the top-left telemetry HUD onto `vis` in-place (ROI-only blend)."""
        x0, y0, x1, y1 = 10, 10, 415, 134
        roi = vis[y0:y1, x0:x1]
        bg = np.full_like(roi, (20, 20, 20))
        cv2.addWeighted(bg, 0.7, roi, 0.3, 0, roi)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (70, 70, 70), 1)

        title = f"6D Strawberry Pose {f'({sample_label})' if sample_label else ''}"
        if total_instances > 1 or rejected_count > 0:
            title += f" | {total_instances} valid"
            if rejected_count > 0:
                title += f" ({rejected_count} rej)"
        cv2.putText(vis, title, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        c_vol = result.centroid_volumetric
        c_text = f"#[{result.instance_index}] Pos (X,Y,Z): [{c_vol[0]:.1f}, {c_vol[1]:.1f}, {c_vol[2]:.1f}] mm"
        cv2.putText(vis, c_text, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 255, 160), 1, cv2.LINE_AA)

        z_vec = result.major_axis
        z_text = f"Stem Axis (+Z): [{z_vec[0]:+.2f}, {z_vec[1]:+.2f}, {z_vec[2]:+.2f}]"
        cv2.putText(vis, z_text, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 200, 140), 1, cv2.LINE_AA)

        dim_text = f"Size: L={result.length:.1f}mm, D={result.diameter:.1f}mm | Area={result.area_px}px"
        cv2.putText(vis, dim_text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 255), 1, cv2.LINE_AA)

        legend_text = "Box: Green=Stem | Orange=Tip | #0=Largest Area"
        cv2.putText(vis, legend_text, (20, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (180, 180, 180), 1, cv2.LINE_AA)

    def draw_visualization(
        self,
        rgb_img: np.ndarray,
        result: StrawberryPoseResult,
        axis_length: float = 30.0,
        show_hud: bool = True,
        sample_label: str = "",
    ) -> np.ndarray:
        """
        Draws the projected 3D bounding box, coordinate axes, and telemetry HUD on the image.
        """
        vis = rgb_img.copy()
        self._draw_pose_geometry(vis, result, axis_length=axis_length)
        if show_hud:
            self._draw_hud(vis, result, sample_label=sample_label, total_instances=1)
        return vis

    def draw_multi_instance_visualization(
        self,
        rgb_img: np.ndarray,
        instances: List[StrawberryInstance],
        poses: List[Optional[StrawberryPoseResult]],
        axis_length: float = 30.0,
        show_hud: bool = True,
        sample_label: str = "",
        rejected_count: int = 0,
    ) -> np.ndarray:
        """
        Draws labeled semantic segmentation masks (prioritized by surface area, #0 = largest),
        individual 3D OBBs, coordinate axes, and telemetry HUD for all detected instances.
        """
        vis = rgb_img.copy()
        img_h, img_w = vis.shape[:2]

        # 1. ROI-accelerated mask tinting and contour drawing
        for inst in instances:
            color = INSTANCE_COLORS[inst.index % len(INSTANCE_COLORS)]
            bx, by, bw, bh = inst.bbox
            roi_mask = inst.mask[by:by + bh, bx:bx + bw]
            roi_bool = roi_mask > 0
            roi_vis = vis[by:by + bh, bx:bx + bw]
            roi_vis[roi_bool] = (
                0.75 * roi_vis[roi_bool] + 0.25 * np.array(color, dtype=np.float32)
            ).astype(np.uint8)
            contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, color, 2, cv2.LINE_AA, offset=(bx, by))

        # 2. Draw 3D pose geometry and priority index labels
        primary_pose: Optional[StrawberryPoseResult] = None
        for inst, pose in zip(instances, poses):
            color = INSTANCE_COLORS[inst.index % len(INSTANCE_COLORS)]
            if pose is not None:
                if primary_pose is None:
                    primary_pose = pose
                self._draw_pose_geometry(
                    vis,
                    pose,
                    axis_length=axis_length,
                    show_axis_labels=(inst.index == 0),
                )

            # Label each individual instance with its area-prioritized index (placed below bbox)
            bx, by, bw, bh = inst.bbox
            conf_str = f" {inst.confidence:.2f}" if inst.confidence < 0.999 else ""
            label_text = f"#{inst.index} ({inst.area_px}px{conf_str})"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            lx = int(np.clip(bx, 4, max(4, img_w - tw - 8)))
            ly = int(min(img_h - 6, by + bh + th + 10))
            cv2.rectangle(vis, (lx - 2, ly - th - 5), (lx + tw + 4, ly + 3), (20, 20, 20), -1)
            cv2.rectangle(vis, (lx - 2, ly - th - 5), (lx + tw + 4, ly + 3), color, 1)
            cv2.putText(vis, label_text, (lx + 1, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

        # 3. Telemetry HUD for the highest-priority instance
        if show_hud and primary_pose is not None:
            self._draw_hud(
                vis,
                primary_pose,
                sample_label=sample_label,
                total_instances=len(instances),
                rejected_count=rejected_count,
            )

        return vis

    @staticmethod
    def build_labeled_mask_pip(
        instances: List[StrawberryInstance],
        frame_shape: Tuple[int, int],
        pip_size: Tuple[int, int] = (160, 120),
        title: str = "Cluster Mask",
    ) -> np.ndarray:
        """Builds a colorized multi-instance mask Picture-in-Picture thumbnail with index labels."""
        h, w = frame_shape
        pip_w, pip_h = pip_size
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        for inst in instances:
            color = INSTANCE_COLORS[inst.index % len(INSTANCE_COLORS)]
            canvas[inst.mask > 0] = color

        resized = cv2.resize(canvas, (pip_w, pip_h), interpolation=cv2.INTER_NEAREST)
        scale_x, scale_y = pip_w / float(w), pip_h / float(h)

        for inst in instances:
            cx, cy = inst.centroid_2d
            px, py = int(cx * scale_x), int(cy * scale_y)
            cv2.putText(
                resized,
                f"#{inst.index}",
                (max(2, px - 10), max(14, py + 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                resized,
                f"#{inst.index}",
                (max(2, px - 10), max(14, py + 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(resized, (0, 0), (pip_w - 1, pip_h - 1), (0, 255, 0), 2)
        cv2.putText(resized, title, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        return resized

