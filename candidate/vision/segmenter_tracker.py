"""
High-FPS Local Segmentation, Mask Propagation, Morphological Cleaning,
and Spatial Geometry Extraction Engine (Level 3).

Core API:
    pipeline = VisionPipeline(grounder=...)
    result = pipeline.process_frame(frame_bgr, timestamp_ms, description)

All spatial outputs (centroid, tight AABB, oriented bounding box, principal-axis
orientation angle, and pixel area) are computed directly from the cleaned binary
segmentation mask—never copied from a raw VLM bounding box.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from grounder import GroundingResult, VisionGrounder


def clean_binary_mask(
    raw_mask: np.ndarray,
    min_area_px: int = 50,
    max_area_px: Optional[int] = None,
    prev_center: Optional[Tuple[float, float]] = None,
    expected_area: Optional[float] = None,
    max_jump_px: Optional[float] = None,
) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    """
    Apply morphological opening + closing and select the best valid connected component.
    Rejects isolated noise speckles and impossible frame-to-frame centroid teleports.
    """
    h, w = raw_mask.shape[:2]
    if max_area_px is None:
        max_area_px = int(0.68 * h * w)

    binary = (raw_mask > 0).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    best_idx = -1
    best_score = -1.0

    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px or area > max_area_px:
            continue

        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        dist = 0.0
        if prev_center is not None:
            dist = math.hypot(cx - prev_center[0], cy - prev_center[1])
            if max_jump_px is not None and dist > max_jump_px:
                continue

        score = float(area)
        if prev_center is not None:
            score /= (1.0 + dist * 0.04)
        if expected_area is not None and expected_area > 0:
            ratio = area / expected_area
            if ratio < 0.22 or ratio > 3.6:
                continue
            score /= (1.0 + abs(math.log(max(ratio, 1e-3))))

        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        return np.zeros((h, w), dtype=np.uint8), None

    out_mask = np.where(labels == best_idx, np.uint8(255), np.uint8(0))
    info = {
        "area_px": int(stats[best_idx, cv2.CC_STAT_AREA]),
        "bbox": [
            int(stats[best_idx, cv2.CC_STAT_LEFT]),
            int(stats[best_idx, cv2.CC_STAT_TOP]),
            int(stats[best_idx, cv2.CC_STAT_WIDTH]),
            int(stats[best_idx, cv2.CC_STAT_HEIGHT]),
        ],
        "centroid": (float(centroids[best_idx][0]), float(centroids[best_idx][1])),
    }
    return out_mask, info


def extract_mask_geometry(mask: np.ndarray, frame_w: int, frame_h: int) -> Optional[Dict[str, Any]]:
    """
    Compute exact centroid, tight bounding box, oriented bounding box, principal-axis
    orientation angle (degrees in [-90, 90)), and area directly from a binary mask.
    """
    area_px = int(cv2.countNonZero(mask))
    if area_px <= 0:
        return None

    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] <= 1e-6:
        return None

    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])

    mu20 = float(m["mu20"])
    mu02 = float(m["mu02"])
    mu11 = float(m["mu11"])
    denom = mu20 - mu02

    if abs(denom) < 1e-6 and abs(mu11) < 1e-6:
        orientation_deg = 0.0
    else:
        # Principal-axis angle relative to +X image axis (clockwise downward in image coords)
        orientation_deg = 0.5 * math.degrees(math.atan2(2.0 * mu11, denom))

    x, y, w, h = cv2.boundingRect(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obb_pts = None
    main_contour = None
    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        if len(main_contour) >= 3:
            rect = cv2.minAreaRect(main_contour)
            obb_pts = cv2.boxPoints(rect).astype(np.int32).tolist()

    return {
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / frame_w, 5), round(cy / frame_h, 5)],
        "bbox": [int(x), int(y), int(w), int(h)],
        "obb_points": obb_pts,
        "orientation_deg": round(orientation_deg, 2),
        "area_px": area_px,
        "area_pct": round(100.0 * area_px / float(frame_w * frame_h), 4),
        "contour": main_contour,
    }


@dataclass
class AppearanceModel:
    hs_lut: Optional[np.ndarray]
    achromatic: bool
    fg_lab_mean: np.ndarray
    fg_lab_std: np.ndarray
    bg_lab_mean: np.ndarray
    ref_area_px: float
    ref_size_wh: Tuple[int, int]


def build_appearance_model(frame_bgr: np.ndarray, bbox_xyxy: Tuple[int, int, int, int]) -> Optional[AppearanceModel]:
    """
    Build a discriminative foreground-vs-background likelihood model from the
    inner core of a grounded bounding box and its surrounding background ring.
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = max(4, x2 - x1), max(4, y2 - y1)
    if bw < 6 or bh < 6:
        return None

    # Inner 56% core minimizes background contamination at box corners
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    ix1 = max(0, int(cx - 0.28 * bw))
    iy1 = max(0, int(cy - 0.28 * bh))
    ix2 = min(w, int(cx + 0.28 * bw))
    iy2 = min(h, int(cy + 0.28 * bh))
    if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
        ix1, iy1, ix2, iy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

    fg_patch = frame_bgr[iy1:iy2, ix1:ix2]

    # Outer background ring (1.75x box minus 1.15x box)
    ox1 = max(0, int(cx - 0.90 * bw))
    oy1 = max(0, int(cy - 0.90 * bh))
    ox2 = min(w, int(cx + 0.90 * bw))
    oy2 = min(h, int(cy + 0.90 * bh))

    bg_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=np.uint8)
    ex1 = max(0, int(cx - 0.58 * bw) - ox1)
    ey1 = max(0, int(cy - 0.58 * bh) - oy1)
    ex2 = min(ox2 - ox1, int(cx + 0.58 * bw) - ox1)
    ey2 = min(oy2 - oy1, int(cy + 0.58 * bh) - oy1)
    bg_mask[ey1:ey2, ex1:ex2] = 0
    bg_patch_bgr = frame_bgr[oy1:oy2, ox1:ox2]
    bg_pixels_bgr = bg_patch_bgr[bg_mask > 0]

    fg_hsv = cv2.cvtColor(fg_patch, cv2.COLOR_BGR2HSV)
    median_sat = float(np.median(fg_hsv[:, :, 1]))
    achromatic = median_sat < 38.0

    fg_lab = cv2.cvtColor(fg_patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    fg_lab_mean = fg_lab.mean(axis=0)
    fg_lab_std = np.maximum(fg_lab.std(axis=0), np.array([10.0, 8.0, 8.0], dtype=np.float32))

    if len(bg_pixels_bgr) >= 16:
        bg_lab = cv2.cvtColor(bg_pixels_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        bg_lab_mean = bg_lab.mean(axis=0)
    else:
        bg_lab_mean = np.array([128.0, 128.0, 128.0], dtype=np.float32)

    hs_lut = None
    if not achromatic:
        fg_hist = cv2.calcHist([fg_hsv], [0, 1], None, [30, 32], [0, 180, 0, 256]).astype(np.float32)
        fg_hist = cv2.GaussianBlur(fg_hist, (3, 3), 0.7)
        fg_prob = fg_hist / (fg_hist.sum() + 1e-6)

        if len(bg_pixels_bgr) >= 16:
            bg_hsv = cv2.cvtColor(bg_pixels_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV)
            bg_hist = cv2.calcHist([bg_hsv], [0, 1], None, [30, 32], [0, 180, 0, 256]).astype(np.float32)
            bg_hist = cv2.GaussianBlur(bg_hist, (3, 3), 0.7)
            bg_prob = bg_hist / (bg_hist.sum() + 1e-6)
            ratio = fg_prob / (fg_prob + 1.25 * bg_prob + 1e-5)
        else:
            ratio = fg_prob / (fg_prob.max() + 1e-6)

        # Suppress low-saturation background bleed
        ratio[:, :4] *= 0.25
        hs_lut = np.clip(ratio * 255.0, 0, 255).astype(np.float32)

    return AppearanceModel(
        hs_lut=hs_lut,
        achromatic=achromatic,
        fg_lab_mean=fg_lab_mean,
        fg_lab_std=fg_lab_std,
        bg_lab_mean=bg_lab_mean,
        ref_area_px=max(60.0, 0.72 * bw * bh),
        ref_size_wh=(bw, bh),
    )


def score_roi_foreground(roi_bgr: np.ndarray, model: AppearanceModel) -> np.ndarray:
    """Compute a uint8 foreground probability map [0, 255] inside an ROI."""
    if not model.achromatic and model.hs_lut is not None:
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        bp = cv2.calcBackProject([roi_hsv], [0, 1], model.hs_lut, [0, 180, 0, 256], scale=1.0)
        prob = cv2.GaussianBlur(bp, (5, 5), 0).astype(np.float32)
        # Boost contrast against low-saturation gray background
        sat_gate = np.clip((roi_hsv[:, :, 1].astype(np.float32) - 25.0) / 45.0, 0.15, 1.0)
        return np.clip(prob * sat_gate, 0, 255).astype(np.uint8)

    # Achromatic fallback: Lab distance to foreground core vs background ring
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    fg_dist = np.linalg.norm((roi_lab - model.fg_lab_mean) / model.fg_lab_std, axis=2)
    bg_dist = np.linalg.norm((roi_lab - model.bg_lab_mean) / np.array([16.0, 12.0, 12.0], dtype=np.float32), axis=2)
    fg_score = np.exp(-0.5 * (fg_dist ** 2))
    bg_score = np.exp(-0.5 * (bg_dist ** 2))
    ratio = fg_score / (fg_score + 0.9 * bg_score + 1e-5)
    prob = cv2.GaussianBlur((ratio * 255.0).astype(np.float32), (5, 5), 0)
    return np.clip(prob, 0, 255).astype(np.uint8)


class SegmenterTracker:
    """
    Maintains pixel-level mask segmentation, morphological cleaning, geometry
    extraction, and state transitions (TRACKING | REACQUIRING | LOST).
    """

    def __init__(self, grace_frames: int = 4, min_area_px: int = 60) -> None:
        self.grace_frames = grace_frames
        self.min_area_px = min_area_px
        self.reset()

    def reset(self) -> None:
        self.status: str = "REACQUIRING"
        self.model: Optional[AppearanceModel] = None
        self.last_centroid: Optional[Tuple[float, float]] = None
        self.last_bbox: Optional[List[int]] = None
        self.velocity_px_s: Tuple[float, float] = (0.0, 0.0)
        self.last_valid_ts_ms: Optional[float] = None
        self.missed_frames: int = 0
        self.vlm_absent: bool = False

    def apply_grounding(self, frame_bgr: np.ndarray, ground: GroundingResult) -> None:
        """Update target appearance model or absence state from an async VLM result."""
        h, w = frame_bgr.shape[:2]
        if not ground.present or not ground.bbox_norm:
            self.vlm_absent = True
            if self.status != "TRACKING":
                self.status = "LOST"
            return

        self.vlm_absent = False
        x1 = max(0, min(w - 1, int(ground.bbox_norm[0] * w)))
        y1 = max(0, min(h - 1, int(ground.bbox_norm[1] * h)))
        x2 = max(x1 + 2, min(w, int(ground.bbox_norm[2] * w)))
        y2 = max(y1 + 2, min(h, int(ground.bbox_norm[3] * h)))

        new_model = build_appearance_model(frame_bgr, (x1, y1, x2, y2))
        if new_model is not None:
            self.model = new_model
            self.last_bbox = [x1, y1, x2 - x1, y2 - y1]
            self.last_centroid = (0.5 * (x1 + x2), 0.5 * (y1 + y2))
            self.velocity_px_s = (0.0, 0.0)
            self.missed_frames = 0

    def step(self, frame_bgr: np.ndarray, timestamp_ms: float) -> Tuple[np.ndarray, Optional[Dict[str, Any]], str]:
        """
        Segment and extract mask geometry for one frame.
        Returns `(clean_full_mask, geometry_dict_or_none, status)`.
        """
        h, w = frame_bgr.shape[:2]
        empty_mask = np.zeros((h, w), dtype=np.uint8)

        if self.model is None:
            self.status = "LOST" if self.vlm_absent else "REACQUIRING"
            return empty_mask, None, self.status

        # Predict search ROI when actively tracking; scan full frame when recovering
        use_local_roi = self.status == "TRACKING" and self.last_centroid is not None and self.last_bbox is not None
        if use_local_roi:
            dt_s = (
                max(0.0, min(0.25, (timestamp_ms - self.last_valid_ts_ms) / 1000.0))
                if self.last_valid_ts_ms is not None
                else 0.0
            )
            pred_cx = self.last_centroid[0] + self.velocity_px_s[0] * dt_s
            pred_cy = self.last_centroid[1] + self.velocity_px_s[1] * dt_s
            bw, bh = self.last_bbox[2], self.last_bbox[3]
            half_w = max(75, int(1.35 * bw))
            half_h = max(75, int(1.35 * bh))
            rx1 = max(0, int(pred_cx - half_w))
            ry1 = max(0, int(pred_cy - half_h))
            rx2 = min(w, int(pred_cx + half_w))
            ry2 = min(h, int(pred_cy + half_h))
            max_jump = max(90.0, 1.6 * max(bw, bh))
        else:
            pred_cx, pred_cy = (self.last_centroid if self.last_centroid else (w * 0.5, h * 0.5))
            rx1, ry1, rx2, ry2 = 0, 0, w, h
            max_jump = None

        roi_bgr = frame_bgr[ry1:ry2, rx1:rx2]
        if roi_bgr.size == 0:
            self._record_miss()
            return empty_mask, None, self.status

        prob_map = score_roi_foreground(roi_bgr, self.model)
        thresh = 115 if not self.model.achromatic else 135
        raw_roi_mask = (prob_map >= thresh).astype(np.uint8) * 255

        local_prev = (pred_cx - rx1, pred_cy - ry1) if use_local_roi else None
        clean_roi_mask, info = clean_binary_mask(
            raw_roi_mask,
            min_area_px=self.min_area_px,
            prev_center=local_prev,
            expected_area=self.model.ref_area_px if use_local_roi else None,
            max_jump_px=max_jump,
        )

        # If local ROI failed, immediately try full-frame recovery with appearance gate
        if info is None and use_local_roi:
            full_prob = score_roi_foreground(frame_bgr, self.model)
            full_raw = (full_prob >= thresh).astype(np.uint8) * 255
            clean_full, info_full = clean_binary_mask(
                full_raw,
                min_area_px=self.min_area_px,
                prev_center=self.last_centroid,
                expected_area=self.model.ref_area_px,
                max_jump_px=max(120.0, 2.2 * max(self.last_bbox[2], self.last_bbox[3])),
            )
            if info_full is not None:
                mean_p = float(full_prob[clean_full > 0].mean())
                if mean_p >= 140.0:
                    geom = extract_mask_geometry(clean_full, w, h)
                    if geom is not None:
                        self._record_hit(geom, timestamp_ms)
                        return clean_full, geom, self.status
            self._record_miss()
            return empty_mask, None, self.status

        if info is None:
            self._record_miss()
            return empty_mask, None, self.status

        # Validate foreground probability strength inside selected component (prevents hallucination)
        mean_prob = float(prob_map[clean_roi_mask > 0].mean())
        min_req_prob = 135.0 if not self.model.achromatic else 148.0
        if mean_prob < min_req_prob:
            self._record_miss()
            return empty_mask, None, self.status

        full_mask = empty_mask
        full_mask[ry1:ry2, rx1:rx2] = clean_roi_mask
        geom = extract_mask_geometry(full_mask, w, h)
        if geom is None:
            self._record_miss()
            return empty_mask, None, self.status

        self._record_hit(geom, timestamp_ms)
        return full_mask, geom, self.status

    def _record_hit(self, geom: Dict[str, Any], timestamp_ms: float) -> None:
        cx, cy = geom["centroid_px"]
        if self.last_centroid is not None and self.last_valid_ts_ms is not None:
            dt_s = (timestamp_ms - self.last_valid_ts_ms) / 1000.0
            if 1e-3 < dt_s < 0.5:
                vx = (cx - self.last_centroid[0]) / dt_s
                vy = (cy - self.last_centroid[1]) / dt_s
                self.velocity_px_s = (
                    0.6 * self.velocity_px_s[0] + 0.4 * vx,
                    0.6 * self.velocity_px_s[1] + 0.4 * vy,
                )
            else:
                self.velocity_px_s = (0.0, 0.0)

        self.last_centroid = (cx, cy)
        self.last_bbox = geom["bbox"]
        self.last_valid_ts_ms = timestamp_ms
        self.missed_frames = 0
        self.status = "TRACKING"
        if self.model is not None:
            self.model.ref_area_px = 0.9 * self.model.ref_area_px + 0.1 * float(geom["area_px"])

    def _record_miss(self) -> None:
        self.missed_frames += 1
        self.velocity_px_s = (0.0, 0.0)
        if self.vlm_absent or self.missed_frames > self.grace_frames:
            self.status = "LOST"
        else:
            self.status = "REACQUIRING"


class VisionPipeline:
    """
    Unified dual-mode frame-processing API:
        process_frame(frame, timestamp_ms, description) -> result_dict
    """

    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        grace_frames: int = 4,
        min_area_px: int = 60,
        work_max_side: int = 640,
    ) -> None:
        self.grounder = grounder or VisionGrounder(mode="auto")
        self.tracker = SegmenterTracker(grace_frames=grace_frames, min_area_px=min_area_px)
        self.work_max_side = int(work_max_side)
        self.frame_idx = 0
        self.prev_centroid_px: Optional[List[float]] = None
        self.prev_ts_ms: Optional[float] = None
        self.last_mask_full: Optional[np.ndarray] = None
        self.last_contour_full: Optional[np.ndarray] = None
        self.last_obb_full: Optional[List[List[int]]] = None

    def reset(self) -> None:
        self.grounder.reset()
        self.tracker.reset()
        self.frame_idx = 0
        self.prev_centroid_px = None
        self.prev_ts_ms = None
        self.last_mask_full = None
        self.last_contour_full = None
        self.last_obb_full = None

    def process_frame(
        self, frame_bgr: np.ndarray, timestamp_ms: float, description: str
    ) -> Dict[str, Any]:
        """
        Process a single BGR image frame non-blockingly and return spatial geometry.
        """
        t_start = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]

        # Scale down only if larger than working resolution to sustain >=15 FPS on CPU
        scale = min(1.0, float(self.work_max_side) / float(max(orig_h, orig_w)))
        if scale < 0.99:
            work_w = max(1, int(round(orig_w * scale)))
            work_h = max(1, int(round(orig_h * scale)))
            work_frame = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        else:
            scale = 1.0
            work_w, work_h = orig_w, orig_h
            work_frame = frame_bgr

        # 1. Poll completed async VLM grounding result (non-blocking)
        new_ground, vlm_sync_age_ms = self.grounder.poll_latest_result()
        if new_ground is not None:
            self.tracker.apply_grounding(work_frame, new_ground)

        # 2. Fast local mask segmentation & geometry extraction
        mask_work, geom_work, status = self.tracker.step(work_frame, float(timestamp_ms))

        # 3. Trigger async VLM grounding when needed (startup, periodic sync, or lost/reacquiring)
        self.grounder.maybe_request_async(
            work_frame, float(timestamp_ms), description, status=status
        )

        # Map working-resolution geometry back to original frame dimensions
        inv_scale = 1.0 / scale
        displacement_px = 0.0
        velocity_px_s = 0.0

        if geom_work is not None:
            cx_orig = round(geom_work["centroid_px"][0] * inv_scale, 2)
            cy_orig = round(geom_work["centroid_px"][1] * inv_scale, 2)
            bx, by, bw, bh = geom_work["bbox"]
            bbox_orig = [
                int(round(bx * inv_scale)),
                int(round(by * inv_scale)),
                int(round(bw * inv_scale)),
                int(round(bh * inv_scale)),
            ]
            area_px_orig = int(round(geom_work["area_px"] * (inv_scale * inv_scale)))

            if self.prev_centroid_px is not None and self.prev_ts_ms is not None:
                displacement_px = round(
                    math.hypot(cx_orig - self.prev_centroid_px[0], cy_orig - self.prev_centroid_px[1]),
                    2,
                )
                dt_s = (float(timestamp_ms) - self.prev_ts_ms) / 1000.0
                if dt_s > 1e-4:
                    velocity_px_s = round(displacement_px / dt_s, 2)

            self.prev_centroid_px = [cx_orig, cy_orig]
            self.prev_ts_ms = float(timestamp_ms)

            if scale < 0.99:
                self.last_mask_full = cv2.resize(mask_work, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                self.last_contour_full = (
                    (geom_work["contour"] * inv_scale).astype(np.int32)
                    if geom_work["contour"] is not None
                    else None
                )
                self.last_obb_full = (
                    [[int(round(p[0] * inv_scale)), int(round(p[1] * inv_scale))] for p in geom_work["obb_points"]]
                    if geom_work["obb_points"] is not None
                    else None
                )
            else:
                self.last_mask_full = mask_work
                self.last_contour_full = geom_work["contour"]
                self.last_obb_full = geom_work["obb_points"]

            centroid_px = [cx_orig, cy_orig]
            centroid_norm = geom_work["centroid_norm"]
            orientation_deg = geom_work["orientation_deg"]
            area_pct = geom_work["area_pct"]
        else:
            self.prev_centroid_px = None
            self.prev_ts_ms = float(timestamp_ms)
            self.last_mask_full = None
            self.last_contour_full = None
            self.last_obb_full = None
            centroid_px = None
            centroid_norm = None
            bbox_orig = None
            orientation_deg = None
            area_px_orig = 0
            area_pct = 0.0

        elapsed_s = max(1e-6, time.perf_counter() - t_start)
        fps_instant = round(1.0 / elapsed_s, 2)

        record = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 2),
            "status": status,
            "centroid_px": centroid_px,
            "centroid_norm": centroid_norm,
            "bbox": bbox_orig,
            "orientation_deg": orientation_deg,
            "area_px": area_px_orig,
            "area_pct": area_pct,
            "displacement_px": displacement_px,
            "velocity_px_s": velocity_px_s,
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_sync_age_ms,
        }
        self.frame_idx += 1
        return record
