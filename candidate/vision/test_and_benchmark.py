"""
Verification Suite & CPU FPS Benchmark for ATLAS Level 3 Vision Pipeline.

Proves:
  1. Synthetic Mask-Geometry Unit Test: exact centroid, area, and principal-axis
     orientation angle on noisy rotated shapes.
  2. End-to-End Sample Video & Live Frame-Dir Test: motion, rotation, occlusion,
     complete object absence (LOST with area_px=0), and clean re-acquisition
     (LOST -> REACQUIRING -> TRACKING) under simulated 120ms async VLM latency.
  3. Sustained CPU Sampling-Rate Benchmark: average and p95 frame latency across
     240 640x480 frames proving >= 15 FPS on CPU while async VLM runs concurrently.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import VisionGrounder  # noqa: E402
from runner import run_pipeline  # noqa: E402
from segmenter_tracker import (  # noqa: E402
    VisionPipeline,
    clean_binary_mask,
    extract_mask_geometry,
)


def _angle_diff_deg(a: float, b: float) -> float:
    """Smallest difference modulo 180 deg for principal-axis orientation."""
    d = abs((a - b + 90.0) % 180.0 - 90.0)
    return min(d, 180.0 - d)


def test_mask_geometry_unit() -> None:
    print("[1/3] Running synthetic rotated-shape mask geometry unit test...")
    w, h = 640, 480
    rng = np.random.default_rng(42)

    cases = [
        {"type": "rect", "cx": 287.0, "cy": 193.0, "major": 130.0, "minor": 46.0, "angle": 32.0},
        {"type": "ellipse", "cx": 412.0, "cy": 308.0, "major": 116.0, "minor": 48.0, "angle": -41.5},
    ]

    for c in cases:
        raw = np.zeros((h, w), dtype=np.uint8)
        if c["type"] == "rect":
            box = cv2.boxPoints(((c["cx"], c["cy"]), (c["major"], c["minor"]), c["angle"]))
            cv2.fillPoly(raw, [np.int32(np.round(box))], 255)
            expected_area = c["major"] * c["minor"]
        else:
            cv2.ellipse(
                raw,
                (int(c["cx"]), int(c["cy"])),
                (int(c["major"] * 0.5), int(c["minor"] * 0.5)),
                c["angle"],
                0,
                360,
                255,
                -1,
            )
            expected_area = math.pi * (c["major"] * 0.5) * (c["minor"] * 0.5)

        # Inject salt speckles outside and a tiny 2x2 hole inside to test morphological cleaning
        for _ in range(40):
            sx, sy = int(rng.integers(0, w)), int(rng.integers(0, h))
            raw[sy, sx] = 255
        raw[int(c["cy"]) - 1 : int(c["cy"]) + 1, int(c["cx"]) - 1 : int(c["cx"]) + 1] = 0

        cleaned, info = clean_binary_mask(raw, min_area_px=100)
        assert info is not None, "Expected cleaned mask component"
        geom = extract_mask_geometry(cleaned, w, h)
        assert geom is not None, "Expected extracted geometry"

        err_c = math.hypot(geom["centroid_px"][0] - c["cx"], geom["centroid_px"][1] - c["cy"])
        err_a_pct = 100.0 * abs(geom["area_px"] - expected_area) / expected_area
        err_theta = _angle_diff_deg(geom["orientation_deg"], c["angle"])

        print(
            f"   {c['type']}: centroid_err={err_c:.2f}px, area_err={err_a_pct:.2f}%, "
            f"angle={geom['orientation_deg']:.2f}deg (gt={c['angle']}deg, err={err_theta:.2f}deg)"
        )
        assert err_c <= 1.2, f"Centroid error too high: {err_c}"
        assert err_a_pct <= 3.0, f"Area error too high: {err_a_pct}%"
        assert err_theta <= 1.2, f"Orientation error too high: {err_theta}"

    print("   PASS: Synthetic mask geometry verified.")


def generate_demo_video(video_path: Path, frame_dir: Path, num_frames: int = 120) -> None:
    """
    Create a 640x480 30 FPS video with textured background, colored distractors,
    and a moving/rotating red module that undergoes brief occlusion, complete
    absence, and re-entry.
    """
    video_path.parent.mkdir(parents=True, exist_ok=True)
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    w, h = 640, 480
    rng = np.random.default_rng(7)
    base_bg = np.full((h, w, 3), (52, 58, 64), dtype=np.uint8)
    # Subtle grid & grain texture
    for gx in range(0, w, 40):
        cv2.line(base_bg, (gx, 0), (gx, h), (62, 68, 74), 1)
    for gy in range(0, h, 40):
        cv2.line(base_bg, (0, gy), (w, gy), (62, 68, 74), 1)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    base_bg = np.clip(base_bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (w, h))

    for i in range(num_frames):
        frame = base_bg.copy()

        # Distractor 1: Blue cylinder (moving smoothly on top)
        bx = int(120 + 360 * (i / num_frames))
        cv2.circle(frame, (bx, 95), 28, (205, 95, 35), -1)

        # Distractor 2: Green box (bottom left)
        cv2.rectangle(frame, (65, 345), (145, 415), (55, 175, 65), -1)

        # Target: "the red energy module"
        # Frames 0..54: visible moving & rotating
        # Frames 55..62: occluded behind gray cover bar
        # Frames 63..74: visible again
        # Frames 75..94: completely absent (left workspace)
        # Frames 95..119: re-enters on right side
        target_present = (0 <= i <= 54) or (63 <= i <= 74) or (95 <= i <= 119)
        if target_present:
            if i <= 74:
                tx = 160.0 + 3.2 * i
                ty = 245.0 + 48.0 * math.sin(i * 0.12)
                angle = -25.0 + 0.9 * i
            else:
                tx = 490.0 - 3.0 * (i - 95)
                ty = 250.0 + 25.0 * math.cos((i - 95) * 0.15)
                angle = 18.0 + 0.7 * (i - 95)

            box = cv2.boxPoints(((tx, ty), (94.0, 52.0), angle))
            cv2.fillPoly(frame, [np.int32(np.round(box))], (36, 40, 215))
            # Subtle white label highlight inside module
            inner = cv2.boxPoints(((tx, ty), (30.0, 14.0), angle))
            cv2.fillPoly(frame, [np.int32(np.round(inner))], (185, 190, 230))

        # Occluder pillar drawn on top during frames 53..64
        if 53 <= i <= 64:
            cv2.rectangle(frame, (295, 140), (395, 360), (95, 100, 108), -1)

        writer.write(frame)
        cv2.imwrite(str(frame_dir / f"frame_{i:04d}.png"), frame)

    writer.release()


def test_end_to_end_dual_modes() -> None:
    print("\n[2/3] Running end-to-end dual-mode test (--video + --live frame_dir)...")
    samples_dir = VISION_DIR / "samples"
    video_path = samples_dir / "demo_conveyor.mp4"
    tmp_dir = Path(tempfile.mkdtemp(prefix="atlas_vision_frames_"))

    try:
        generate_demo_video(video_path, tmp_dir, num_frames=120)
        prompt = "the red energy module"

        # Mode A: Complete video file with simulated 120ms async VLM latency at 30 FPS arrival
        out_dir = VISION_DIR / "out"
        res_video = run_pipeline(
            prompt=prompt,
            video=str(video_path),
            output_dir=str(out_dir),
            grounding_mode="mock",
            mock_latency_ms=120.0,
            pace_fps=30.0,
            write_video=True,
        )
        print("   Video mode summary:", json.dumps(res_video))

        tracks = [
            json.loads(line)
            for line in (out_dir / "tracks.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(tracks) == 120
        assert Path(res_video["annotated_video"]).is_file(), "annotated.mp4 missing"

        absent_window = tracks[80:94]
        hallucinated = [r for r in absent_window if r["area_px"] > 0 or r["status"] == "TRACKING"]
        reacquired_window = tracks[100:120]
        reacq_tracking = sum(1 for r in reacquired_window if r["status"] == "TRACKING" and r["area_px"] > 500)

        assert res_video["status_counts"]["TRACKING"] >= 60, "Too few TRACKING frames"
        assert res_video["status_counts"]["LOST"] >= 10, "Expected LOST frames during absence/occlusion"
        assert res_video["status_counts"]["REACQUIRING"] >= 1, "Expected REACQUIRING frames"
        assert len(hallucinated) == 0, f"Hallucinated masks during absence: {hallucinated}"
        assert reacq_tracking >= 12, f"Failed to cleanly re-acquire after absence (got {reacq_tracking}/20)"

        # Mode B: Live frame-directory stream through the exact same core API
        live_out = tmp_dir / "live_out"
        res_live = run_pipeline(
            prompt=prompt,
            live=str(tmp_dir),
            output_dir=str(live_out),
            grounding_mode="mock",
            mock_latency_ms=40.0,
            pace_fps=30.0,
            write_video=False,
        )
        print("   Live dir summary  :", json.dumps(res_live))
        assert res_live["frames_processed"] == 120
        assert res_live["status_counts"]["TRACKING"] >= 60

        print("   PASS: Dual-mode pipeline + LOST -> REACQUIRING -> TRACKING verified.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_cpu_fps_benchmark() -> None:
    print("\n[3/3] Running sustained CPU FPS benchmark (240 frames @ 640x480, 150ms async VLM)...")
    video_path = VISION_DIR / "samples" / "demo_conveyor.mp4"
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    assert len(frames) >= 60

    grounder = VisionGrounder(mode="mock", mock_latency_ms=150.0, reground_interval_ms=800.0)
    pipeline = VisionPipeline(grounder=grounder)
    prompt = "the red energy module"

    # Warm-up 5 frames
    for k in range(5):
        pipeline.process_frame(frames[k], k * 33.33, prompt)
    grounder.wait_for_idle(timeout_s=1.0)

    latencies_ms = []
    total_frames = 240
    t_wall0 = time.perf_counter()
    for i in range(total_frames):
        frame = frames[i % len(frames)]
        t0 = time.perf_counter()
        pipeline.process_frame(frame, i * 33.33, prompt)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_s = time.perf_counter() - t_wall0
    grounder.wait_for_idle(timeout_s=1.0)

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    max_ms = float(np.max(latencies_ms))
    sustained_fps = total_frames / wall_s

    print(
        f"   CPU Benchmark: frames={total_frames} | avg={avg_ms:.2f}ms | p95={p95_ms:.2f}ms | "
        f"max={max_ms:.2f}ms | sustained={sustained_fps:.1f} FPS | async_vlm_calls={grounder.total_requests}"
    )
    assert sustained_fps >= 15.0, f"Sustained FPS {sustained_fps:.2f} below 15.0 FPS requirement"
    print("   PASS: Sustained CPU FPS >= 15.0 FPS verified.")


if __name__ == "__main__":
    test_mask_geometry_unit()
    test_end_to_end_dual_modes()
    test_cpu_fps_benchmark()
    print("\nALL LEVEL 3 VISION TESTS & BENCHMARKS PASSED.")
