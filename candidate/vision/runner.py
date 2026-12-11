"""
Unified Dual-Mode Runner & Visual Overlay Renderer (Level 3).

Supports BOTH:
  - Complete video files:  `python3 runner.py --prompt "the red module" --video samples/demo.mp4`
  - Live frame streams:    `python3 runner.py --prompt "the red module" --live <camera_idx|frame_dir|stream_url>`

Both input modes call the exact same `VisionPipeline.process_frame(frame, timestamp_ms, description)` API.
Outputs:
  - `<output_dir>/tracks.jsonl`
  - `<output_dir>/annotated.mp4`
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import VisionGrounder  # noqa: E402
from segmenter_tracker import VisionPipeline  # noqa: E402


STATUS_COLORS = {
    "TRACKING": (60, 210, 75),       # Green (BGR)
    "REACQUIRING": (0, 185, 255),    # Amber
    "LOST": (60, 60, 235),           # Red
}


def draw_overlay(
    frame_bgr: np.ndarray,
    pipeline: VisionPipeline,
    record: Dict[str, Any],
    prompt: str,
) -> np.ndarray:
    """Render semi-transparent mask, contour, AABB/OBB, centroid, orientation arrow, and HUD."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    status = record["status"]
    badge_color = STATUS_COLORS.get(status, (200, 200, 200))

    # 1. Semi-transparent binary mask overlay + cleaned contour
    mask = pipeline.last_mask_full
    if mask is not None and record["area_px"] > 0:
        fg_idx = mask > 0
        tint = np.zeros_like(vis)
        tint[:, :] = (230, 210, 40)  # Cyan-teal overlay
        vis[fg_idx] = cv2.addWeighted(vis[fg_idx], 0.55, tint[fg_idx], 0.45, 0)

        if pipeline.last_contour_full is not None:
            cv2.drawContours(vis, [pipeline.last_contour_full], -1, (0, 255, 180), 2)

        if pipeline.last_obb_full is not None:
            pts = np.array(pipeline.last_obb_full, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (255, 180, 40), 2)

    # 2. Tight AABB, centroid crosshair, and principal-axis orientation arrow
    if record["bbox"] is not None:
        bx, by, bw, bh = record["bbox"]
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), badge_color, 1, cv2.LINE_AA)

    if record["centroid_px"] is not None:
        cx, cy = int(round(record["centroid_px"][0])), int(round(record["centroid_px"][1]))
        cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.circle(vis, (cx, cy), 4, badge_color, -1)

        if record["orientation_deg"] is not None:
            theta = math.radians(record["orientation_deg"])
            arrow_len = max(28, min(70, int(0.45 * max(record["bbox"][2], record["bbox"][3]))))
            ax = int(round(cx + arrow_len * math.cos(theta)))
            ay = int(round(cy + arrow_len * math.sin(theta)))
            cv2.arrowedLine(vis, (cx, cy), (ax, ay), (0, 240, 255), 2, cv2.LINE_AA, tipLength=0.25)

    # 3. Top HUD banner
    cv2.rectangle(vis, (0, 0), (w, 56), (18, 22, 28), -1)
    cv2.rectangle(vis, (10, 10), (146, 44), badge_color, -1)
    cv2.putText(vis, status, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 2, cv2.LINE_AA)

    short_prompt = prompt if len(prompt) <= 44 else prompt[:41] + "..."
    cv2.putText(vis, f'Prompt: "{short_prompt}"', (158, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    age_str = f"{record['vlm_sync_age_ms']:.0f}ms" if record["vlm_sync_age_ms"] is not None else "pending"
    angle_str = f"{record['orientation_deg']:.1f}deg" if record["orientation_deg"] is not None else "--"
    hud2 = f"FPS:{record['fps_instant']:.1f} | Area:{record['area_px']}px ({record['area_pct']:.1f}%) | Theta:{angle_str} | VLM age:{age_str}"
    cv2.putText(vis, hud2, (158, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (175, 200, 225), 1, cv2.LINE_AA)

    return vis


def iter_video_frames(video_path: str, max_frames: Optional[int] = None) -> Tuple[float, Iterator[Tuple[np.ndarray, float]]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 240.0:
        fps = 30.0

    def _gen() -> Iterator[Tuple[np.ndarray, float]]:
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if ts_ms <= 0 and idx > 0:
                    ts_ms = idx * (1000.0 / fps)
                yield frame, float(ts_ms)
                idx += 1
        finally:
            cap.release()

    return float(fps), _gen()


def iter_live_frames(
    live_source: str, max_frames: Optional[int] = None, default_fps: float = 30.0
) -> Tuple[float, Iterator[Tuple[np.ndarray, float]]]:
    path_cand = Path(live_source)
    if path_cand.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        files = sorted([p for p in path_cand.iterdir() if p.suffix.lower() in exts])
        if not files:
            raise RuntimeError(f"No image frames found in directory: {live_source}")

        def _dir_gen() -> Iterator[Tuple[np.ndarray, float]]:
            t0 = time.perf_counter()
            for idx, img_path in enumerate(files):
                if max_frames is not None and idx >= max_frames:
                    break
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                yield frame, idx * (1000.0 / default_fps) if default_fps > 0 else (time.perf_counter() - t0) * 1000.0

        return default_fps, _dir_gen()

    src: Any = 0 if live_source.lower() == "camera" else (int(live_source) if live_source.isdigit() else live_source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open live source: {live_source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 240.0:
        fps = default_fps

    def _stream_gen() -> Iterator[Tuple[np.ndarray, float]]:
        t0 = time.perf_counter()
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, (time.perf_counter() - t0) * 1000.0
                idx += 1
        finally:
            cap.release()

    return float(fps), _stream_gen()


def run_pipeline(
    prompt: str,
    video: Optional[str] = None,
    live: Optional[str] = None,
    output_dir: str = str(VISION_DIR / "out"),
    grounding_mode: str = "auto",
    grounding_file: Optional[str] = None,
    mock_latency_ms: float = 0.0,
    max_frames: Optional[int] = None,
    pace_fps: Optional[float] = None,
    write_video: bool = True,
    preview: bool = False,
) -> Dict[str, Any]:
    if bool(video) == bool(live):
        raise ValueError("Provide exactly one of --video <file> or --live <camera|frame_dir|stream>.")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_path = out_path / "tracks.jsonl"
    video_out_path = out_path / "annotated.mp4"

    grounder = VisionGrounder(
        mode=grounding_mode,
        grounding_file=grounding_file,
        mock_latency_ms=mock_latency_ms,
    )
    pipeline = VisionPipeline(grounder=grounder)

    if video:
        fps, frame_iter = iter_video_frames(video, max_frames=max_frames)
        if pace_fps is None and grounder.mode == "live":
            pace_fps = fps
    else:
        fps, frame_iter = iter_live_frames(str(live), max_frames=max_frames)

    writer: Optional[cv2.VideoWriter] = None
    records = []
    proc_times_ms = []

    with tracks_path.open("w", encoding="utf-8") as jf:
        for frame_bgr, ts_ms in frame_iter:
            t0 = time.perf_counter()
            rec = pipeline.process_frame(frame_bgr, ts_ms, prompt)
            proc_ms = (time.perf_counter() - t0) * 1000.0
            proc_times_ms.append(proc_ms)
            records.append(rec)
            jf.write(json.dumps(rec) + "\n")

            if write_video or preview:
                vis = draw_overlay(frame_bgr, pipeline, rec, prompt)
                if write_video:
                    if writer is None:
                        vh, vw = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(video_out_path), fourcc, max(1.0, fps), (vw, vh))
                    writer.write(vis)
                if preview:
                    try:
                        cv2.imshow("ATLAS Level 3 Vision", vis)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except cv2.error:
                        preview = False

            if pace_fps and pace_fps > 0:
                target_s = 1.0 / pace_fps
                rem = target_s - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)

    if writer is not None:
        writer.release()
    if preview:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    grounder.wait_for_idle(timeout_s=1.0)

    avg_ms = float(np.mean(proc_times_ms)) if proc_times_ms else 0.0
    p95_ms = float(np.percentile(proc_times_ms, 95)) if proc_times_ms else 0.0
    sustained_fps = round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0

    counts = {s: sum(1 for r in records if r["status"] == s) for s in ("TRACKING", "REACQUIRING", "LOST")}
    return {
        "prompt": prompt,
        "frames_processed": len(records),
        "grounder_mode": grounder.mode,
        "vlm_requests": grounder.total_requests,
        "avg_frame_ms": round(avg_ms, 3),
        "p95_frame_ms": round(p95_ms, 3),
        "sustained_fps": sustained_fps,
        "status_counts": counts,
        "tracks_file": str(tracks_path),
        "annotated_video": str(video_out_path) if write_video and writer is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ATLAS Level 3 — Prompt-Driven Segmentation & Localization")
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    parser.add_argument("--video", default=None, help="Path to complete video file (e.g., demo.mp4)")
    parser.add_argument("--live", default=None, help="Live source: camera | <index> | <frame_dir> | <stream_url>")
    parser.add_argument("--output-dir", default=str(VISION_DIR / "out"), help="Output directory")
    parser.add_argument("--grounding-mode", default="auto", choices=["auto", "live", "mock", "file"])
    parser.add_argument("--grounding-file", default=None, help="Optional JSON file of VLM grounding responses")
    parser.add_argument("--mock-latency-ms", type=float, default=0.0, help="Simulated async VLM latency (ms)")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frame limit")
    parser.add_argument("--pace-fps", type=float, default=None, help="Optional frame arrival pacing (FPS) for real-time video playback")
    parser.add_argument("--no-video-out", action="store_true", help="Skip writing annotated.mp4")
    parser.add_argument("--preview", action="store_true", help="Show live OpenCV preview window if GUI available")
    args = parser.parse_args()

    summary = run_pipeline(
        prompt=args.prompt,
        video=args.video,
        live=args.live,
        output_dir=args.output_dir,
        grounding_mode=args.grounding_mode,
        grounding_file=args.grounding_file,
        mock_latency_ms=args.mock_latency_ms,
        max_frames=args.max_frames,
        pace_fps=args.pace_fps,
        write_video=not args.no_video_out,
        preview=args.preview,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
