# Level 3 — Live Prompt-Driven Object Segmentation & Localization

Independent, non-blocking computer vision pipeline supporting **both** complete video files (`--video`) and live frame-by-frame streams (`--live`) through one core API: `VisionPipeline.process_frame(frame, timestamp_ms, description)`.

---

## Architecture

- **[grounder.py](file:///Users/abhijeetjha/project-atlas/candidate/vision/grounder.py)** (`VisionGrounder`):
  - Runs plain-English grounding on a **background daemon thread** so the per-frame segmentation loop never blocks waiting for slow VLM/LLM API responses.
  - Supports **Live VLM API mode** (OpenAI-compatible `chat/completions` or Gemini REST `generateContent`) via `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`, and `VISION_API_FORMAT`.
  - Includes **Offline / Mock mode** (`--grounding-mode mock` or automatic when no key is set) and **JSON replay mode** (`--grounding-file <file.json>`).
- **[segmenter_tracker.py](file:///Users/abhijeetjha/project-atlas/candidate/vision/segmenter_tracker.py)** (`SegmenterTracker`, `VisionPipeline`):
  - Learns a discriminative foreground-vs-background HSV likelihood LUT + Lab distance model from the grounded region core and outer background ring.
  - Segments each frame inside a velocity-predicted ROI (expanding to full-frame on recovery), cleans the mask with morphological open (`3×3`) + close (`5×5`) + 8-connected component filtering, rejects teleport spikes and low-confidence background noise, and computes **centroid**, **tight AABB**, **oriented bounding box**, **principal-axis angle $\theta$** (from second-order central image moments), and **area** directly from the cleaned binary mask.
- **[runner.py](file:///Users/abhijeetjha/project-atlas/candidate/vision/runner.py)**:
  - Dual-mode CLI producing `out/tracks.jsonl` and `out/annotated.mp4` (mask tint, contour, AABB + OBB, centroid crosshair, principal-axis arrow, status badge, FPS, VLM sync age).
- **[test_and_benchmark.py](file:///Users/abhijeetjha/project-atlas/candidate/vision/test_and_benchmark.py)**:
  - Synthetic rotated-shape geometry unit test, dual-mode sample clip test (`TRACKING` / `REACQUIRING` / `LOST`), and 240-frame CPU FPS benchmark.

---

## Quick Setup (< 2 Minutes)

```bash
cd /Users/abhijeetjha/project-atlas/candidate/vision
pip3 install -r requirements.txt
```

### 1. Run Verification & CPU Benchmark
```bash
python3 test_and_benchmark.py
```
Generates `samples/demo_conveyor.mp4`, `out/tracks.jsonl`, and `out/annotated.mp4`, and verifies geometry accuracy, `LOST -> REACQUIRING -> TRACKING` recovery, and sustained CPU FPS (`>= 15 FPS`).

### 2. Run on a Video File or Live Stream (Offline Mode)
```bash
# Video file
python3 runner.py --prompt "the red energy module" --video samples/demo_conveyor.mp4

# Live webcam (index 0)
python3 runner.py --prompt "the red coffee mug" --live 0 --preview

# Live directory of streaming frames or RTSP/HTTP MJPEG stream
python3 runner.py --prompt "the silver wrench" --live /path/to/frames
```

### 3. Plug In a Live VLM/LLM API Key (Zero Code Edits)
Copy `.env.example` to `.env` (or export environment variables):
```bash
export VISION_API_URL="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
export VISION_API_KEY="YOUR_LIVE_KEY"
export VISION_MODEL="gemini-2.5-flash"

python3 runner.py --prompt "the person holding a backpack" --video /path/to/eval.mp4
```
*(Or OpenAI-compatible: `VISION_API_URL=https://api.openai.com/v1/chat/completions`, `VISION_MODEL=gpt-4o-mini`.)*
