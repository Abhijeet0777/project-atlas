"""
Async Pluggable Plain-English Semantic Grounding Adapter (Level 3).

Supports:
  1. Live VLM/LLM API mode via environment variables / `.env`:
     - VISION_API_URL (OpenAI-compatible chat completions OR Gemini generateContent REST)
     - VISION_API_KEY
     - VISION_MODEL
     - VISION_API_FORMAT (auto | openai | gemini)
  2. File/pasted JSON grounding mode (`--grounding-file path.json`) for offline replay.
  3. Built-in zero-key offline heuristic grounder (color + spatial prompt cues +
     salient object detection) with optional simulated latency to verify non-blocking
     async execution.

All VLM calls execute on a background daemon thread so the fast per-frame
segmentation/tracking loop never blocks waiting for network I/O.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def load_env_file(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from a .env file without overriding existing os.environ."""
    candidates = [env_path] if env_path else [
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for path in candidates:
        if path and path.is_file():
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


@dataclass
class GroundingResult:
    present: bool
    bbox_norm: Optional[List[float]] = None  # [x_min, y_min, x_max, y_max] in [0, 1]
    center_norm: Optional[List[float]] = None  # [cx, cy] in [0, 1]
    color_hint: Optional[str] = None
    confidence: float = 0.0
    source: str = "offline"
    completed_at_ms: float = 0.0
    frame_timestamp_ms: float = 0.0
    latency_ms: float = 0.0
    raw_notes: str = ""


COLOR_HSV_RANGES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "red": [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (180, 255, 255))],
    "crimson": [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (180, 255, 255))],
    "orange": [((10, 100, 80), (24, 255, 255))],
    "yellow": [((22, 90, 80), (36, 255, 255))],
    "gold": [((20, 90, 80), (35, 255, 255))],
    "green": [((38, 70, 50), (85, 255, 255))],
    "cyan": [((85, 80, 70), (102, 255, 255))],
    "teal": [((82, 70, 60), (100, 255, 255))],
    "blue": [((100, 85, 60), (132, 255, 255))],
    "purple": [((130, 60, 50), (162, 255, 255))],
    "magenta": [((142, 70, 60), (168, 255, 255))],
    "pink": [((148, 40, 120), (175, 220, 255))],
    "white": [((0, 0, 200), (180, 45, 255))],
    "silver": [((0, 0, 145), (180, 50, 235))],
    "gray": [((0, 0, 70), (180, 45, 190))],
    "grey": [((0, 0, 70), (180, 45, 190))],
    "black": [((0, 0, 0), (180, 90, 55))],
}


def extract_prompt_hints(description: str) -> Dict[str, Any]:
    """Parse lightweight color and spatial hints from a plain-English object description."""
    text = (description or "").lower()
    words = set(re.findall(r"[a-z0-9_-]+", text))

    colors = [c for c in COLOR_HSV_RANGES if c in words]
    spatial = {
        "left": "left" in words,
        "right": "right" in words,
        "top": "top" in words or "upper" in words,
        "bottom": "bottom" in words or "lower" in words,
        "center": "center" in words or "middle" in words,
    }
    return {"colors": colors, "spatial": spatial, "raw": description}


def _extract_json_block(text: str) -> Dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)
    return json.loads(text)


def _clamp_bbox_norm(box: List[float]) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
    y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


class VisionGrounder:
    """
    Non-blocking semantic grounder that runs VLM/LLM or offline grounding
    on a background worker thread without stalling frame processing.
    """

    def __init__(
        self,
        mode: str = "auto",
        grounding_file: Optional[str] = None,
        mock_latency_ms: float = 0.0,
        reground_interval_ms: float = 1800.0,
        reacquire_cooldown_ms: float = 450.0,
    ) -> None:
        load_env_file()
        self.api_url = os.environ.get("VISION_API_URL", "").strip()
        self.api_key = os.environ.get("VISION_API_KEY", "").strip()
        self.model = os.environ.get("VISION_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        self.api_format = os.environ.get("VISION_API_FORMAT", "auto").strip().lower() or "auto"

        if mode == "auto":
            if grounding_file:
                self.mode = "file"
            elif self.api_url and self.api_key:
                self.mode = "live"
            else:
                self.mode = "mock"
        else:
            self.mode = mode

        if self.mode == "live" and (not self.api_url or not self.api_key):
            raise ValueError(
                "Live grounding mode requires VISION_API_URL and VISION_API_KEY environment variables."
            )

        self.mock_latency_ms = max(0.0, float(mock_latency_ms))
        self.reground_interval_ms = float(reground_interval_ms)
        self.reacquire_cooldown_ms = float(reacquire_cooldown_ms)

        self._file_records: List[Dict[str, Any]] = []
        if grounding_file:
            raw = json.loads(Path(grounding_file).read_text(encoding="utf-8"))
            self._file_records = raw if isinstance(raw, list) else [raw]

        self._lock = threading.Lock()
        self._in_flight = False
        self._last_request_wall_ms = -1e9
        self._last_completed_wall_ms: Optional[float] = None
        self._latest_result: Optional[GroundingResult] = None
        self._delivered_seq = 0
        self._result_seq = 0
        self._worker: Optional[threading.Thread] = None
        self.total_requests = 0
        self.total_failures = 0

    def reset(self) -> None:
        with self._lock:
            self._in_flight = False
            self._last_request_wall_ms = -1e9
            self._last_completed_wall_ms = None
            self._latest_result = None
            self._delivered_seq = 0
            self._result_seq = 0

    def wait_for_idle(self, timeout_s: float = 2.0) -> None:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            with self._lock:
                if not self._in_flight:
                    return
            time.sleep(0.005)

    def poll_latest_result(self) -> Tuple[Optional[GroundingResult], Optional[float]]:
        """
        Return `(new_result_if_unconsumed, vlm_sync_age_ms)` in O(1) without blocking.
        """
        now_ms = time.perf_counter() * 1000.0
        with self._lock:
            age_ms = (
                round(max(0.0, now_ms - self._last_completed_wall_ms), 2)
                if self._last_completed_wall_ms is not None
                else None
            )
            if self._result_seq > self._delivered_seq and self._latest_result is not None:
                self._delivered_seq = self._result_seq
                return self._latest_result, age_ms
            return None, age_ms

    def maybe_request_async(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: float,
        description: str,
        status: str,
        force: bool = False,
    ) -> bool:
        """
        Dispatch a background grounding job if needed and no request is already running.
        Always returns immediately without blocking the frame loop.
        """
        now_ms = time.perf_counter() * 1000.0
        with self._lock:
            if self._in_flight:
                return False

            has_ever_grounded = self._last_completed_wall_ms is not None
            since_last_req = now_ms - self._last_request_wall_ms
            since_last_sync = (
                now_ms - self._last_completed_wall_ms if self._last_completed_wall_ms is not None else 1e9
            )

            should_trigger = force or (not has_ever_grounded)
            if not should_trigger:
                if status in ("LOST", "REACQUIRING") and since_last_req >= self.reacquire_cooldown_ms:
                    should_trigger = True
                elif status == "TRACKING" and since_last_sync >= self.reground_interval_ms:
                    should_trigger = True

            if not should_trigger:
                return False

            self._in_flight = True
            self._last_request_wall_ms = now_ms
            self.total_requests += 1

        # Downscale snapshot for fast upload/inference outside the lock
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 480.0 / max(h, w))
        if scale < 1.0:
            small = cv2.resize(frame_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
        else:
            small = frame_bgr.copy()

        worker = threading.Thread(
            target=self._run_worker,
            args=(small, float(timestamp_ms), description),
            daemon=True,
        )
        self._worker = worker
        worker.start()
        return True

    def _run_worker(self, frame_small: np.ndarray, frame_ts_ms: float, description: str) -> None:
        t_start = time.perf_counter()
        result: Optional[GroundingResult] = None
        try:
            if self.mode == "live":
                result = self._query_live_vlm(frame_small, frame_ts_ms, description)
            elif self.mode == "file":
                result = self._query_file_grounder(frame_ts_ms, description)
            else:
                result = self._query_offline_mock(frame_small, frame_ts_ms, description)
        except Exception as exc:
            with self._lock:
                self.total_failures += 1
            result = GroundingResult(
                present=False,
                confidence=0.0,
                source=f"{self.mode}-error",
                raw_notes=str(exc),
                frame_timestamp_ms=frame_ts_ms,
            )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        now_ms = time.perf_counter() * 1000.0
        if result is not None:
            result.completed_at_ms = now_ms
            result.latency_ms = round(elapsed_ms, 2)

        with self._lock:
            if result is not None and not result.source.endswith("-error"):
                self._latest_result = result
                self._result_seq += 1
                self._last_completed_wall_ms = now_ms
            self._in_flight = False

    def _build_prompt(self, description: str) -> str:
        return (
            "Locate the target object described in plain English in this image.\n"
            f'Target description: "{description}"\n'
            "Respond ONLY with valid JSON matching this exact schema:\n"
            "{\n"
            '  "present": true or false,\n'
            '  "bbox_norm": [x_min, y_min, x_max, y_max],\n'
            '  "center_norm": [cx, cy],\n'
            '  "color_hint": "primary color word or null",\n'
            '  "confidence": 0.0 to 1.0,\n'
            '  "notes": "brief reason"\n'
            "}\n"
            "All coordinates must be normalized floats in [0.0, 1.0] (origin top-left). "
            "If the described object is absent, set \"present\": false and \"bbox_norm\": null."
        )

    def _detect_format(self) -> str:
        if self.api_format in ("openai", "gemini"):
            return self.api_format
        url_l = self.api_url.lower()
        if "generativelanguage.googleapis.com" in url_l or "generatecontent" in url_l:
            return "gemini"
        return "openai"

    def _query_live_vlm(
        self, frame_small: np.ndarray, frame_ts_ms: float, description: str
    ) -> GroundingResult:
        ok, buf = cv2.imencode(".jpg", frame_small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode frame for VLM grounding.")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt = self._build_prompt(description)
        fmt = self._detect_format()

        if fmt == "gemini":
            url = self.api_url
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.api_url
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": 250,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        if fmt == "gemini":
            text = body["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = body["choices"][0]["message"]["content"]

        parsed = _extract_json_block(text)
        present = bool(parsed.get("present", False))
        bbox = parsed.get("bbox_norm")
        if present and isinstance(bbox, list) and len(bbox) == 4:
            clamped = _clamp_bbox_norm(bbox)
            center = parsed.get("center_norm") or [
                round(0.5 * (clamped[0] + clamped[2]), 4),
                round(0.5 * (clamped[1] + clamped[3]), 4),
            ]
            return GroundingResult(
                present=True,
                bbox_norm=clamped,
                center_norm=[float(center[0]), float(center[1])],
                color_hint=parsed.get("color_hint"),
                confidence=float(parsed.get("confidence", 0.9)),
                source=f"live-{fmt}",
                frame_timestamp_ms=frame_ts_ms,
                raw_notes=str(parsed.get("notes", "")),
            )

        return GroundingResult(
            present=False,
            confidence=float(parsed.get("confidence", 0.9)),
            source=f"live-{fmt}",
            frame_timestamp_ms=frame_ts_ms,
            raw_notes=str(parsed.get("notes", "Target absent")),
        )

    def _query_file_grounder(self, frame_ts_ms: float, description: str) -> GroundingResult:
        if self.mock_latency_ms > 0:
            time.sleep(self.mock_latency_ms / 1000.0)
        if not self._file_records:
            return GroundingResult(present=False, source="file-empty", frame_timestamp_ms=frame_ts_ms)

        chosen = self._file_records[0]
        for rec in self._file_records:
            if float(rec.get("timestamp_ms", 0.0)) <= frame_ts_ms:
                chosen = rec
        present = bool(chosen.get("present", False))
        bbox = chosen.get("bbox_norm")
        if present and isinstance(bbox, list) and len(bbox) == 4:
            clamped = _clamp_bbox_norm(bbox)
            return GroundingResult(
                present=True,
                bbox_norm=clamped,
                center_norm=chosen.get("center_norm")
                or [round(0.5 * (clamped[0] + clamped[2]), 4), round(0.5 * (clamped[1] + clamped[3]), 4)],
                color_hint=chosen.get("color_hint") or (extract_prompt_hints(description)["colors"] or [None])[0],
                confidence=float(chosen.get("confidence", 0.95)),
                source="file-replay",
                frame_timestamp_ms=frame_ts_ms,
                raw_notes=str(chosen.get("notes", "")),
            )
        return GroundingResult(
            present=False,
            confidence=0.95,
            source="file-replay",
            frame_timestamp_ms=frame_ts_ms,
            raw_notes="Object absent in grounding file.",
        )

    def _query_offline_mock(
        self, frame_small: np.ndarray, frame_ts_ms: float, description: str
    ) -> GroundingResult:
        """
        Zero-key offline grounder for development/testing: locates candidate object
        using HSV color + spatial cues parsed from the plain-English prompt, or
        foreground saturation/contrast salience if no color word is present.
        """
        if self.mock_latency_ms > 0:
            time.sleep(self.mock_latency_ms / 1000.0)

        h, w = frame_small.shape[:2]
        hints = extract_prompt_hints(description)
        hsv = cv2.cvtColor(frame_small, cv2.COLOR_BGR2HSV)

        if hints["colors"]:
            mask = np.zeros((h, w), dtype=np.uint8)
            for c in hints["colors"]:
                for lo, hi in COLOR_HSV_RANGES[c]:
                    mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            color_hint = hints["colors"][0]
        else:
            # Generic salience fallback: chromatic saturation or strong edge contrast against median bg
            bg_bgr = np.median(frame_small, axis=(0, 1)).astype(np.float32)
            diff = np.linalg.norm(frame_small.astype(np.float32) - bg_bgr, axis=2)
            sat = hsv[:, :, 1].astype(np.float32)
            sal = 0.65 * diff + 0.35 * sat
            thresh = max(35.0, float(np.percentile(sal, 88)))
            mask = (sal >= thresh).astype(np.uint8) * 255
            color_hint = None

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)

        num, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = max(40, int(0.001 * h * w))
        max_area = int(0.65 * h * w)

        best_score = -1.0
        best_box = None
        best_center = None
        spatial = hints["spatial"]

        for idx in range(1, num):
            x, y, bw, bh, area = [int(v) for v in stats[idx]]
            if area < min_area or area > max_area:
                continue
            cx_n = float(centroids[idx][0]) / w
            cy_n = float(centroids[idx][1]) / h
            score = float(area) / (h * w)
            if spatial["left"]:
                score *= max(0.1, 1.3 - cx_n)
            if spatial["right"]:
                score *= max(0.1, 0.3 + cx_n)
            if spatial["top"]:
                score *= max(0.1, 1.3 - cy_n)
            if spatial["bottom"]:
                score *= max(0.1, 0.3 + cy_n)
            if spatial["center"]:
                score *= max(0.1, 1.2 - abs(cx_n - 0.5) - abs(cy_n - 0.5))

            if score > best_score:
                best_score = score
                best_box = _clamp_bbox_norm([x / w, y / h, (x + bw) / w, (y + bh) / h])
                best_center = [round(cx_n, 4), round(cy_n, 4)]

        if best_box is None:
            return GroundingResult(
                present=False,
                color_hint=color_hint,
                confidence=0.85,
                source="offline-mock",
                frame_timestamp_ms=frame_ts_ms,
                raw_notes="No matching foreground region found.",
            )

        return GroundingResult(
            present=True,
            bbox_norm=best_box,
            center_norm=best_center,
            color_hint=color_hint,
            confidence=0.92,
            source="offline-mock",
            frame_timestamp_ms=frame_ts_ms,
            raw_notes="Offline heuristic grounding match.",
        )
