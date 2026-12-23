"""Multi-threaded Producer-Consumer CPU Inference Pipeline for Vietnam Traffic Sign Detection.

Reuses preprocessing, NMS/NMS-free decoding, and CPU runtime adapters from `benchmark_cpu.py`,
adding:
  1. Standardized 82-class Vietnamese/English label loader (`data/processed/classes.csv`)
     with Unicode-safe PIL rendering (diacritics intact).
  2. Synchronous single-image runner (`run_image_inference`) with exact Pre/Infer/Post timing.
  3. Bounded Producer-Consumer video/frame-stream pipeline (`ProducerConsumerPipeline`) with
     OpenVINO `AsyncInferQueue` (`THROUGHPUT`, frame-ordered) for >30 FPS pure-CPU streaming.
  4. CLI utility & self-check (can also assemble a clean dashcam demo MP4 from real street scenes).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ensure sibling imports work whether executed from project root or src/
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from benchmark_cpu import CPURunner, decode_detections, preprocess_bgr_frame
from export_quantize import DEFAULT_MANIFEST, resolve_artifact_path
from sign_verifier import load_verifier

ROOT_DIR = _SRC_DIR.parent
DEFAULT_CLASSES_CSV = ROOT_DIR / "data" / "processed" / "classes.csv"
SHORT_QUEUE_REQUESTS = {"yolo26n": 4, "yolo26n_pa1v2_p2p5": 4, "video_verified": 4, "video_selected": 6}

_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


@dataclass(slots=True)
class InferenceResult:
    frame_idx: int
    frame_bgr: np.ndarray
    boxes: np.ndarray        # (N, 4) xyxy in original pixels
    scores: np.ndarray       # (N,)
    class_ids: np.ndarray    # (N,) int32
    t_pre_ms: float
    t_infer_ms: float
    t_post_ms: float
    t_e2e_ms: float


@lru_cache(maxsize=8)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


@lru_cache(maxsize=4)
def load_class_names(csv_path: str = str(DEFAULT_CLASSES_CSV)) -> dict[int, dict[str, str]]:
    """Load 82 standardized Vietnamese + English class names from data/processed/classes.csv."""
    names: dict[int, dict[str, str]] = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = int(row["ID"])
            en = row["classes-en"].strip()
            vn = row["classes-vn"].strip()
            if vn:
                vn = vn[0].upper() + vn[1:]
            names[cid] = {"en": en, "vn": vn}
    return names


def load_export_manifest(manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Export manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not manifest:
            raise ValueError("empty model inventory")
        for entry in manifest.values():
            artifacts = entry["artifacts"]
            if not artifacts or not entry["input_name"] or not isinstance(entry["nms_free"], bool):
                raise ValueError("invalid model entry")
            for art in artifacts.values():
                if not art["path"] or float(art["size_mb"]) <= 0:
                    raise ValueError("invalid artifact")
                if type(art.get("reclassify", False)) is not bool or (
                    art.get("reclassify") and not (entry["nms_free"] and art.get("verifier_path"))
                ):
                    raise ValueError("reclassify requires an end-to-end detector and a verifier")
                if manifest_path != DEFAULT_MANIFEST:
                    art["path"] = str(resolve_artifact_path(art["path"], manifest_path))
                    if art.get("verifier_path"):
                        art["verifier_path"] = str(resolve_artifact_path(art["verifier_path"], manifest_path))
        return manifest
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid export manifest {manifest_path}: {exc}") from exc


def _class_color_rgb(cid: int, en_name: str) -> tuple[int, int, int]:
    """Semantic RGB box color: red=prohibition, amber=warning, green=green light, blue=mandatory/info."""
    low = en_name.lower()
    if cid == 54 or "green light" in low:
        return (28, 175, 85)
    if cid == 55 or "red light" in low or low.startswith("no ") or "stop" in low or "speed limit" in low or "limit" in low:
        return (220, 48, 48)
    if any(k in low for k in ("danger", "curve", "narrow", "bump", "crossing", "work", "accident", "steep", "uneven", "slippery", "slow", "obstacle", "intersection", "clearance", "traffic light")):
        return (235, 148, 20)
    return (35, 118, 224)


def draw_detections_vn(
    frame_bgr: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    class_names: dict[int, dict[str, str]] | None = None,
    lang: str = "vn",
    hud_lines: list[str] | None = None,
) -> np.ndarray:
    """Draw bounding boxes and Vietnamese Unicode labels onto a BGR frame (returns new BGR array)."""
    names = class_names or load_class_names()
    h, w = frame_bgr.shape[:2]
    font_size = max(13, min(20, int(round(min(h, w) * 0.026))))
    font = _load_font(font_size)
    hud_font = _load_font(max(13, font_size - 1))

    # Draw crisp boxes in OpenCV first, then render Unicode labels via PIL once per frame
    canvas_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(canvas_rgb)
    draw = ImageDraw.Draw(pil_img)

    box_thick = max(2, int(round(min(h, w) / 280)))
    occupied = [tuple(map(int, box)) for box in boxes]
    if hud_lines:
        pad = 6
        line_h = font_size + 4
        max_w = max(draw.textbbox((0, 0), ln, font=hud_font)[2] for ln in hud_lines)
        box_h = len(hud_lines) * line_h + pad * 2
        occupied.append((8, 8, 8 + max_w + pad * 2, 8 + box_h))
    for (x1, y1, x2, y2), sc, cid in zip(boxes, scores, class_ids):
        info = names.get(int(cid), {"en": f"Class {cid}", "vn": f"Lớp {cid}"})
        color = _class_color_rgb(int(cid), info["en"])
        ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        draw.rectangle([ix1, iy1, ix2, iy2], outline=color, width=box_thick)

        label = f"{info.get(lang, info['vn'])} {sc:.0%}"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 3
        width, height = tw + 2 * pad, th + 2 * pad
        lx1 = max(0, min(ix1, w - width))
        rows = [y for offset in range(0, h, height + 2)
                for y in (iy1 - height - offset - 1, iy2 + 1 + offset)
                if 0 <= y <= h - height]
        ly1 = next((y for y in rows if all(
            lx1 + width < left or lx1 > right or y + height < top or y > bottom
            for left, top, right, bottom in occupied
        )), None)
        if ly1 is None:
            continue  # Keep the box and table entry when there is no unobstructed text row.
        if abs(ly1 - iy1) > height + 1 and ly1 != iy2 + 1:
            draw.line((ix1, iy1 if ly1 < iy1 else iy2, ix1, ly1 + height if ly1 < iy1 else ly1), fill=color)
        rect = (lx1, ly1, lx1 + width, ly1 + height)
        occupied.append(rect)
        draw.rectangle(rect, fill=color)
        draw.text((lx1 + pad, ly1 + pad - tb[1]), label, fill=(255, 255, 255), font=font)

    if hud_lines:
        overlay = Image.new("RGBA", (max_w + pad * 2, box_h), (15, 23, 42, 195))
        pil_img.paste(overlay, (8, 8), overlay)
        draw = ImageDraw.Draw(pil_img)
        for idx, ln in enumerate(hud_lines):
            draw.text((8 + pad, 8 + pad + idx * line_h), ln, fill=(248, 250, 252), font=hud_font)

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def build_cpu_runner(
    model_name: str,
    level: str,
    manifest: dict[str, Any] | None = None,
) -> tuple[CPURunner, dict[str, Any]]:
    """Instantiate a synchronous CPURunner from export_manifest.json."""
    mf = manifest or load_export_manifest()
    if model_name not in mf:
        raise KeyError(f"Model '{model_name}' not found in manifest (available: {list(mf.keys())})")
    entry = mf[model_name]
    artifacts = entry["artifacts"]
    if level not in artifacts:
        raise KeyError(f"Level '{level}' not available for '{model_name}' (available: {list(artifacts.keys())})")
    art_path = resolve_artifact_path(artifacts[level]["path"])
    runner = CPURunner(
        level=level,
        artifact_path=art_path,
        input_name=str(entry["input_name"]),
        nms_free=bool(entry["nms_free"]),
        verifier_path=artifacts[level].get("verifier_path"),
        reclassify=artifacts[level].get("reclassify", False),
    )
    meta = {
        "model": model_name,
        "level": level,
        "path": art_path,
        "size_mb": float(artifacts[level]["size_mb"]),
        "imgsz": entry.get("imgsz", 640),
        "nms_free": bool(entry["nms_free"]),
        "input_name": str(entry["input_name"]),
    }
    return runner, meta


def run_image_inference(
    runner: CPURunner,
    frame_bgr: np.ndarray,
    imgsz: int = 640,
    conf_thres: float = 0.25,
    iou_thres: float = 0.60,
    max_det: int = 300,
    frame_idx: int = 0,
) -> InferenceResult:
    """Run synchronous single-frame CPU inference with exact Pre/Infer/Post timing."""
    t0 = time.perf_counter()
    tensor, scale, pad_x, pad_y = preprocess_bgr_frame(frame_bgr, imgsz=imgsz)
    h0, w0 = frame_bgr.shape[:2]
    t1 = time.perf_counter()
    raw_out = runner.infer(tensor)
    t2 = time.perf_counter()
    boxes, scores, class_ids = decode_detections(
        raw_out=raw_out,
        nms_free=runner.nms_free,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        w_orig=w0,
        h_orig=h0,
        conf_thres=conf_thres,
        iou_thres=iou_thres,
        max_det=max_det,
        frame=frame_bgr, verifier=runner.verifier, reclassify=runner.reclassify,
    )
    t3 = time.perf_counter()
    return InferenceResult(
        frame_idx=frame_idx,
        frame_bgr=frame_bgr,
        boxes=boxes,
        scores=scores,
        class_ids=class_ids,
        t_pre_ms=(t1 - t0) * 1000.0,
        t_infer_ms=(t2 - t1) * 1000.0,
        t_post_ms=(t3 - t2) * 1000.0,
        t_e2e_ms=(t3 - t0) * 1000.0,
    )


class ProducerConsumerPipeline:
    """Bounded Producer-Consumer CPU inference pipeline with OpenVINO AsyncInferQueue support.

    Stages:
      - Producer thread: reads/decodes BGR frames & runs letterbox preprocessing (`T_pre`) into bounded queue.
      - Consumer stage:
          * OpenVINO (`async_ov=True`): dispatches tensors into `ov.AsyncInferQueue(PERFORMANCE_HINT=THROUGHPUT)`
            and reorders completed frames strictly by `frame_idx`.
          * PyTorch / ONNX / sync OpenVINO: runs `CPURunner.infer` in a dedicated consumer thread.
      - Caller consumes ordered `InferenceResult` items from `out_queue` with backpressure & clean stop.
    """

    def __init__(
        self,
        model_name: str,
        level: str,
        conf_thres: float = 0.25,
        iou_thres: float = 0.60,
        max_det: int = 300,
        async_ov: bool = True,
        queue_size: int = 16,
        manifest: dict[str, Any] | None = None,
        *,
        num_requests: int | None = None,
        tiled: bool = False,
    ):
        mf = manifest or load_export_manifest()
        entry = mf[model_name]
        art = entry["artifacts"][level]
        self.model_name = model_name
        self.level = level
        self.artifact_path = resolve_artifact_path(art["path"])
        self.size_mb = float(art["size_mb"])
        self.imgsz = entry.get("imgsz", 640)
        self.nms_free = bool(entry["nms_free"])
        self.reclassify = art.get("reclassify", False)
        self.input_name = str(entry["input_name"])
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.max_det = int(max_det)
        self.queue_size = int(queue_size)
        self.tiled = tiled
        self.use_async_ov = bool(async_ov and level.startswith("openvino"))
        if num_requests is not None and (
            not self.use_async_ov or type(num_requests) is not int or num_requests < 1
        ):
            raise ValueError("num_requests must be a positive integer for OpenVINO Async")

        self._ov_compiled = None
        self._nreq = 1
        self._sync_runner: CPURunner | None = None

        if self.use_async_ov:
            import openvino as ov

            core = ov.Core()
            ov_model = core.read_model(str(self.artifact_path))
            self._ov_compiled = core.compile_model(ov_model, "CPU", {"PERFORMANCE_HINT": "THROUGHPUT"})
            self._nreq = num_requests or max(2, int(self._ov_compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")))
            self.verifier = load_verifier(art.get("verifier_path"))
        else:
            self._sync_runner, _ = build_cpu_runner(model_name, level, manifest=mf)
            self.verifier = self._sync_runner.verifier

    @property
    def num_requests(self) -> int:
        return self._nreq

    def stream_frames(
        self,
        frame_source: Iterator[np.ndarray],
        stop_event: threading.Event | None = None,
    ) -> Iterator[InferenceResult]:
        """Yield ordered `InferenceResult` objects from any BGR frame iterator."""
        if not self.tiled:
            yield from self._stream_inputs(frame_source, stop_event)
            return
        originals = deque()

        def views():
            for frame in frame_source:
                if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[1] < 3:
                    raise ValueError("Expected a BGR video frame")
                offset = frame.shape[1] * 7 // 16
                originals.append(frame)
                yield frame[:, :frame.shape[1] - offset]
                yield frame[:, offset:]

        parts = self._stream_inputs(views(), stop_event)
        try:
            for left in parts:
                right = next(parts, None)
                if right is None:
                    if stop_event is not None and stop_event.is_set():
                        return
                    raise RuntimeError("Missing right view")
                frame = originals.popleft()
                start = time.perf_counter()
                # Assign each centre in the overlap to one half only.
                width = frame.shape[1]
                right.boxes[:, [0, 2]] += width - right.frame_bgr.shape[1]
                boxes = np.concatenate((left.boxes, right.boxes))
                right_half = boxes[:, 0] + boxes[:, 2] >= width
                keep = right_half == (np.arange(len(boxes)) >= len(left.boxes))
                scores = np.concatenate((left.scores, right.scores))[keep]
                ids = np.concatenate((left.class_ids, right.class_ids))[keep]
                pre = left.t_pre_ms + right.t_pre_ms
                infer = left.t_infer_ms + right.t_infer_ms
                post = left.t_post_ms + right.t_post_ms + (time.perf_counter() - start) * 1000
                yield InferenceResult(left.frame_idx // 2, frame, boxes[keep], scores, ids,
                                      pre, infer, post, pre + infer + post)
        finally:
            parts.close()

    def _stream_inputs(self, frame_source, stop_event):
        if self.queue_size < 1:
            raise ValueError("queue_size must be positive")
        stop = stop_event or threading.Event()
        in_q = queue.Queue(self.queue_size)
        out_q = queue.Queue(self.queue_size)
        # Bound frames awaiting reordering even if the first request finishes last.
        slots = threading.Semaphore(self.queue_size + self._nreq)
        sentinel = object()
        errors = []

        def put(q, value):
            while not stop.is_set():
                try:
                    q.put(value, timeout=0.05)
                    return
                except queue.Full:
                    continue

        def items(q):
            while not stop.is_set():
                try:
                    item = q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is sentinel:
                    break
                yield item

        def fail(exc):
            errors.append(exc)
            stop.set()

        def producer():
            try:
                for idx, frame in enumerate(frame_source):
                    while not slots.acquire(timeout=0.05):
                        if stop.is_set():
                            return
                    if stop.is_set():
                        break
                    t0 = time.perf_counter()
                    tensor, scale, px, py = preprocess_bgr_frame(frame, imgsz=self.imgsz)
                    pre_ms = (time.perf_counter() - t0) * 1000
                    put(in_q, (tensor, (idx, frame, scale, px, py, pre_ms)))
            except BaseException as exc:
                fail(exc)
            finally:
                put(in_q, sentinel)

        def finish(raw, data, submitted, received):
            idx, frame, scale, px, py, pre_ms = data
            h, w = frame.shape[:2]
            boxes, scores, ids = decode_detections(
                raw, self.nms_free, scale, px, py, w, h, self.conf_thres, self.iou_thres, self.max_det,
                frame=frame, verifier=self.verifier, reclassify=self.reclassify
            )
            infer_ms = (received - submitted) * 1000
            post_ms = (time.perf_counter() - received) * 1000
            put(out_q, InferenceResult(idx, frame, boxes, scores, ids, pre_ms, infer_ms, post_ms,
                                       pre_ms + infer_ms + post_ms))

        def on_done(request, userdata):
            try:
                received = time.perf_counter()
                data, submitted = userdata
                finish(request.get_output_tensor(0).data.copy(), data, submitted, received)
            except BaseException as exc:
                fail(exc)

        def consumer():
            try:
                if self.use_async_ov:
                    import openvino as ov

                    requests = ov.AsyncInferQueue(self._ov_compiled, self._nreq)
                    requests.set_callback(on_done)
                    try:
                        for tensor, data in items(in_q):
                            requests.start_async({0: tensor}, (data, time.perf_counter()))
                    finally:
                        requests.wait_all()
                else:
                    for tensor, data in items(in_q):
                        submitted = time.perf_counter()
                        finish(self._sync_runner.infer(tensor), data, submitted, time.perf_counter())
            except BaseException as exc:
                fail(exc)
            finally:
                put(out_q, sentinel)

        t_prod = threading.Thread(target=producer, name="video-producer", daemon=True)
        t_cons = threading.Thread(target=consumer, name="cpu-consumer", daemon=True)
        t_prod.start()
        t_cons.start()
        pending = {}
        next_idx = 0
        try:
            for result in items(out_q):
                pending[result.frame_idx] = result
                while next_idx in pending and not stop.is_set():
                    slots.release()
                    yield pending.pop(next_idx)
                    next_idx += 1
            if errors:
                raise errors[0]
            if pending and not stop.is_set():
                raise RuntimeError(f"Missing inference result for frame {next_idx}")
        finally:
            stop.set()
            t_prod.join(timeout=5)
            t_cons.join(timeout=5)

    def process_video(
        self,
        video_path: Path | str,
        out_path: Path | str | None = None,
        max_frames: int = 0,
        draw: bool = True,
        lang: str = "vn",
        progress_cb: Any = None,
    ) -> dict[str, Any]:
        """Process an MP4/AVI video end-to-end, optionally writing an annotated output video."""
        if max_frames < 0:
            raise ValueError("max_frames must be nonnegative")
        if out_path is not None and Path(out_path).resolve() == Path(video_path).resolve():
            raise ValueError("Video input and output must be different files")
        names = load_class_names() if draw and out_path is not None else None
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if max_frames > 0 and total_est > 0:
            total_est = min(total_est, max_frames)

        writer = None
        if out_path is not None:
            out_p = Path(out_path)
            if out_p.exists():
                cap.release()
                raise FileExistsError(out_p)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_p), fourcc, fps_in, (w, h))

            if not writer.isOpened():
                cap.release()
                raise RuntimeError(f"Cannot write video: {out_p}")

        starts = deque()
        latency = []

        def frame_gen() -> Iterator[np.ndarray]:
            n = 0
            while True:
                if max_frames > 0 and n >= max_frames:
                    break
                started = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                starts.append(started)
                n += 1
                yield frame

        pre_list, inf_list, post_list = [], [], []
        total_dets = 0
        n_frames = 0

        t0 = time.perf_counter()
        stream = self.stream_frames(frame_gen())
        try:
            for res in stream:
                if res.frame_idx != n_frames:
                    raise RuntimeError(f"Expected frame {n_frames}, got {res.frame_idx}")
                latency.append((time.perf_counter() - starts.popleft()) * 1000)
                n_frames += 1
                pre_list.append(res.t_pre_ms)
                inf_list.append(res.t_infer_ms)
                post_list.append(res.t_post_ms)
                total_dets += len(res.boxes)
                if writer is not None:
                    if draw:
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        hud = [
                            f"{self.model_name.upper()} | {self.level} ({self.size_mb:.2f} MB)",
                            f"Stream: {n_frames / elapsed:.1f} FPS | Detections: {len(res.boxes)}",
                        ]
                        vis = draw_detections_vn(res.frame_bgr, res.boxes, res.scores, res.class_ids, names, lang=lang, hud_lines=hud)
                        writer.write(vis)
                    else:
                        writer.write(res.frame_bgr)
                if progress_cb is not None and total_est > 0:
                    progress_cb(min(1.0, n_frames / total_est), n_frames, total_est)
        finally:
            stream.close()
            cap.release()
            if writer is not None:
                writer.release()

        if not n_frames:
            raise ValueError(f"No decodable frames: {video_path}")
        if total_est > 0 and n_frames < total_est:
            raise ValueError(f"Decoded only {n_frames} of {total_est} frames: {video_path}")
        wall_sec = max(1e-6, time.perf_counter() - t0)
        return {
            "model": self.model_name,
            "level": self.level,
            "async_ov": self.use_async_ov,
            "nreq": self._nreq,
            "frames": n_frames,
            "total_detections": total_dets,
            "wall_sec": round(wall_sec, 3),
            "throughput_fps": n_frames / wall_sec,
            "latency_mean_ms": round(float(np.mean(latency)), 2),
            "latency_p50_ms": round(float(np.median(latency)), 2),
            "latency_p95_ms": round(float(np.percentile(latency, 95)), 2),
            "avg_ms_per_frame": round(wall_sec * 1000.0 / max(1, n_frames), 2),
            "mean_t_pre_ms": round(float(np.mean(pre_list)) if pre_list else 0.0, 2),
            "mean_t_infer_ms": round(float(np.mean(inf_list)) if inf_list else 0.0, 2),
            "mean_t_post_ms": round(float(np.mean(post_list)) if post_list else 0.0, 2),
        }


def build_street_demo_video(
    out_mp4: Path,
    img_dir: Path = ROOT_DIR / "data" / "processed" / "test" / "images",
    lbl_dir: Path = ROOT_DIR / "data" / "processed" / "test" / "labels",
    num_scenes: int = 36,
    hold_frames: int = 6,
    fps: float = 24.0,
    size: tuple[int, int] = (960, 540),
) -> Path:
    """Assemble a crisp dashcam-style MP4 from clean test street scenes (>=2 signs/frame) for offline testing."""
    candidates: list[tuple[int, Path]] = []
    for img_p in sorted(img_dir.glob("*.jpg")):
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        lines = [ln for ln in lbl_p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if len(ln.split()) == 5]
        # Prefer street scenes with multiple real-size signs (skip single huge cropped signs)
        if len(lines) < 2:
            continue
        areas = [float(ln.split()[3]) * float(ln.split()[4]) for ln in lines]
        if max(areas) > 0.20:
            continue
        candidates.append((len(lines), img_p))

    candidates.sort(key=lambda x: (-x[0], x[1].name))
    selected = [p for _, p in candidates[:num_scenes]]
    if not selected:
        selected = sorted(img_dir.glob("*.jpg"))[:num_scenes]

    if not selected:
        raise FileNotFoundError(f"No demo images in {img_dir}")
    if out_mp4.exists():
        raise FileExistsError(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write demo: {out_mp4}")
    w_t, h_t = size
    try:
        for p in selected:
            im = cv2.imread(str(p))
            if im is None:
                raise ValueError(f"Cannot read demo image: {p}")
            # Letterbox nicely onto 16:9 canvas with dark slate border
            h0, w0 = im.shape[:2]
            sc = min(w_t / w0, h_t / h0)
            nw, nh = int(round(w0 * sc)), int(round(h0 * sc))
            resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((h_t, w_t, 3), (18, 22, 28), dtype=np.uint8)
            x0, y0 = (w_t - nw) // 2, (h_t - nh) // 2
            canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
            for _ in range(hold_frames):
                writer.write(canvas)
    finally:
        writer.release()
    return out_mp4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-threaded CPU inference pipeline for Vietnam traffic signs.")
    parser.add_argument("--model", type=str, default="yolo26n", help="Model key in export_manifest.json")
    parser.add_argument("--level", type=str, default="openvino_int8", help="Deployment level")
    parser.add_argument("--video", type=Path, default=None, help="Input video path")
    parser.add_argument("--out", type=Path, default=None, help="Optional annotated output MP4 path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional max frames limit (0=all)")
    parser.add_argument("--no-draw", action="store_true", help="Benchmark stream throughput without rendering video")
    parser.add_argument("--make-demo-video", type=Path, default=None, help="Generate a street demo MP4 at this path")
    parser.add_argument("--self-check", action="store_true", help="Run Producer-Consumer ordering & >30 FPS self-check")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.make_demo_video is not None:
        mp4 = build_street_demo_video(args.make_demo_video)
        print(f"[OK] Built demo street video: {mp4} ({mp4.stat().st_size / 1024**2:.2f} MB)")
        if args.video is None and not args.self_check:
            return

    if args.self_check:
        names = load_class_names()
        assert len(names) == 82, f"Expected 82 classes, got {len(names)}"
        assert names[31]["vn"] == "Cấm xe máy rẽ trái", f"Class 31 mismatch: {names[31]}"

        test_imgs = sorted((ROOT_DIR / "data" / "processed" / "test" / "images").glob("*.jpg"))[:150]
        frames = [cv2.imread(str(p)) for p in test_imgs]
        assert len(frames) == 150 and all(im is not None for im in frames), "Missing or invalid self-check frames"
        pipe = ProducerConsumerPipeline(args.model, args.level, conf_thres=args.conf, async_ov=True)

        # Warmup 15 frames
        _ = list(pipe.stream_frames(iter(frames[:15])))

        t0 = time.perf_counter()
        indices: list[int] = []
        total_dets = 0
        sample_vis = None
        for res in pipe.stream_frames(iter(frames)):
            indices.append(res.frame_idx)
            total_dets += len(res.boxes)
            if sample_vis is None and len(res.boxes) > 0:
                sample_vis = draw_detections_vn(res.frame_bgr, res.boxes, res.scores, res.class_ids, names)
                assert sample_vis.shape == res.frame_bgr.shape, "Unicode drawing changed dimensions"
        dt = time.perf_counter() - t0
        fps = len(indices) / dt

        assert indices == list(range(len(frames))), "Frame order violated in AsyncInferQueue!"
        assert sample_vis is not None, "Unicode draw failed!"
        print(f"Throughput >30 FPS: {'PASS' if fps > 30 else 'FAIL'}")
        print(
            f"[OK] Producer-Consumer self-check passed: {args.model}|{args.level} (nreq={pipe.num_requests}) | "
            f"frames={len(indices)} strictly ordered | dets={total_dets} | FPS={fps:.2f} ({dt*1000/len(indices):.2f} ms/frame)"
        )
        return

    if args.video is None:
        raise SystemExit("Provide --video <path>, --make-demo-video <path>, or --self-check")

    pipe = ProducerConsumerPipeline(args.model, args.level, conf_thres=args.conf, async_ov=True)
    stats = pipe.process_video(args.video, out_path=args.out, max_frames=args.max_frames, draw=not args.no_draw)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
