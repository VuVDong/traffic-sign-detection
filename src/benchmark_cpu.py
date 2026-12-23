"""Pure-CPU Benchmark, COCO Quantization Accuracy Audit & Pareto Frontier Generator.

Measures the deployment levels available for every model in the manifest:
  1. pytorch_fp32   (PyTorch CPU FP32 baseline)
  2. onnx_fp32      (ONNX Runtime CPU FP32 — onnxslim simplified)
  3. openvino_fp16  (OpenVINO CPU FP16 IR)
  4. onnx_int8      (ONNX Runtime CPU INT8 QDQ PTQ)
  5. openvino_int8  (OpenVINO CPU INT8 NNCF PTQ)
  [+ openvino_int8_mixed if present in export_manifest.json]

Per configuration (batch_size=1, pure CPU, no UI overhead):
  - Latency profiling (warmup + >=500 frames from the processed test split):
      T_pre, T_infer, T_post, T_e2e (mean & P95), FPS (KPI > 30 FPS), size_mb, peak_ram_mb
  - Full processed test COCO accuracy (1,013 images):
      mAP@50, mAP@50-95, AP_S, AR_small, Long-Tail mAP@50, Flip-Sens mAP@50, Street mAP@50,
      and delta vs FP32 baseline (KPI drop < 2 percentage points)
  - Generates Pareto Frontier & latency/quantization charts under reports/benchmark/

Example usage:
  .venv/Scripts/python.exe src/benchmark_cpu.py
  .venv/Scripts/python.exe src/benchmark_cpu.py --models yolo11n yolo26n --num-frames 500
  .venv/Scripts/python.exe src/benchmark_cpu.py --skip-existing --plot-only
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd
import psutil
import torch
from pycocotools.coco import COCO
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate import (
    build_coco_gt,
    extract_per_class_metrics,
    resolve_split_dirs,
    run_coco_eval,
)
from export_quantize import DEFAULT_MANIFEST, file_size_mb, letterbox_bgr, resolve_artifact_path
from sign_verifier import load_verifier, rescore

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
LEVEL_ORDER = (
    "pytorch_fp32",
    "onnx_fp32",
    "openvino_fp16",
    "onnx_int8",
    "openvino_int8",
    "openvino_int8_mixed",
)


def preprocess_bgr_frame(
    img_bgr: np.ndarray,
    imgsz: int | tuple[int, int] = 640,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, float, float]:
    """Letterbox a BGR image to NCHW float32 RGB and return scale and top-left padding."""
    padded, scale, left, top = letterbox_bgr(img_bgr, imgsz, pad_value)
    tensor = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=True, crop=False)
    return tensor, scale, float(left), float(top)


def decode_detections(
    raw_out: np.ndarray,
    nms_free: bool,
    scale: float,
    pad_x: float,
    pad_y: float,
    w_orig: int,
    h_orig: int,
    conf_thres: float,
    iou_thres: float = 0.60,
    max_det: int = 300,
    *,
    frame=None,
    verifier=None,
    reclassify=False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw model output into (xyxy_orig, scores, class_ids) in original image pixels."""
    if nms_free:
        # YOLO26 end2end output: [1, N, 6] -> [x1, y1, x2, y2, score, cls_id]
        preds = raw_out[0]
        # sqrt(detector * classifier) can reach the threshold only if detector >= threshold².
        floor = max(.001, conf_thres**2) if verifier is not None else conf_thres
        mask = preds[:, 4] >= floor
        preds = preds[mask]
        if len(preds) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int32)
        if len(preds) > max_det:
            order = np.argsort(-preds[:, 4])[:max_det]
            preds = preds[order]
        xyxy = preds[:, :4].astype(np.float32, copy=True)
        scores = preds[:, 4].astype(np.float32, copy=False)
        cls_ids = np.rint(preds[:, 5]).astype(np.int32)
    else:
        # YOLO11 raw output: [1, 4 + nc, 8400] -> transpose to [8400, 4 + nc]
        preds = raw_out[0].T
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(preds)), cls_ids]
        mask = scores >= conf_thres
        if not np.any(mask):
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int32)
        boxes_xywh = preds[mask, :4]
        scores = scores[mask].astype(np.float32, copy=False)
        cls_ids = cls_ids[mask].astype(np.int32, copy=False)

        # Cap pre-NMS candidates (standard Ultralytics max_nms=30000; 8400 is already <= 30000)
        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5
        w = boxes_xywh[:, 2]
        h = boxes_xywh[:, 3]

        # Class-aware NMS via coordinate offset (avoids PyTorch dependency on CPU deployment)
        offsets = cls_ids.astype(np.float32) * 7680.0
        nms_boxes = np.stack([x1 + offsets, y1 + offsets, w, h], axis=1).tolist()
        keep_idx = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), score_threshold=conf_thres, nms_threshold=iou_thres)
        if len(keep_idx) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int32)
        keep = np.asarray(keep_idx, dtype=np.int32).ravel()
        if len(keep) > max_det:
            keep = keep[np.argsort(-scores[keep])[:max_det]]
        x1_k, y1_k, w_k, h_k = x1[keep], y1[keep], w[keep], h[keep]
        xyxy = np.stack([x1_k, y1_k, x1_k + w_k, y1_k + h_k], axis=1).astype(np.float32)
        scores = scores[keep]
        cls_ids = cls_ids[keep]

    # Map coordinates from letterboxed imgsz back to original image pixels
    xyxy[:, [0, 2]] = np.clip((xyxy[:, [0, 2]] - pad_x) / scale, 0.0, float(w_orig))
    xyxy[:, [1, 3]] = np.clip((xyxy[:, [1, 3]] - pad_y) / scale, 0.0, float(h_orig))
    if verifier is not None:
        if frame is None or not nms_free:
            raise ValueError("Sign verification requires a frame and an end-to-end detector")
        return rescore(frame, xyxy, scores, cls_ids, verifier, conf_thres, reclassify=reclassify)
    return xyxy, scores, cls_ids


class CPURunner:
    """Thin uniform inference wrapper for PyTorch CPU, ONNX Runtime CPU, and OpenVINO CPU."""

    def __init__(self, level: str, artifact_path: Path, input_name: str, nms_free: bool, verifier_path=None,
                 reclassify=False) -> None:
        self.reclassify = reclassify
        self.verifier = load_verifier(verifier_path)
        self.level = level
        self.path = artifact_path
        self.input_name = input_name
        self.nms_free = nms_free
        self._mode = ""

        if level == "pytorch_fp32":
            from ultralytics import YOLO

            yolo = YOLO(str(artifact_path))
            nn_model = yolo.model
            if hasattr(nn_model, "end2end"):
                # Must set end2end BEFORE fuse() so YOLO26 fuses its one-to-one NMS-free head
                nn_model.end2end = nms_free
            nn_model.fuse()
            nn_model.eval()
            nn_model.float()  # Pure FP32 on CPU
            self._pt_model = nn_model
            self._mode = "pt"
        elif artifact_path.suffix.lower() == ".onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_sess = ort.InferenceSession(
                str(artifact_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._mode = "ort"
        elif artifact_path.suffix.lower() == ".xml":
            import openvino as ov

            core = ov.Core()
            compiled = core.compile_model(str(artifact_path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
            self._ov_compiled = compiled
            self._ov_req = compiled.create_infer_request()
            self._mode = "ov"
        else:
            raise ValueError(f"Unsupported artifact: {artifact_path}")

    def infer(self, tensor_nchw: np.ndarray) -> np.ndarray:
        if self._mode == "pt":
            with torch.inference_mode():
                out = self._pt_model(torch.from_numpy(tensor_nchw))
            if isinstance(out, (tuple, list)):
                out = out[0]
            return out.detach().cpu().numpy()
        if self._mode == "ort":
            return self._ort_sess.run(None, {self.input_name: tensor_nchw})[0]
        self._ov_req.infer({self.input_name: tensor_nchw})
        return self._ov_req.get_output_tensor(0).data.copy()


def benchmark_latency(
    runner: CPURunner,
    frames_bgr: list[np.ndarray],
    imgsz: int,
    warmup: int,
    num_frames: int,
    deploy_conf: float = 0.25,
    iou_thres: float = 0.60,
    max_det: int = 300,
) -> dict[str, float]:
    """Profile pure-CPU T_pre, T_infer, T_post, T_e2e (mean & P95), FPS, and peak RSS RAM."""
    proc = psutil.Process(os.getpid())
    n_avail = len(frames_bgr)
    if not n_avail or num_frames <= 0 or warmup < 0:
        raise ValueError("Latency profiling requires input frames, num_frames > 0 and warmup >= 0")

    # Warm-up
    for i in range(warmup):
        frame = frames_bgr[i % n_avail]
        t_in, sc, px, py = preprocess_bgr_frame(frame, imgsz=imgsz)
        raw = runner.infer(t_in)
        _ = decode_detections(
            raw, runner.nms_free, sc, px, py, frame.shape[1], frame.shape[0], deploy_conf, iou_thres, max_det,
            frame=frame, verifier=runner.verifier, reclassify=runner.reclassify
        )

    pre_ms = np.empty(num_frames, dtype=np.float64)
    inf_ms = np.empty(num_frames, dtype=np.float64)
    post_ms = np.empty(num_frames, dtype=np.float64)
    peak_rss = proc.memory_info().rss

    for i in range(num_frames):
        frame = frames_bgr[i % n_avail]
        h0, w0 = frame.shape[:2]

        t0 = time.perf_counter()
        t_in, sc, px, py = preprocess_bgr_frame(frame, imgsz=imgsz)
        t1 = time.perf_counter()
        raw = runner.infer(t_in)
        t2 = time.perf_counter()
        _ = decode_detections(raw, runner.nms_free, sc, px, py, w0, h0, deploy_conf, iou_thres, max_det,
                              frame=frame, verifier=runner.verifier, reclassify=runner.reclassify)
        t3 = time.perf_counter()

        pre_ms[i] = (t1 - t0) * 1000.0
        inf_ms[i] = (t2 - t1) * 1000.0
        post_ms[i] = (t3 - t2) * 1000.0
        if (i & 31) == 0:
            rss = proc.memory_info().rss
            if rss > peak_rss:
                peak_rss = rss

    e2e_ms = pre_ms + inf_ms + post_ms
    e2e_mean = float(np.mean(e2e_ms))
    return {
        "frames_measured": int(num_frames),
        "T_pre_ms": round(float(np.mean(pre_ms)), 3),
        "T_infer_ms": round(float(np.mean(inf_ms)), 3),
        "T_post_ms": round(float(np.mean(post_ms)), 3),
        "T_e2e_ms": round(e2e_mean, 3),
        "T_e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 3),
        "FPS": round(1000.0 / e2e_mean, 2) if e2e_mean > 0 else 0.0,
        "peak_ram_mb": round(peak_rss / (1024**2), 1),
    }


def evaluate_runner_coco(
    runner: CPURunner,
    label: str,
    img_paths: list[Path],
    names: dict[int, str],
    gt_coco: COCO,
    gt_counts: dict[int, int],
    img_meta: dict[int, dict[str, Any]],
    street_ids: set[int],
    cropped_ids: set[int],
    imgsz: int = 640,
    eval_conf: float = 0.001,
    iou_thres: float = 0.60,
    max_det: int = 300,
    detections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run COCO evaluation using the metric pipeline from src/evaluate.py."""
    if detections is None:
        detections = []
    t0 = time.perf_counter()
    for img_id, img_p in enumerate(tqdm(img_paths, desc=f"COCO {label}", leave=False), start=1):
        img_bgr = cv2.imread(str(img_p))
        if img_bgr is None:
            raise ValueError(f"Cannot decode evaluation image: {img_p}")
        h0, w0 = img_bgr.shape[:2]
        t_in, sc, px, py = preprocess_bgr_frame(img_bgr, imgsz=imgsz)
        raw = runner.infer(t_in)
        xyxy, scores, cls_ids = decode_detections(
            raw, runner.nms_free, sc, px, py, w0, h0, conf_thres=eval_conf, iou_thres=iou_thres, max_det=max_det,
            frame=img_bgr, verifier=runner.verifier, reclassify=runner.reclassify
        )
        eval_scale = img_meta[img_id]["scale"]
        for (x1, y1, x2, y2), sc_val, cid in zip(xyxy, scores, cls_ids):
            bw = max(0.0, float(x2 - x1) * eval_scale)
            bh = max(0.0, float(y2 - y1) * eval_scale)
            detections.append(
                {
                    "image_id": img_id,
                    "category_id": int(cid),
                    "bbox": [float(x1) * eval_scale, float(y1) * eval_scale, bw, bh],
                    "score": float(sc_val),
                }
            )
    elapsed_sec = round(time.perf_counter() - t0, 2)

    overall_stats, ce_overall = run_coco_eval(gt_coco, detections)
    street_stats, _ = run_coco_eval(gt_coco, detections, img_ids=sorted(street_ids)) if street_ids else ({}, None)
    cropped_stats, _ = run_coco_eval(gt_coco, detections, img_ids=sorted(cropped_ids)) if cropped_ids else ({}, None)
    per_class_df = extract_per_class_metrics(ce_overall, names, gt_counts)

    lt_map50 = float(per_class_df[per_class_df["is_long_tail"]]["AP50"].mean(skipna=True))
    fs_map50 = float(per_class_df[per_class_df["is_flip_sensitive"]]["AP50"].mean(skipna=True))

    return {
        "mAP50": round(overall_stats["mAP50"], 4),
        "mAP50_95": round(overall_stats["mAP50_95"], 4),
        "AP75": round(overall_stats["AP75"], 4),
        "AP_S": round(overall_stats["AP_S"], 4),
        "AR_small": round(overall_stats["AR_small"], 4),
        "AP_M": round(overall_stats["AP_M"], 4),
        "AP_L": round(overall_stats["AP_L"], 4),
        "AR_100": round(overall_stats["AR_100"], 4),
        "long_tail_mAP50": round(lt_map50, 4),
        "flip_sens_mAP50": round(fs_map50, 4),
        "street_mAP50": round(street_stats.get("mAP50", 0.0), 4),
        "cropped_mAP50": round(cropped_stats.get("mAP50", 0.0), 4),
        "num_detections": len(detections),
        "eval_sec": elapsed_sec,
    }


def compute_pareto_flags(df: pd.DataFrame, acc_col: str = "mAP50", lat_col: str = "T_e2e_ms") -> list[bool]:
    """Identify Pareto-optimal points (higher accuracy, lower latency)."""
    vals = df[[lat_col, acc_col]].to_numpy(dtype=np.float64)
    flags = []
    for i in range(len(vals)):
        lat_i, acc_i = vals[i]
        dominated = False
        for j in range(len(vals)):
            if i == j:
                continue
            lat_j, acc_j = vals[j]
            if lat_j <= lat_i and acc_j >= acc_i and (lat_j < lat_i or acc_j > acc_i):
                dominated = True
                break
        flags.append(not dominated)
    return flags


def add_deltas_and_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ΔmAP@50 & ΔAP_S vs each model's FP32 reference, KPI flags, and Pareto frontier."""
    df = df.copy()
    # Prefer PyTorch FP32 and leave deltas unknown when neither reference was measured.
    refs = pd.concat([df[df["level"] == level] for level in ("pytorch_fp32", "onnx_fp32")])
    refs = refs.drop_duplicates("model").set_index("model")
    for metric in ("mAP50", "AP_S"):
        delta = df[metric] - df["model"].map(refs[metric])
        df[f"delta_{metric}_vs_fp32"] = delta.round(4).astype("Float64")
    df["kpi_fps_gt30"] = df["FPS"] > 30.0
    df["kpi_drop_lt2pct"] = df["delta_mAP50_vs_fp32"] > -0.02
    df["is_pareto_mAP50"] = compute_pareto_flags(df, acc_col="mAP50", lat_col="T_e2e_ms")
    df["is_pareto_mAP50_95"] = compute_pareto_flags(df, acc_col="mAP50_95", lat_col="T_e2e_ms")
    return df


def generate_plots(df: pd.DataFrame, out_dir: Path, cpu_name: str) -> None:
    """Generate Pareto Frontier, latency breakdown, and quantization impact charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_colors = {
        "yolo11n": "#1f77b4",
        "yolo11s": "#17becf",
        "yolo26n": "#d62728",
        "yolo26s": "#ff7f0e",
        "yolo26n_pa1v2_p2p5": "#9467bd",
    }
    model_short = {m: m.replace("yolo", "YOLO").replace("_pa1v2_p2p5", "-P2P5") for m in df["model"].unique()}
    level_markers = {
        "pytorch_fp32": "o",
        "onnx_fp32": "s",
        "openvino_fp16": "^",
        "onnx_int8": "D",
        "openvino_int8": "*",
        "openvino_int8_mixed": "P",
    }
    level_labels = {
        "pytorch_fp32": "PyTorch FP32",
        "onnx_fp32": "ONNX FP32",
        "openvino_fp16": "OpenVINO FP16",
        "onnx_int8": "ONNX INT8",
        "openvino_int8": "OpenVINO INT8",
        "openvino_int8_mixed": "OV INT8 Mixed",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), dpi=170)
    for ax, metric, title in zip(axes, ("mAP50", "mAP50_95"), ("mAP@50", "mAP@50–95")):
        frontier = df[df[f"is_pareto_{metric}"]].sort_values("T_e2e_ms")
        ax.axvline(1000 / 30, color="#20835c", linestyle="--", linewidth=1.5)
        ax.plot(frontier["T_e2e_ms"], frontier[metric], color="#23374d", lw=1.6, zorder=2)
        for _, r in df.iterrows():
            optimal = r[f"is_pareto_{metric}"]
            ax.scatter(
                r["T_e2e_ms"], r[metric], color=model_colors.get(r["model"], "#333333"),
                marker=level_markers[r["level"]], s=190 if r["level"] == "openvino_int8" else 90,
                edgecolors="#15273a" if optimal else "white", linewidths=1.5 if optimal else 0.6,
                zorder=4 if optimal else 3,
            )
        # Keep Pareto labels in a separate key so close measurements remain readable.
        labels = [
            f"{model_short[r.model]} · {level_labels[r.level]}   "
            f"{r.T_e2e_ms:.2f} ms   {getattr(r, metric):.4f}"
            for r in frontier.itertuples()
        ]
        ax.text(0.98, 0.035, "\n".join(labels), transform=ax.transAxes, va="bottom", ha="right",
                fontsize=9, color="#15273a", linespacing=1.45, fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        ax.margins(x=0.07, y=0.1)
        low, high = ax.get_ylim()
        ax.set_ylim(low - (high - low) * len(labels) * 0.085, high)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Độ trễ đồng bộ (ms)  ·  Thấp hơn là tốt hơn")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)

    model_handles = [
        plt.Line2D([], [], marker="o", color="w", markerfacecolor=c, markersize=10, label=model_short[m])
        for m, c in model_colors.items() if m in set(df["model"])
    ]
    level_handles = [
        plt.Line2D([], [], marker=level_markers[lv], color="w", markerfacecolor="#45576a", markersize=10, label=level_labels[lv])
        for lv in LEVEL_ORDER if lv in set(df["level"])
    ]
    model_handles.append(plt.Line2D([], [], color="#20835c", linestyle="--", label="30 FPS (33,3 ms)"))
    level_handles.append(plt.Line2D([], [], marker="o", color="#23374d", markerfacecolor="white", label="Biên Pareto"))
    fig.legend(handles=model_handles, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=len(model_handles), frameon=False)
    fig.legend(handles=level_handles, loc="lower center", ncol=len(level_handles), frameon=False)
    fig.suptitle(f"Độ chính xác và độ trễ của {len(df)} cấu hình CPU  ·  {cpu_name}", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out_dir / "pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)

    fig, (latency, impact) = plt.subplots(1, 2, figsize=(16.8, 7.4), dpi=170, layout="constrained")
    sub = df[df["level"].isin(["pytorch_fp32", "onnx_fp32", "openvino_int8", "openvino_int8_mixed"])]
    sub = (sub if len(sub) else df).sort_values(["model", "T_e2e_ms"], ascending=[True, False])
    y = np.arange(len(sub))
    left = np.zeros(len(sub))
    for key, label, color in (("T_pre_ms", "Tiền xử lý", "#4e79a7"), ("T_infer_ms", "Suy luận", "#f29b38"),
                              ("T_post_ms", "Hậu xử lý", "#d95356")):
        latency.barh(y, sub[key], left=left, color=color, label=label, height=0.68)
        left += sub[key].to_numpy()
    latency.axvline(1000 / 30, color="#20835c", ls="--", lw=1.5, label="30 FPS")
    for i, r in enumerate(sub.itertuples()):
        latency.annotate(f"{r.T_e2e_ms:.2f} ms · {r.FPS:.2f} FPS", (r.T_e2e_ms, i),
                         xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.6)
    latency.set_xlim(0, max(1000 / 30, sub["T_e2e_ms"].max()) * 1.38)
    latency.set_xlabel("Độ trễ đồng bộ (ms), batch = 1")
    latency.set_title("Thời gian xử lý mỗi khung hình", fontsize=13, fontweight="bold")

    quant = df[df["level"].str.contains("int8")].dropna(subset=["delta_mAP50_vs_fp32", "delta_AP_S_vs_fp32"])
    impact.set_title("Chênh lệch sau lượng tử hóa INT8", fontsize=13, fontweight="bold")
    if len(quant):
        y = np.arange(len(quant))
        for key, offset, label, color in (("mAP50", -0.2, "mAP@50", "#278670"), ("AP_S", 0.2, "AP_S", "#865695")):
            values = quant[f"delta_{key}_vs_fp32"].to_numpy(dtype=float) * 100
            bars = impact.barh(y + offset, values, height=0.35, label=label, color=color)
            impact.bar_label(bars, fmt="%+.2f", padding=4, fontsize=8.5,
                             bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        impact.axvline(-2, color="#c13647", ls="--", lw=1.5, label="Ngưỡng mAP@50 (−2 điểm)")
        impact.axvline(0, color="#45576a", lw=0.9)
        impact.margins(x=0.14)
        impact.set_xlabel("Chênh lệch so với FP32 cùng mô hình (điểm phần trăm)")
    else:
        impact.text(0.5, 0.5, "Cần cả INT8 và FP32 của cùng mô hình để đối chiếu", ha="center", transform=impact.transAxes)
        impact.set_axis_off()

    for ax, data in ((latency, sub), (impact, quant)):
        if data.empty:
            continue
        labels = [f"{model_short[r.model]} · {level_labels[r.level]}" for r in data.itertuples()]
        ax.set_yticks(range(len(data)), labels, fontsize=9)
        ax.invert_yaxis()
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.095), ncol=4, frameon=False, fontsize=9)
        ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
    fig.savefig(out_dir / "quantization_latency_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark all exported YOLO11/YOLO26 CPU models.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data", type=Path, default=Path("data/processed/data.yaml"))
    parser.add_argument("--split", type=str, default="test", choices=("val", "test"))
    parser.add_argument("--models", nargs="+", help="Default: every model in the manifest")
    parser.add_argument("--levels", nargs="+", default=list(LEVEL_ORDER), choices=LEVEL_ORDER)
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up frames per config")
    parser.add_argument("--num-frames", type=int, default=500, help="Timed frames per config (KPI >= 500)")
    parser.add_argument("--deploy-conf", type=float, default=0.25, help="Deployment confidence for T_post timing")
    parser.add_argument("--eval-conf", type=float, default=0.001, help="Confidence threshold for COCO mAP")
    parser.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold (YOLO11 only)")
    parser.add_argument("--max-det", type=int, default=300, help="Max detections per image")
    parser.add_argument("--eval-limit", type=int, default=0, help="Optional cap on COCO eval images (0 = full split)")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/benchmark"))
    parser.add_argument("--skip-existing", action="store_true", help="Resume rows with matching protocol and input metadata")
    parser.add_argument("--plot-only", action="store_true", help="Only regenerate charts from existing CSV")
    args = parser.parse_args()
    if args.num_frames <= 0 or args.max_det <= 0 or args.eval_limit < 0 or args.warmup < 0:
        parser.error("num-frames and max-det must be positive, eval-limit and warmup cannot be negative")
    if not all(0 <= v <= 1 for v in (args.iou, args.deploy_conf, args.eval_conf)):
        parser.error("iou, deploy-conf and eval-conf must be in [0,1]")
    root = Path(__file__).resolve().parents[1]
    if any(args.out_dir.resolve().is_relative_to(p.resolve()) for p in (root / "data/raw", root / "ckpt")):
        parser.error("Benchmark outputs must be outside raw data and checkpoints")
    if not args.plot_only and args.out_dir.resolve() == Path("reports/benchmark").resolve():
        if any(getattr(args, name) != parser.get_default(name) for name in (
            "manifest", "data", "split", "models", "levels", "eval_limit", "num_frames", "warmup",
            "deploy_conf", "eval_conf", "iou", "max_det",
        )):
            args.out_dir /= "partial"
            print(f"Non-default run, saving separately in {args.out_dir}")
    return args


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "cpu_benchmark_results.csv"
    json_path = args.out_dir / "cpu_benchmark_summary.json"
    if args.plot_only:
        df = add_deltas_and_kpis(pd.read_csv(csv_path))
        summary = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
        generate_plots(df, args.out_dir, summary.get("cpu_name", "CPU"))
        print(f"Regenerated plots in {args.out_dir}")
        return
    cpu_name = platform.processor() or "x86-64 CPU"
    # On Windows, get friendly CPU name via WMI-free registry lookup if available
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu_name = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        pass

    if not args.manifest.exists():
        raise FileNotFoundError(f"Export manifest not found: {args.manifest}. Run src/export_quantize.py first.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    models = args.models or list(manifest)
    missing = set(models) - manifest.keys()
    if missing:
        raise ValueError(f"Missing models in {args.manifest}: {sorted(missing)}")
    if not any(set(args.levels).intersection(manifest[m]["artifacts"]) for m in models):
        raise ValueError("No matching models and deployment levels in the manifest")

    img_dir, lbl_dir, names = resolve_split_dirs(args.data, args.split)
    img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if args.eval_limit > 0:
        img_paths = img_paths[: args.eval_limit]
    if not img_paths:
        raise RuntimeError(f"No images found in {img_dir}")

    print(f"CPU: {cpu_name} | Logical CPUs: {os.cpu_count()} | RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB")
    print(f"Building COCO GT ({len(img_paths):,} images from {args.split}, imgsz=640)...")
    gt_dict, img_meta, street_ids, cropped_ids = build_coco_gt(img_paths, lbl_dir, names, eval_imgsz=640)
    gt_counts: dict[int, int] = {}
    for ann in gt_dict["annotations"]:
        gt_counts[ann["category_id"]] = gt_counts.get(ann["category_id"], 0) + 1
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt_coco = COCO()
        gt_coco.dataset = gt_dict
        gt_coco.createIndex()

    # Pre-decode frames in memory for pure-CPU latency timing (isolates CPU compute from SSD I/O)
    n_preload = min(len(img_paths), max(args.num_frames, args.warmup))
    print(f"Pre-loading {n_preload} BGR frames into RAM for pure-CPU latency profiling...")
    frames_bgr = []
    for p in img_paths[:n_preload]:
        im = cv2.imread(str(p))
        if im is None:
            raise ValueError(f"Cannot decode benchmark image: {p}")
        frames_bgr.append(im)

    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    protocol = {
        "cpu_name": cpu_name,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "gt_sha256": hashlib.sha256(json.dumps(gt_dict, sort_keys=True).encode()).hexdigest(),
        "split": args.split,
        "num_eval_images": len(img_paths),
        "num_latency_frames": args.num_frames,
        "warmup_frames": args.warmup,
        "deploy_conf": args.deploy_conf,
        "eval_conf": args.eval_conf,
        "iou": args.iou,
        "max_det": args.max_det,
    }
    pending = json_path.with_suffix(".partial.json")
    resume = pending if pending.exists() else json_path
    if args.skip_existing and resume.exists():
        old = json.loads(resume.read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in protocol.items()):
            raise ValueError(f"Incompatible benchmark settings in {resume}, use a separate --out-dir")
        for rec in old["results"]:
            if rec["model"] in models and rec["level"] in args.levels:
                rows_by_key[(str(rec["model"]), str(rec["level"]))] = rec

    for model_name in models:
        m_entry = manifest[model_name]
        imgsz = m_entry.get("imgsz", 640)
        input_name = str(m_entry["input_name"])
        nms_free = bool(m_entry["nms_free"])
        artifacts = m_entry["artifacts"]

        for level in args.levels:
            if level not in artifacts:
                continue
            key = (model_name, level)
            art_path = resolve_artifact_path(artifacts[level]["path"], args.manifest)
            if args.skip_existing and key in rows_by_key:
                print(f"[SKIP] {model_name} | {level} already in {csv_path}")
                continue

            size_mb = file_size_mb(art_path)
            verifier_path = artifacts[level].get("verifier_path")
            if verifier_path:
                verifier_path = resolve_artifact_path(verifier_path, args.manifest)
                size_mb += file_size_mb(verifier_path)
            print(f"\n--- Benchmarking {model_name} | {level} ({size_mb:.2f} MiB, nms_free={nms_free}) ---")
            runner = CPURunner(level=level, artifact_path=art_path, input_name=input_name, nms_free=nms_free,
                               verifier_path=verifier_path, reclassify=artifacts[level].get("reclassify", False))

            lat = benchmark_latency(
                runner=runner,
                frames_bgr=frames_bgr,
                imgsz=imgsz,
                warmup=args.warmup,
                num_frames=args.num_frames,
                deploy_conf=args.deploy_conf,
                iou_thres=args.iou,
                max_det=args.max_det,
            )
            acc = evaluate_runner_coco(
                runner=runner,
                label=f"{model_name}:{level}",
                img_paths=img_paths,
                names=names,
                gt_coco=gt_coco,
                gt_counts=gt_counts,
                img_meta=img_meta,
                street_ids=street_ids,
                cropped_ids=cropped_ids,
                imgsz=imgsz,
                eval_conf=args.eval_conf,
                iou_thres=args.iou,
                max_det=args.max_det,
            )
            row = {
                "model": model_name,
                "level": level,
                "nms_free": nms_free,
                "size_mb": size_mb,
                **lat,
                **acc,
            }
            rows_by_key[key] = row
            print(
                f"  -> T_e2e={lat['T_e2e_ms']:.2f} ms (pre={lat['T_pre_ms']:.2f}, inf={lat['T_infer_ms']:.2f}, "
                f"post={lat['T_post_ms']:.2f}, P95={lat['T_e2e_p95_ms']:.2f}) | FPS={lat['FPS']:.2f} | "
                f"mAP@50={acc['mAP50']:.4f} | mAP@50-95={acc['mAP50_95']:.4f} | AP_S={acc['AP_S']:.4f} | "
                f"RAM={lat['peak_ram_mb']:.0f} MiB"
            )

            # An interrupted run must leave the last complete CSV and JSON intact.
            progress = {**protocol, "results": list(rows_by_key.values())}
            pending.write_text(pd.Series(progress).to_json(force_ascii=False), encoding="utf-8")

            del runner
            gc.collect()

    # Finalize with deltas, KPIs, summary JSON, and Pareto charts
    order_idx = {lv: i for i, lv in enumerate(LEVEL_ORDER)}
    final_df = pd.DataFrame(list(rows_by_key.values()))
    final_df["_ord"] = final_df["level"].map(lambda x: order_idx.get(x, 99))
    final_df = final_df.sort_values(["model", "_ord"]).drop(columns=["_ord"]).reset_index(drop=True)
    final_df = add_deltas_and_kpis(final_df)

    summary = {
        **protocol,
        "logical_cpus": os.cpu_count(),
        "total_ram_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "pareto_mAP50": final_df[final_df["is_pareto_mAP50"]][["model", "level", "T_e2e_ms", "FPS", "mAP50", "AP_S", "size_mb"]].to_dict(orient="records"),
        "results": final_df.astype(object).where(final_df.notna(), None).to_dict(orient="records"),
    }
    pending.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending_csv = csv_path.with_suffix(".csv.tmp")
    final_df.to_csv(pending_csv, index=False, encoding="utf-8-sig")
    pending_csv.replace(csv_path)
    pending.replace(json_path)
    generate_plots(final_df, args.out_dir, cpu_name)

    print("\n=== CPU BENCHMARK COMPLETE ===")
    cols = ["model", "level", "size_mb", "T_e2e_ms", "T_e2e_p95_ms", "FPS", "mAP50", "mAP50_95", "AP_S", "delta_mAP50_vs_fp32", "kpi_fps_gt30", "kpi_drop_lt2pct", "is_pareto_mAP50"]
    print(final_df[cols].to_string(index=False))
    print(f"\nSaved CSV  : {csv_path}")
    print(f"Saved JSON : {json_path}")
    print(f"Saved Plots: {args.out_dir / 'pareto_frontier.png'}, {args.out_dir / 'quantization_latency_breakdown.png'}")


if __name__ == "__main__":
    main()
