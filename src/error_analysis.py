"""Quantitative and qualitative error analysis on the processed test split.

Audits the final deployed Pareto Winner (`yolo26n | openvino_int8`) against its FP32 reference
(`yolo26n | pytorch_fp32`) and YOLO11n in both precisions on all 1,013
test images (2,178 GT boxes, 82 classes), producing:
  - reports/error_analysis/error_analysis_summary.json
  - reports/error_analysis/top_confusions.csv
  - reports/error_analysis/per_class_errors.csv
  - reports/error_analysis/macro_recall.csv
  - reports/error_analysis/error_breakdown_charts.png
  - reports/error_analysis/qualitative_dfl_vs_dflfree.png
  - reports/error_analysis/qualitative_gallery_success_and_failure.png
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from augmentations import FLIP_SENSITIVE_CLASS_IDS, LONG_TAIL_CLASS_IDS
from evaluate import build_coco_gt, resolve_split_dirs
from inference_pipeline import (
    ROOT_DIR,
    build_cpu_runner,
    draw_detections_vn,
    load_class_names,
    load_export_manifest,
    run_image_inference,
)


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (M, 4) and (N, 4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = np.maximum(1e-7, area_a[:, None] + area_b[None, :] - inter)
    return (inter / union).astype(np.float32)


def size_bucket(area_640: float) -> str:
    if area_640 < 32.0 * 32.0:
        return "small"
    if area_640 < 96.0 * 96.0:
        return "medium"
    return "large"


def group_recall(per_class: pd.DataFrame) -> pd.DataFrame:
    """Weight classes equally, using counts before rounding per-class recall."""
    rows = []
    for group in ("long_tail", "flip_sensitive"):
        subset = per_class[per_class[f"is_{group}"] & (per_class.GT > 0)]
        if subset.empty:
            raise ValueError(f"No labelled classes in {group}")
        rows.append(dict(group=group, classes=len(subset), gt=subset.GT.sum(), tp=subset.TP.sum(),
                         fn=subset.FN.sum(), macro_recall=(subset.TP / subset.GT).mean()))
    return pd.DataFrame(rows)


def audit_model_errors(
    model_name: str,
    level: str,
    img_paths: list[Path],
    gt_by_img: dict[int, list[dict[str, Any]]],
    img_meta: dict[int, dict[str, Any]],
    street_ids: set[int],
    brightness_by_img: dict[int, float],
    conf_thres: float = 0.25,
    iou_tp: float = 0.50,
    iou_loc: float = 0.10,
) -> dict[str, Any]:
    """Run model over all test images and categorize every prediction & GT into TP/CLS/LOC/BG_FP/FN."""
    mf = load_export_manifest()
    runner, meta = build_cpu_runner(model_name, level, manifest=mf)

    counts = {"TP": 0, "CLS": 0, "LOC": 0, "BG_FP": 0, "FN": 0, "GT": 0, "PRED": 0}
    by_size: dict[str, dict[str, int]] = {
        k: {"GT": 0, "TP": 0, "CLS": 0, "LOC": 0, "FN": 0} for k in ("small", "medium", "large")
    }
    by_group: dict[str, dict[str, int]] = {
        k: {"GT": 0, "TP": 0, "FN": 0, "FP": 0}
        for k in ("overall", "street", "cropped", "low_light", "daylight", "long_tail", "flip_sensitive")
    }
    per_class: dict[int, dict[str, int]] = {}
    confusions: Counter[tuple[int, int]] = Counter()
    per_image_records: list[dict[str, Any]] = []

    print(f"Evaluating {model_name} {level}", flush=True)
    for img_id, img_p in enumerate(img_paths, start=1):
        im_bgr = cv2.imread(str(img_p))
        if im_bgr is None:
            raise ValueError(f"Cannot decode {img_p}")
        scale = float(img_meta[img_id]["scale"])
        res = run_image_inference(runner, im_bgr, imgsz=meta["imgsz"], conf_thres=conf_thres)

        # Project predictions to 640-letterbox pixel space to match GT COCO coordinates
        pred_boxes = res.boxes * scale
        pred_scores = res.scores
        pred_cls = res.class_ids
        order = np.argsort(-pred_scores)
        pred_boxes = pred_boxes[order]
        pred_scores = pred_scores[order]
        pred_cls = pred_cls[order]

        gts = gt_by_img.get(img_id, [])
        gt_boxes = np.array([g["xyxy"] for g in gts], dtype=np.float32).reshape(-1, 4)
        gt_cls = np.array([g["cid"] for g in gts], dtype=np.int32)
        gt_areas = np.array([g["area"] for g in gts], dtype=np.float32)

        counts["GT"] += len(gts)
        counts["PRED"] += len(pred_boxes)
        is_street = img_id in street_ids
        is_dark = brightness_by_img.get(img_id, 128.0) < 90.0

        ious = box_iou_matrix(pred_boxes, gt_boxes)
        gt_matched = np.zeros(len(gts), dtype=bool)
        img_tp = img_cls_err = img_loc_err = img_bg_fp = 0
        img_conf_pairs: list[tuple[int, int]] = []

        for p_idx in range(len(pred_boxes)):
            pc = int(pred_cls[p_idx])
            per_class.setdefault(pc, {"GT": 0, "TP": 0, "FP": 0, "FN": 0})
            if len(gts) == 0:
                counts["BG_FP"] += 1
                img_bg_fp += 1
                per_class[pc]["FP"] += 1
                _inc_fp(by_group, is_street, is_dark, pc)
                continue

            # 1) Best unmatched GT of SAME class
            same_mask = (gt_cls == pc) & (~gt_matched)
            best_same_iou = float(ious[p_idx, same_mask].max()) if np.any(same_mask) else 0.0
            if best_same_iou >= iou_tp:
                cand_idxs = np.where(same_mask)[0]
                g_best = int(cand_idxs[int(np.argmax(ious[p_idx, cand_idxs]))])
                gt_matched[g_best] = True
                counts["TP"] += 1
                img_tp += 1
                per_class[pc]["TP"] += 1
                sb = size_bucket(float(gt_areas[g_best]))
                by_size[sb]["TP"] += 1
                _inc_tp(by_group, is_street, is_dark, pc)
                continue

            # 2) Not a TP -> classify FP reason: CLS (wrong class, good box) vs LOC (right class, poor box) vs BG_FP
            best_any_idx = int(np.argmax(ious[p_idx]))
            best_any_iou = float(ious[p_idx, best_any_idx])
            per_class[pc]["FP"] += 1
            _inc_fp(by_group, is_street, is_dark, pc)

            if best_any_iou >= iou_tp and int(gt_cls[best_any_idx]) != pc:
                gt_c = int(gt_cls[best_any_idx])
                counts["CLS"] += 1
                img_cls_err += 1
                confusions[(gt_c, pc)] += 1
                img_conf_pairs.append((gt_c, pc))
                by_size[size_bucket(float(gt_areas[best_any_idx]))]["CLS"] += 1
            elif best_same_iou >= iou_loc:
                cand_idxs = np.where(same_mask)[0]
                g_best = int(cand_idxs[int(np.argmax(ious[p_idx, cand_idxs]))])
                counts["LOC"] += 1
                img_loc_err += 1
                by_size[size_bucket(float(gt_areas[g_best]))]["LOC"] += 1
            else:
                counts["BG_FP"] += 1
                img_bg_fp += 1

        img_fn = 0
        small_gt_cnt = 0
        small_tp_cnt = 0
        for g_idx, g in enumerate(gts):
            gc = int(g["cid"])
            sb = size_bucket(float(g["area"]))
            by_size[sb]["GT"] += 1
            per_class.setdefault(gc, {"GT": 0, "TP": 0, "FP": 0, "FN": 0})
            per_class[gc]["GT"] += 1
            _inc_gt(by_group, is_street, is_dark, gc)
            if sb == "small":
                small_gt_cnt += 1
                if gt_matched[g_idx]:
                    small_tp_cnt += 1
            if not gt_matched[g_idx]:
                counts["FN"] += 1
                img_fn += 1
                by_size[sb]["FN"] += 1
                per_class[gc]["FN"] += 1
                _inc_fn(by_group, is_street, is_dark, gc)

        per_image_records.append(
            {
                "img_id": img_id,
                "path": str(img_p),
                "is_street": is_street,
                "is_dark": is_dark,
                "brightness": round(brightness_by_img.get(img_id, 128.0), 1),
                "gt": len(gts),
                "small_gt": small_gt_cnt,
                "small_tp": small_tp_cnt,
                "tp": img_tp,
                "cls_err": img_cls_err,
                "loc_err": img_loc_err,
                "bg_fp": img_bg_fp,
                "fn": img_fn,
                "conf_pairs": img_conf_pairs,
                "pred_boxes_orig": res.boxes,
                "pred_scores": res.scores,
                "pred_cls": res.class_ids,
            }
        )

    tp = counts["TP"]
    fp = counts["CLS"] + counts["LOC"] + counts["BG_FP"]
    fn = counts["FN"]
    assert tp + fp == counts["PRED"] and tp + fn == counts["GT"]
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    return {
        "model": model_name,
        "level": level,
        "conf_thres": conf_thres,
        "counts": counts,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "by_size": by_size,
        "by_group": by_group,
        "per_class": per_class,
        "confusions": confusions,
        "per_image": per_image_records,
    }


def _inc_gt(bg: dict[str, dict[str, int]], is_street: bool, is_dark: bool, cid: int) -> None:
    bg["overall"]["GT"] += 1
    bg["street" if is_street else "cropped"]["GT"] += 1
    bg["low_light" if is_dark else "daylight"]["GT"] += 1
    if cid in LONG_TAIL_CLASS_IDS:
        bg["long_tail"]["GT"] += 1
    if cid in FLIP_SENSITIVE_CLASS_IDS:
        bg["flip_sensitive"]["GT"] += 1


def _inc_tp(bg: dict[str, dict[str, int]], is_street: bool, is_dark: bool, cid: int) -> None:
    bg["overall"]["TP"] += 1
    bg["street" if is_street else "cropped"]["TP"] += 1
    bg["low_light" if is_dark else "daylight"]["TP"] += 1
    if cid in LONG_TAIL_CLASS_IDS:
        bg["long_tail"]["TP"] += 1
    if cid in FLIP_SENSITIVE_CLASS_IDS:
        bg["flip_sensitive"]["TP"] += 1


def _inc_fn(bg: dict[str, dict[str, int]], is_street: bool, is_dark: bool, cid: int) -> None:
    bg["overall"]["FN"] += 1
    bg["street" if is_street else "cropped"]["FN"] += 1
    bg["low_light" if is_dark else "daylight"]["FN"] += 1
    if cid in LONG_TAIL_CLASS_IDS:
        bg["long_tail"]["FN"] += 1
    if cid in FLIP_SENSITIVE_CLASS_IDS:
        bg["flip_sensitive"]["FN"] += 1


def _inc_fp(bg: dict[str, dict[str, int]], is_street: bool, is_dark: bool, cid: int) -> None:
    bg["overall"]["FP"] += 1
    bg["street" if is_street else "cropped"]["FP"] += 1
    bg["low_light" if is_dark else "daylight"]["FP"] += 1
    if cid in LONG_TAIL_CLASS_IDS:
        bg["long_tail"]["FP"] += 1
    if cid in FLIP_SENSITIVE_CLASS_IDS:
        bg["flip_sensitive"]["FP"] += 1


def plot_error_charts(
    res_26_int8: dict[str, Any],
    res_26_fp32: dict[str, Any],
    res_11_int8: dict[str, Any],
    res_11_fp32: dict[str, Any],
    class_names: dict[int, dict[str, str]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 6), dpi=160, layout="constrained",
                             gridspec_kw={"width_ratios": [1.4, 1, 1.4]})
    sizes = ["small", "medium", "large"]
    size_labels = ["Nhỏ (<32² px)", "Vừa (32²–96²)", "Lớn (≥96² px)"]
    x = np.arange(len(sizes))
    for i, (result, label, color) in enumerate((
        (res_26_fp32, "YOLO26n FP32", "#32679a"), (res_26_int8, "YOLO26n INT8", "#45a6b9"),
        (res_11_fp32, "YOLO11n FP32", "#e29636"), (res_11_int8, "YOLO11n INT8", "#ba463d")
    )):
        values = [result["by_size"][k]["TP"] / max(1, result["by_size"][k]["GT"]) * 100 for k in sizes]
        bars = axes[0].bar(x + (i - 1.5) * 0.22, values, width=0.205, color=color, label=label)
        axes[0].bar_label(bars, fmt="%.1f", padding=3, fontsize=8, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(size_labels, fontsize=9)
    axes[0].set_ylim(0, 113)
    axes[0].set_ylabel("Recall @ IoU=0.50, conf=0.25 (%)")
    axes[0].set_title("(A) Recall theo diện tích biển báo ở đầu vào 640 px", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.5)

    # Panel B: Top-10 Confused Class Pairs on YOLO26n OpenVINO INT8
    top_conf = res_26_int8["confusions"].most_common(10)
    if top_conf:
        labels_c = [
            f"[{g}] {class_names[g]['vn']}\n→ [{p}] {class_names[p]['vn']}"
            for (g, p), _ in reversed(top_conf)
        ]
        vals_c = [cnt for _, cnt in reversed(top_conf)]
        y_c = np.arange(len(vals_c))
        axes[1].barh(y_c, vals_c, color="#e15759", alpha=0.88)
        for yi, v in enumerate(vals_c):
            axes[1].text(v + 0.15, yi, str(v), va="center", fontsize=8.5, fontweight="bold")
        axes[1].set_yticks(y_c)
        axes[1].set_yticklabels(labels_c, fontsize=7.8)
        axes[1].set_xlim(0, max(vals_c) + 2.5)
        axes[1].set_xlabel("Số dự đoán sai lớp (IoU ≥ 0,50)")
        axes[1].set_title("(B) Các cặp nhầm lớp thường gặp · YOLO26n INT8", fontsize=10.5, fontweight="bold")
        axes[1].grid(True, axis="x", linestyle=":", alpha=0.5)

    # Panel C: Subgroup Precision & Recall on YOLO26n OpenVINO INT8
    grp_keys = ["overall", "street", "daylight", "low_light", "long_tail", "flip_sensitive"]
    grp_labels = ["Tất cả", "Đường phố", "V ≥ 90", "V < 90", "Đuôi dài\n(16 lớp)", "Nhạy hướng\n(20 lớp)"]
    xg = np.arange(len(grp_keys))
    wg = 0.36
    p_vals, r_vals = [], []
    for k in grp_keys:
        g = res_26_int8["by_group"][k]
        p_vals.append(g["TP"] / max(1, g["TP"] + g["FP"]) * 100)
        r_vals.append(g["TP"] / max(1, g["GT"]) * 100)
    bp = axes[2].bar(xg - wg / 2, p_vals, width=wg, color="#59a14f", label="Precision (%)")
    br = axes[2].bar(xg + wg / 2, r_vals, width=wg, color="#4e79a7", label="Recall (%)")
    for bars in (bp, br):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", fontsize=7.5)
    axes[2].set_xticks(xg)
    axes[2].set_xticklabels(grp_labels, fontsize=8.3)
    axes[2].set_ylim(0, 113)
    axes[2].set_ylabel("Score @ conf=0.25, IoU=0.50 (%)")
    axes[2].set_title("(C) Precision và Recall từng nhóm · YOLO26n INT8", fontsize=10.5, fontweight="bold")
    axes[2].legend(loc="lower right", fontsize=8)
    axes[2].grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(f"Phân tích lỗi trên {len(res_26_int8['per_image'])} ảnh test · {res_26_int8['counts']['GT']} nhãn",
                 fontsize=14, fontweight="bold")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _draw_gt_overlay(img_bgr: np.ndarray, gts: list[dict[str, Any]], scale: float, class_names: dict[int, dict[str, str]]) -> np.ndarray:
    boxes = np.array([[g["xyxy"][0] / scale, g["xyxy"][1] / scale, g["xyxy"][2] / scale, g["xyxy"][3] / scale] for g in gts], dtype=np.float32).reshape(-1, 4)
    scores = np.ones(len(gts), dtype=np.float32)
    cids = np.array([g["cid"] for g in gts], dtype=np.int32)
    return draw_detections_vn(img_bgr, boxes, scores, cids, class_names, lang="vn")


def save_dfl_comparison_gallery(
    res_26_int8: dict[str, Any],
    res_11_int8: dict[str, Any],
    gt_by_img: dict[int, list[dict[str, Any]]],
    img_meta: dict[int, dict[str, Any]],
    class_names: dict[int, dict[str, str]],
    out_png: Path,
) -> list[str]:
    """Find top 3 street scenes where YOLO26n OV INT8 beats YOLO11n OV INT8 on small signs & render side-by-side."""
    diffs = []
    for r26, r11 in zip(res_26_int8["per_image"], res_11_int8["per_image"]):
        if not r26["is_street"] or r26["small_gt"] < 2:
            continue
        gain = (r26["small_tp"] - r11["small_tp"]) * 2 + (r11["loc_err"] - r26["loc_err"])
        if gain > 0:
            diffs.append((gain, r26["small_gt"], r26, r11))
    diffs.sort(key=lambda x: (-x[0], -x[1], x[2]["img_id"]))
    picks = diffs[:3]
    if not picks:
        return []

    fig, axes = plt.subplots(len(picks), 3, figsize=(16.5, 4.6 * len(picks)), dpi=145)
    if len(picks) == 1:
        axes = np.array([axes])

    picked_names: list[str] = []
    for row_i, (_, _, r26, r11) in enumerate(picks):
        img_id = r26["img_id"]
        img_p = Path(r26["path"])
        picked_names.append(img_p.name)
        im_bgr = cv2.imread(str(img_p))
        scale = float(img_meta[img_id]["scale"])
        gts = gt_by_img.get(img_id, [])

        vis_gt = _draw_gt_overlay(im_bgr, gts, scale, class_names)
        vis_11 = draw_detections_vn(
            im_bgr, r11["pred_boxes_orig"], r11["pred_scores"], r11["pred_cls"], class_names, lang="vn",
        )
        vis_26 = draw_detections_vn(
            im_bgr, r26["pred_boxes_orig"], r26["pred_scores"], r26["pred_cls"], class_names, lang="vn",
        )

        for col_i, (vis, ttl) in enumerate((
            (vis_gt, f"{img_p.name} — Ground Truth ({len(gts)} boxes, {r26['small_gt']} Small)"),
            (vis_11, f"YOLO11n OpenVINO INT8 (DFL): TP={r11['tp']}/{r11['gt']}, FN={r11['fn']}"),
            (vis_26, f"YOLO26n OpenVINO INT8 (DFL-free): TP={r26['tp']}/{r26['gt']}, FN={r26['fn']}"),
        )):
            axes[row_i, col_i].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            axes[row_i, col_i].set_title(ttl, fontsize=9.5, fontweight="bold")
            axes[row_i, col_i].axis("off")

    fig.suptitle("Các cảnh được chọn có lợi cho YOLO26n · Hai mô hình cùng chạy OpenVINO INT8", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return picked_names


def save_success_failure_gallery(
    res_26_int8: dict[str, Any],
    gt_by_img: dict[int, list[dict[str, Any]]],
    img_meta: dict[int, dict[str, Any]],
    class_names: dict[int, dict[str, str]],
    out_png: Path,
) -> dict[str, list[str]]:
    """Save 2x3 qualitative gallery: top row = impressive successes (dense, low-light, small), bottom = real failures."""
    recs = [r for r in res_26_int8["per_image"] if r["is_street"] and r["gt"] >= 1]

    # Top row: 1) Dense multi-sign perfect, 2) Low-light perfect, 3) Small-sign multi-box perfect
    perfect = [r for r in recs if not (r["fn"] or r["bg_fp"] or r["cls_err"] or r["loc_err"])
               and Path(r["path"]).name != "0759.jpg"]  # Class 9 annotation is under review.
    dense_ok = sorted(perfect, key=lambda r: (-r["gt"], -r["small_gt"]))
    dark_ok = sorted([r for r in perfect if r["is_dark"] and r["gt"] >= 2], key=lambda r: r["brightness"])
    small_ok = sorted([r for r in perfect if r["small_gt"] >= 3], key=lambda r: -r["small_gt"])

    successes: list[tuple[str, dict[str, Any]]] = []
    used_ids: set[int] = set()
    for tag, pool in (("Đường phố đông biển", dense_ok), ("Độ sáng thấp (V < 90)", dark_ok), ("Nhiều biển nhỏ", small_ok)):
        for r in pool:
            if r["img_id"] not in used_ids:
                successes.append((tag, r))
                used_ids.add(r["img_id"])
                break

    # Bottom row: 1) Classification confusion, 2) Missed small signs (FN), 3) False Positive / Localization
    cls_fail = sorted([r for r in recs if r["cls_err"] >= 1], key=lambda r: (-r["cls_err"], -r["gt"]))
    fn_fail = sorted([r for r in recs if r["fn"] >= 2 and r["small_gt"] >= 2], key=lambda r: (-r["fn"], -r["small_gt"]))
    fp_fail = sorted([r for r in recs if r["bg_fp"] >= 2 or r["loc_err"] >= 1], key=lambda r: (-(r["bg_fp"] + r["loc_err"]), r["img_id"]))

    failures: list[tuple[str, dict[str, Any]]] = []
    for tag, pool in (("Sai lớp", cls_fail), ("Bỏ sót biển", fn_fail), ("FP khác hoặc lệch vị trí", fp_fail)):
        for r in pool:
            if r["img_id"] not in used_ids:
                failures.append((tag, r))
                used_ids.add(r["img_id"])
                break

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=145)
    for col_i, (tag, r) in enumerate(successes[:3]):
        im = cv2.imread(r["path"])
        vis = draw_detections_vn(
            im, r["pred_boxes_orig"], r["pred_scores"], r["pred_cls"], class_names, lang="vn",
        )
        axes[0, col_i].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        axes[0, col_i].set_title(f"{Path(r['path']).name} · {tag}\nTP {r['tp']}/{r['gt']} · Biển nhỏ {r['small_tp']}/{r['small_gt']} · FP 0", fontsize=9.5, fontweight="bold", color="#1b5e20")
        axes[0, col_i].axis("off")

    for col_i, (tag, r) in enumerate(failures[:3]):
        im = cv2.imread(r["path"]).copy()
        # Draw GT boxes in thin bright green first so misses/confusions are immediately visible
        sc = float(img_meta[r["img_id"]]["scale"])
        for g in gt_by_img.get(r["img_id"], []):
            x1, y1, x2, y2 = [int(round(v / sc)) for v in g["xyxy"]]
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 230, 118), 2)
        vis = draw_detections_vn(
            im, r["pred_boxes_orig"], r["pred_scores"], r["pred_cls"], class_names, lang="vn",
        )
        axes[1, col_i].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        axes[1, col_i].set_title(f"{Path(r['path']).name} · {tag} (xanh lá là GT)\nCLS {r['cls_err']} · LOC {r['loc_err']} · FP khác {r['bg_fp']} · FN {r['fn']}", fontsize=9.5, fontweight="bold", color="#b71c1c")
        axes[1, col_i].axis("off")

    fig.suptitle("YOLO26n OpenVINO INT8 · Ví dụ khớp nhãn và các trường hợp cần xem lại", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return {
        "successes": [Path(r["path"]).name for _, r in successes],
        "failures": [Path(r["path"]).name for _, r in failures],
    }


def main() -> None:
    out_dir = ROOT_DIR / "reports" / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = load_class_names()

    data_yaml = ROOT_DIR / "data" / "processed" / "data.yaml"
    img_dir, lbl_dir, names_en = resolve_split_dirs(data_yaml, "test")
    img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    gt_dict, img_meta, street_ids, cropped_ids = build_coco_gt(img_paths, lbl_dir, names_en, eval_imgsz=640)

    gt_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in gt_dict["annotations"]:
        x, y, w, h = ann["bbox"]
        gt_by_img.setdefault(int(ann["image_id"]), []).append(
            {"cid": int(ann["category_id"]), "xyxy": [x, y, x + w, y + h], "area": float(ann["area"])}
        )

    # Precompute image brightness (HSV V mean) for low-light vs daylight subgrouping
    brightness_by_img: dict[int, float] = {}
    for img_id, p in enumerate(img_paths, start=1):
        im = cv2.imread(str(p))
        if im is None:
            raise ValueError(f"Cannot decode {p}")
        brightness_by_img[img_id] = float(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2].mean())

    print(f"Auditing errors across {len(img_paths)} processed test images ({len(gt_dict['annotations'])} GT boxes)...")
    res_26_int8 = audit_model_errors("yolo26n", "openvino_int8", img_paths, gt_by_img, img_meta, street_ids, brightness_by_img)
    res_26_fp32 = audit_model_errors("yolo26n", "pytorch_fp32", img_paths, gt_by_img, img_meta, street_ids, brightness_by_img)
    res_11_int8 = audit_model_errors("yolo11n", "openvino_int8", img_paths, gt_by_img, img_meta, street_ids, brightness_by_img)

    res_11_fp32 = audit_model_errors("yolo11n", "pytorch_fp32", img_paths, gt_by_img, img_meta, street_ids, brightness_by_img)

    # Save top confusions & per-class error CSV for YOLO26n OpenVINO INT8
    conf_rows = [
        {
            "gt_id": g,
            "gt_en": class_names[g]["en"],
            "gt_vn": class_names[g]["vn"],
            "pred_id": p,
            "pred_en": class_names[p]["en"],
            "pred_vn": class_names[p]["vn"],
            "count": cnt,
        }
        for (g, p), cnt in res_26_int8["confusions"].most_common(30)
    ]
    pd.DataFrame(conf_rows).to_csv(out_dir / "top_confusions.csv", index=False, encoding="utf-8-sig")

    pc_rows = []
    for cid in range(82):
        st = res_26_int8["per_class"].get(cid, {"GT": 0, "TP": 0, "FP": 0, "FN": 0})
        prec = st["TP"] / max(1, st["TP"] + st["FP"])
        rec = st["TP"] / max(1, st["GT"])
        pc_rows.append(
            {
                "class_id": cid,
                "en": class_names[cid]["en"],
                "vn": class_names[cid]["vn"],
                "GT": st["GT"],
                "TP": st["TP"],
                "FP": st["FP"],
                "FN": st["FN"],
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "is_long_tail": cid in LONG_TAIL_CLASS_IDS,
                "is_flip_sensitive": cid in FLIP_SENSITIVE_CLASS_IDS,
            }
        )
    per_class = pd.DataFrame(pc_rows)
    group_recall(per_class).to_csv(out_dir / "macro_recall.csv", index=False, float_format="%.10f")
    per_class.sort_values(["recall", "FN"], ascending=[True, False]).to_csv(
        out_dir / "per_class_errors.csv", index=False, encoding="utf-8-sig"
    )

    plot_error_charts(res_26_int8, res_26_fp32, res_11_int8, res_11_fp32, class_names, out_dir / "error_breakdown_charts.png")
    dfl_picks = save_dfl_comparison_gallery(
        res_26_int8, res_11_int8, gt_by_img, img_meta, class_names, out_dir / "qualitative_dfl_vs_dflfree.png"
    )
    gal_picks = save_success_failure_gallery(
        res_26_int8, gt_by_img, img_meta, class_names, out_dir / "qualitative_gallery_success_and_failure.png"
    )

    def strip_heavy(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": r["model"],
            "level": r["level"],
            "conf_thres": r["conf_thres"],
            "counts": r["counts"],
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1"],
            "by_size": r["by_size"],
            "by_group": r["by_group"],
        }

    summary = {
        "test_images": len(img_paths),
        "gt_boxes": len(gt_dict["annotations"]),
        "low_light_images": sum(1 for v in brightness_by_img.values() if v < 90.0),
        "yolo26n_openvino_int8": strip_heavy(res_26_int8),
        "yolo26n_pytorch_fp32": strip_heavy(res_26_fp32),
        "yolo11n_openvino_int8": strip_heavy(res_11_int8),
        "yolo11n_pytorch_fp32": strip_heavy(res_11_fp32),
        "definitions": {"low_light": "mean HSV V < 90", "BG_FP": "Other FP including duplicates", "iou_tp": 0.5, "iou_loc": 0.1},
        "top_10_confusions_yolo26n_int8": conf_rows[:10],
        "dfl_gallery_images": dfl_picks,
        "qualitative_gallery_images": gal_picks,
    }
    (out_dir / "error_analysis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[OK] Error analysis artifacts saved in {out_dir}")


if __name__ == "__main__":
    main()
