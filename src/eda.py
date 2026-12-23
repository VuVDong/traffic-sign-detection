"""Comprehensive Object Detection Exploratory Data Analysis (EDA) pipeline.

Performs a read-only audit of the Vietnam Traffic Sign Detection dataset (YOLO format):
1. File & image integrity (corrupt images, orphan files, background images, EXIF orientation)
2. Label & bbox integrity (parse errors, invalid class IDs, OOB coords, overlapping/conflicting boxes)
3. Exact (MD5) & near-duplicate (pHash) detection + cross-split data leakage audit
4. Class distribution, long-tail imbalance, metadata verification, and split drift
5. Bounding box geometry, COCO scale breakdown across target imgsz (native/640/960/1280), spatial heatmap
6. Image properties (resolutions, aspect ratios, brightness, contrast, blur/sharpness)
7. Visual inspection grids (samples, edge cases, class 31 verification, cross-split leakage pairs)

Outputs:
- reports/eda_summary.json
- reports/anomalies/*.csv
- reports/figures/*.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import imagehash
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import ExifTags, Image, ImageOps
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm
from augmentations import FLIP_SENSITIVE_CLASS_IDS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

warnings.filterwarnings("ignore", category=UserWarning)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
EXIF_ORIENTATION_TAG = next(
    (k for k, v in ExifTags.TAGS.items() if v == "Orientation"), 274
)

# Configure matplotlib font for Vietnamese Unicode support on Windows
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="Segoe UI")


def raw_sha256(raw_dir: Path) -> str:
    """Hash the sorted relative paths and file contents, independent of the project location."""
    digest = hashlib.sha256()
    for path in sorted(raw_dir.rglob("*"), key=lambda p: p.as_posix()):
        if path.is_file():
            digest.update(path.relative_to(raw_dir).as_posix().encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def find_dataset_root(raw_dir: Path) -> Path:
    """Locate the directory containing train/val/test folders inside raw_dir."""
    candidates = [raw_dir, raw_dir / "dataset"]
    for cand in candidates:
        if (cand / "train" / "images").is_dir():
            return cand
    for train_imgs in raw_dir.rglob("train/images"):
        if train_imgs.is_dir():
            return train_imgs.parent.parent
    raise FileNotFoundError(f"Could not locate train/images under {raw_dir.resolve()}")


def load_class_metadata(raw_dir: Path, dataset_root: Path) -> pd.DataFrame:
    """Load classid.csv from raw_dir or dataset_root."""
    for cand in [raw_dir / "classid.csv", dataset_root / "classid.csv", dataset_root.parent / "classid.csv"]:
        if cand.exists():
            df = pd.read_csv(cand, encoding="utf-8-sig")
            df.columns = [c.strip() for c in df.columns]
            return df
    raise FileNotFoundError(f"Could not find classid.csv under {raw_dir.resolve()}")


def compute_iou_matrix(boxes_xyxy: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix for N boxes in [x1, y1, x2, y2] format."""
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    x1 = np.maximum(boxes_xyxy[:, None, 0], boxes_xyxy[None, :, 0])
    y1 = np.maximum(boxes_xyxy[:, None, 1], boxes_xyxy[None, :, 1])
    x2 = np.minimum(boxes_xyxy[:, None, 2], boxes_xyxy[None, :, 2])
    y2 = np.minimum(boxes_xyxy[:, None, 3], boxes_xyxy[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area = np.maximum(0.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * np.maximum(
        0.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    )
    union = area[:, None] + area[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def inspect_single_image(task: tuple[str, Path, Path | None]) -> dict[str, Any]:
    """Decode one image once to extract integrity, hashes, dimensions, and visual stats."""
    split, img_path, lbl_path = task
    rec: dict[str, Any] = {
        "split": split,
        "stem": img_path.stem,
        "filename": img_path.name,
        "rel_path": str(img_path),
        "label_path": str(lbl_path) if lbl_path else "",
        "has_label_file": lbl_path is not None and lbl_path.exists(),
        "file_size_bytes": img_path.stat().st_size,
        "ext": img_path.suffix.lower(),
        "corrupt": False,
        "error": "",
        "md5": "",
        "phash_hex": "",
        "phash_u64": np.uint64(0),
        "width": 0,
        "height": 0,
        "mode": "",
        "exif_orientation": 1,
        "brightness_mean": np.nan,
        "contrast_std": np.nan,
        "saturation_mean": np.nan,
        "blur_laplacian_var": np.nan,
        "letterbox_tb": False,
        "letterbox_all4": False,
        "active_brightness_mean": np.nan,
    }
    try:
        raw_bytes = img_path.read_bytes()
        rec["md5"] = hashlib.md5(raw_bytes).hexdigest()

        with Image.open(BytesIO(raw_bytes)) as img:
            rec["mode"] = img.mode
            exif = img.getexif()
            if exif and EXIF_ORIENTATION_TAG in exif:
                try:
                    rec["exif_orientation"] = int(exif[EXIF_ORIENTATION_TAG])
                except Exception:
                    rec["exif_orientation"] = 1

            # Force full pixel decode
            img.load()
            w, h = img.size
            rec["width"] = w
            rec["height"] = h

            rgb = img.convert("RGB")
            ph = imagehash.phash(rgb, hash_size=8)
            ph_hex = str(ph)
            rec["phash_hex"] = ph_hex
            rec["phash_u64"] = np.uint64(int(ph_hex, 16))

            arr = np.asarray(rgb, dtype=np.uint8)

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        rec["brightness_mean"] = float(gray.mean())
        rec["contrast_std"] = float(gray.std())

        # Detect pure-black letterbox borders & active-area luminance
        if h >= 40 and w >= 40:
            is_tb = bool(gray[:20, :].mean() < 5.0 and gray[-20:, :].mean() < 5.0)
            is_lr = bool(gray[:, :20].mean() < 5.0 and gray[:, -20:].mean() < 5.0)
            rec["letterbox_tb"] = is_tb
            rec["letterbox_all4"] = bool(is_tb and is_lr)
        active_px = gray[gray > 3]
        rec["active_brightness_mean"] = float(active_px.mean()) if len(active_px) > 0 else 0.0

        # Downscale to max side 640 for resolution-invariant blur & fast HSV saturation
        max_side = max(w, h)
        if max_side > 640:
            scale = 640.0 / max_side
            new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            gray_norm = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
            rgb_small = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            gray_norm = gray
            rgb_small = arr

        rec["blur_laplacian_var"] = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
        hsv = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2HSV)
        rec["saturation_mean"] = float(hsv[:, :, 1].mean())

    except Exception as exc:
        rec["corrupt"] = True
        rec["error"] = f"{type(exc).__name__}: {exc}"

    return rec


def find_near_duplicates_phash(
    img_df: pd.DataFrame, max_hamming: int = 6, chunk_size: int = 512
) -> pd.DataFrame:
    """Vectorized all-pairs Hamming distance over 64-bit pHashes."""
    valid = img_df[~img_df["corrupt"]].reset_index(drop=True)
    n = len(valid)
    hashes = valid["phash_u64"].to_numpy(dtype=np.uint64)
    md5s = valid["md5"].to_numpy()
    splits = valid["split"].to_numpy()
    paths = valid["rel_path"].to_numpy()
    stems = valid["stem"].to_numpy()

    rows = []
    for i in range(0, n, chunk_size):
        i_end = min(i + chunk_size, n)
        h_chunk = hashes[i:i_end, None]  # (C, 1)
        xor = np.bitwise_xor(h_chunk, hashes[None, i:])  # (C, N - i)

        # Fast 64-bit popcount via 8-bit LUT
        dist = np.zeros(xor.shape, dtype=np.uint8)
        for shift in range(0, 64, 8):
            dist += POPCOUNT_LUT[(xor >> np.uint64(shift)) & np.uint64(0xFF)]

        local_r, local_c = np.where(dist <= max_hamming)
        for lr, lc in zip(local_r, local_c):
            idx_a = i + int(lr)
            idx_b = i + int(lc)
            if idx_b <= idx_a:
                continue
            # Exclude exact MD5 duplicates (reported separately)
            if md5s[idx_a] == md5s[idx_b]:
                continue
            rows.append(
                {
                    "hamming_dist": int(dist[lr, lc]),
                    "cross_split": bool(splits[idx_a] != splits[idx_b]),
                    "split_a": splits[idx_a],
                    "stem_a": stems[idx_a],
                    "path_a": paths[idx_a],
                    "split_b": splits[idx_b],
                    "stem_b": stems[idx_b],
                    "path_b": paths[idx_b],
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "hamming_dist",
                "cross_split",
                "split_a",
                "stem_a",
                "path_a",
                "split_b",
                "stem_b",
                "path_b",
            ]
        )
    return pd.DataFrame(rows).sort_values(
        ["cross_split", "hamming_dist", "split_a", "split_b"],
        ascending=[False, True, True, True],
    )


def coco_bucket_percentages(
    w_norm: np.ndarray,
    h_norm: np.ndarray,
    img_w: np.ndarray,
    img_h: np.ndarray,
    target_imgsz: int | None = None,
) -> dict[str, float]:
    """Compute COCO Small/Medium/Large percentages at native or letterboxed target_imgsz."""
    if target_imgsz is None:
        bw = w_norm * img_w
        bh = h_norm * img_h
    else:
        scale = target_imgsz / np.maximum(img_w, img_h)
        bw = w_norm * img_w * scale
        bh = h_norm * img_h * scale

    area = bw * bh
    min_dim = np.minimum(bw, bh)
    total = max(1, len(area))
    return {
        "small_pct": float((area < 32 * 32).sum() / total * 100),
        "medium_pct": float(((area >= 32 * 32) & (area < 96 * 96)).sum() / total * 100),
        "large_pct": float((area >= 96 * 96).sum() / total * 100),
        "lt_16px_min_side_pct": float((min_dim < 16).sum() / total * 100),
        "lt_24px_min_side_pct": float((min_dim < 24).sum() / total * 100),
        "median_w_px": float(np.median(bw)),
        "median_h_px": float(np.median(bh)),
        "p10_min_side_px": float(np.percentile(min_dim, 10)),
    }


def draw_annotated_image(
    ax: plt.Axes,
    img_path: Path,
    boxes_df: pd.DataFrame,
    class_map: dict[int, str],
    title: str,
    highlight_class: int | None = None,
) -> None:
    """Render an image with YOLO bounding boxes onto a matplotlib Axes."""
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        ax.imshow(im)

    cmap = plt.get_cmap("tab20")
    for _, row in boxes_df.iterrows():
        cid = int(row["class_id"])
        x1 = (row["x_center"] - row["w"] / 2) * w
        y1 = (row["y_center"] - row["h"] / 2) * h
        bw = row["w"] * w
        bh = row["h"] * h
        color = "#ff2222" if (highlight_class is not None and cid == highlight_class) else cmap(cid % 20)
        lw = 2.4 if (highlight_class is not None and cid == highlight_class) else 1.8
        rect = patches.Rectangle((x1, y1), bw, bh, linewidth=lw, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        label_txt = f"{cid}: {class_map.get(cid, '?')[:22]}"
        ax.text(
            max(0, x1),
            max(12, y1 - 3),
            label_txt,
            fontsize=7,
            color="white",
            bbox=dict(facecolor=color, alpha=0.82, pad=1.2, edgecolor="none"),
        )
    ax.set_title(title, fontsize=8.5, pad=4)
    ax.axis("off")


def generate_figures(
    fig_dir: Path,
    img_df: pd.DataFrame,
    box_df: pd.DataFrame,
    class_stats: pd.DataFrame,
    scale_summary: dict[str, dict[str, float]],
    exact_dup_df: pd.DataFrame,
    near_dup_df: pd.DataFrame,
    class_map_vn: dict[int, str],
    class_map_en: dict[int, str],
) -> None:
    """Generate all EDA plots and visual inspection grids."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 01: Split overview & boxes-per-image distribution
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    split_counts = (
        img_df.groupby("split")
        .agg(
            total_images=("stem", "count"),
            bg_images=("num_boxes", lambda s: int((s == 0).sum())),
            total_boxes=("num_boxes", "sum"),
        )
        .reindex(SPLITS)
    )
    split_counts["labeled_images"] = split_counts["total_images"] - split_counts["bg_images"]

    x = np.arange(len(SPLITS))
    axes[0].bar(x, split_counts["labeled_images"], label="Có nhãn (Labeled)", color="#2563eb")
    axes[0].bar(
        x,
        split_counts["bg_images"],
        bottom=split_counts["labeled_images"],
        label="Ảnh nền / 0 box (Background)",
        color="#f59e0b",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(SPLITS)
    axes[0].set_ylabel("Số lượng ảnh")
    axes[0].set_title("Phân bố ảnh theo Split")
    axes[0].legend(fontsize=8)
    for idx, sp in enumerate(SPLITS):
        tot = split_counts.loc[sp, "total_images"]
        bg = split_counts.loc[sp, "bg_images"]
        axes[0].text(idx, tot + tot * 0.015, f"{tot:,}\n(bg: {bg})", ha="center", va="bottom", fontsize=8.5)

    axes[1].bar(x, split_counts["total_boxes"], color=["#1d4ed8", "#059669", "#7c3aed"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(SPLITS)
    axes[1].set_ylabel("Số lượng Bounding Box")
    axes[1].set_title("Tổng số Bounding Box theo Split")
    for idx, sp in enumerate(SPLITS):
        tb = split_counts.loc[sp, "total_boxes"]
        avg = tb / max(1, split_counts.loc[sp, "total_images"])
        axes[1].text(idx, tb + tb * 0.015, f"{tb:,}\n({avg:.2f}/ảnh)", ha="center", va="bottom", fontsize=8.5)

    max_bpi = min(int(img_df["num_boxes"].max()), 15)
    clipped_bpi = img_df["num_boxes"].clip(upper=max_bpi)
    bpi_counts = clipped_bpi.value_counts().sort_index()
    axes[2].bar(bpi_counts.index, bpi_counts.values, color="#0ea5e9", edgecolor="#0369a1")
    axes[2].set_xlabel(f"Số box / ảnh (nhóm >= {max_bpi} gộp vào cột cuối)")
    axes[2].set_ylabel("Số ảnh")
    axes[2].set_title(
        f"Phân bố số lượng biển báo trên mỗi ảnh (max={int(img_df['num_boxes'].max())})"
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "01_split_overview.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 02: Full 82-class distribution horizontal bar chart
    # ------------------------------------------------------------------
    cs_sorted = class_stats.sort_values("total_boxes", ascending=True)
    fig, ax = plt.subplots(figsize=(13, 19))
    y = np.arange(len(cs_sorted))
    ax.barh(y, cs_sorted["train_boxes"], label="Train", color="#2563eb")
    ax.barh(y, cs_sorted["val_boxes"], left=cs_sorted["train_boxes"], label="Val", color="#10b981")
    ax.barh(
        y,
        cs_sorted["test_boxes"],
        left=cs_sorted["train_boxes"] + cs_sorted["val_boxes"],
        label="Test",
        color="#f59e0b",
    )
    labels = [
        f"[{int(r.class_id):02d}] {r.classes_vn[:36]}" for r in cs_sorted.itertuples()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Số lượng Bounding Box")
    ax.set_title("Phân bố toàn bộ 82 lớp biển báo (Train / Val / Test)", fontsize=12, fontweight="bold")
    ax.axvline(100, color="#ef4444", linestyle="--", linewidth=1, alpha=0.8, label="Ngưỡng 100 mẫu")
    ax.legend(loc="lower right")
    for idx, row in enumerate(cs_sorted.itertuples()):
        ax.text(row.total_boxes + 8, idx, f"{int(row.total_boxes)}", va="center", fontsize=6.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_class_distribution_all82.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 03: Class Imbalance (Lorenz / Top vs Bottom) & Split Drift
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    counts_desc = np.sort(class_stats["total_boxes"].to_numpy())[::-1]
    cum_boxes = np.cumsum(counts_desc) / max(1, counts_desc.sum()) * 100
    cum_classes = np.arange(1, len(counts_desc) + 1) / len(counts_desc) * 100
    axes[0].plot(cum_classes, cum_boxes, linewidth=2.2, color="#2563eb", label="Phân bố thực tế")
    axes[0].plot([0, 100], [0, 100], linestyle="--", color="gray", label="Cân bằng hoàn hảo")
    axes[0].fill_between(cum_classes, cum_boxes, cum_classes, alpha=0.12, color="#2563eb")
    axes[0].set_xlabel("% Số lớp (xếp từ phổ biến nhất đến hiếm nhất)")
    axes[0].set_ylabel("% Tổng số Bounding Box tích lũy")
    top20_share = float(cum_boxes[int(len(counts_desc) * 0.2) - 1])
    axes[0].set_title(f"Mức độ mất cân bằng lớp (Top 20% class chiếm {top20_share:.1f}% box)")
    axes[0].legend()

    # Split proportion deviation per class
    cs_drift = class_stats.sort_values("train_ratio", ascending=True)
    axes[1].scatter(
        cs_drift["total_boxes"],
        cs_drift["val_ratio"] * 100,
        alpha=0.75,
        label="Val %",
        color="#10b981",
        s=32,
    )
    axes[1].scatter(
        cs_drift["total_boxes"],
        cs_drift["test_ratio"] * 100,
        alpha=0.75,
        label="Test %",
        color="#f59e0b",
        s=32,
        marker="^",
    )
    axes[1].axhline(10.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Mục tiêu 10%")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Tổng số box của lớp (log scale)")
    axes[1].set_ylabel("Tỷ lệ mẫu rơi vào Val / Test (%)")
    axes[1].set_title("Độ lệch phân chia Val/Test theo quy mô lớp (Split Drift)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "03_split_drift_and_imbalance.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 04: Bounding Box Geometry & COCO Scale across imgsz
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))

    # (a) Pixel W vs H scatter (sampled if very large)
    sample_b = box_df.sample(min(12000, len(box_df)), random_state=42)
    axes[0, 0].scatter(sample_b["w_px"], sample_b["h_px"], s=5, alpha=0.22, color="#2563eb")
    axes[0, 0].axvline(32, color="#ef4444", linestyle="--", linewidth=1, label="32 px")
    axes[0, 0].axhline(32, color="#ef4444", linestyle="--", linewidth=1)
    axes[0, 0].axvline(96, color="#10b981", linestyle="--", linewidth=1, label="96 px")
    axes[0, 0].axhline(96, color="#10b981", linestyle="--", linewidth=1)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_xlabel("Chiều rộng box (px, gốc)")
    axes[0, 0].set_ylabel("Chiều cao box (px, gốc)")
    axes[0, 0].set_title("Phân bố kích thước Bounding Box (Native px)")
    axes[0, 0].legend()

    # (b) Aspect ratio distribution
    ar_clipped = box_df["aspect_ratio"].clip(upper=3.0)
    axes[0, 1].hist(ar_clipped, bins=60, color="#0ea5e9", edgecolor="white", alpha=0.85)
    axes[0, 1].axvline(1.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Vuông (AR = 1.0)")
    axes[0, 1].set_xlabel("Tỷ lệ khung hình box W/H (cắt ngưỡng 3.0)")
    axes[0, 1].set_ylabel("Số lượng box")
    axes[0, 1].set_title(
        f"Aspect Ratio của Box (median={box_df['aspect_ratio'].median():.2f}, p95={box_df['aspect_ratio'].quantile(0.95):.2f})"
    )
    axes[0, 1].legend()

    # (c) COCO Small / Medium / Large across target imgsz
    res_keys = ["native", "640", "800", "960", "1024", "1280"]
    res_labels = ["Native", "imgsz=640", "imgsz=800", "imgsz=960", "imgsz=1024", "imgsz=1280"]
    smalls = [scale_summary[k]["small_pct"] for k in res_keys]
    mediums = [scale_summary[k]["medium_pct"] for k in res_keys]
    larges = [scale_summary[k]["large_pct"] for k in res_keys]
    x_r = np.arange(len(res_keys))
    axes[1, 0].bar(x_r, smalls, label="Small (<32² px)", color="#ef4444")
    axes[1, 0].bar(x_r, mediums, bottom=smalls, label="Medium (32²–96² px)", color="#f59e0b")
    axes[1, 0].bar(
        x_r,
        larges,
        bottom=np.array(smalls) + np.array(mediums),
        label="Large (≥96² px)",
        color="#10b981",
    )
    axes[1, 0].set_xticks(x_r)
    axes[1, 0].set_xticklabels(res_labels, rotation=15)
    axes[1, 0].set_ylabel("Tỷ lệ (%)")
    axes[1, 0].set_title("Tỷ lệ biển báo Small / Medium / Large theo độ phân giải train")
    axes[1, 0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.8, framealpha=0.9)
    axes[1, 0].set_ylim(0, 114)
    for idx, s_val in enumerate(smalls):
        axes[1, 0].text(idx, s_val / 2, f"{s_val:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")

    # (d) Normalized area distribution (log10)
    norm_area_pct = (box_df["norm_area"] * 100.0).clip(lower=1e-4)
    axes[1, 1].hist(np.log10(norm_area_pct), bins=60, color="#7c3aed", edgecolor="white", alpha=0.85)
    axes[1, 1].set_xlabel("log10(% diện tích ảnh mà biển báo chiếm)")
    axes[1, 1].set_ylabel("Số lượng box")
    axes[1, 1].set_title(
        f"Diện tích tương đối của biển báo (median={box_df['norm_area'].median()*100:.3f}% ảnh)"
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "04_bbox_geometry_and_scales.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 05: Spatial distribution heatmap (centers + occupancy)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    h_centers, xedges, yedges = np.histogram2d(
        box_df["x_center"].clip(0, 1),
        box_df["y_center"].clip(0, 1),
        bins=50,
        range=[[0, 1], [0, 1]],
    )
    im0 = axes[0].imshow(
        h_centers.T,
        origin="upper",
        extent=[0, 1, 1, 0],
        cmap="inferno",
        aspect="auto",
    )
    axes[0].set_xlabel("x_center (chuẩn hóa)")
    axes[0].set_ylabel("y_center (chuẩn hóa, 0 = đỉnh ảnh)")
    axes[0].set_title("Mật độ tọa độ tâm biển báo (Center Heatmap)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Box occupancy grid (64x64)
    grid = np.zeros((64, 64), dtype=np.float32)
    x1_i = np.clip((box_df["x1"].to_numpy() * 64).astype(int), 0, 63)
    x2_i = np.clip(np.ceil(box_df["x2"].to_numpy() * 64).astype(int), 1, 64)
    y1_i = np.clip((box_df["y1"].to_numpy() * 64).astype(int), 0, 63)
    y2_i = np.clip(np.ceil(box_df["y2"].to_numpy() * 64).astype(int), 1, 64)
    for xa, xb, ya, yb in zip(x1_i, x2_i, y1_i, y2_i):
        grid[ya:yb, xa:xb] += 1.0
    im1 = axes[1].imshow(grid, origin="upper", extent=[0, 1, 1, 0], cmap="viridis", aspect="auto")
    axes[1].set_xlabel("Vị trí ngang X")
    axes[1].set_ylabel("Vị trí dọc Y (0 = đỉnh ảnh)")
    axes[1].set_title("Bản đồ vùng phủ Bounding Box (Spatial Occupancy)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / "05_spatial_heatmap.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 06: Image properties (resolutions, brightness, blur, saturation)
    # ------------------------------------------------------------------
    valid_img = img_df[~img_df["corrupt"]].copy()
    valid_img["res_str"] = valid_img["width"].astype(str) + "x" + valid_img["height"].astype(str)
    top_res = valid_img["res_str"].value_counts().head(12)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].barh(top_res.index[::-1], top_res.values[::-1], color="#2563eb")
    axes[0, 0].set_xlabel("Số lượng ảnh")
    axes[0, 0].set_title(f"Top 12 độ phân giải phổ biến (tổng {valid_img['res_str'].nunique()} độ phân giải)")
    for idx, val in enumerate(top_res.values[::-1]):
        axes[0, 0].text(val + 10, idx, f"{val:,}", va="center", fontsize=8)

    img_ar = (valid_img["width"] / valid_img["height"]).clip(upper=3.0)
    axes[0, 1].hist(img_ar, bins=50, color="#059669", edgecolor="white")
    axes[0, 1].axvline(16 / 9, color="#ef4444", linestyle="--", label="16:9 (1.78)")
    axes[0, 1].axvline(4 / 3, color="#f59e0b", linestyle="--", label="4:3 (1.33)")
    axes[0, 1].axvline(1.0, color="#6366f1", linestyle="--", label="1:1 (1.00)")
    axes[0, 1].set_xlabel("Tỷ lệ khung hình ảnh (W/H)")
    axes[0, 1].set_ylabel("Số lượng ảnh")
    axes[0, 1].set_title("Phân bố Aspect Ratio của ảnh gốc")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].hist(valid_img["brightness_mean"], bins=60, color="#f59e0b", edgecolor="white")
    axes[1, 0].axvline(50, color="#1e3a8a", linestyle="--", label="Tối/Đêm (<50)")
    axes[1, 0].axvline(210, color="#ef4444", linestyle="--", label="Chói/Sáng gắt (>210)")
    axes[1, 0].set_xlabel("Độ sáng trung bình (0–255)")
    axes[1, 0].set_ylabel("Số lượng ảnh")
    axes[1, 0].set_title(
        f"Phân bố độ sáng ảnh (mean={valid_img['brightness_mean'].mean():.1f}, <50: {(valid_img['brightness_mean']<50).sum()} ảnh)"
    )
    axes[1, 0].legend(fontsize=8)

    blur_vals = valid_img["blur_laplacian_var"].clip(lower=1.0)
    p02_blur = float(valid_img["blur_laplacian_var"].quantile(0.02))
    axes[1, 1].hist(np.log10(blur_vals), bins=60, color="#8b5cf6", edgecolor="white")
    axes[1, 1].axvline(np.log10(max(1.0, p02_blur)), color="#ef4444", linestyle="--", label=f"Bottom 2% ({p02_blur:.1f})")
    axes[1, 1].set_xlabel("log10(Laplacian Variance @ 640px) — càng nhỏ càng mờ")
    axes[1, 1].set_ylabel("Số lượng ảnh")
    axes[1, 1].set_title("Phân bố độ sắc nét / độ mờ (Blur Score)")
    axes[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "06_image_properties.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 07: Random annotated samples across splits
    # ------------------------------------------------------------------
    labeled_imgs = valid_img[valid_img["num_boxes"] > 0]
    rng = np.random.default_rng(42)
    sample_rows = []
    for sp in SPLITS:
        sp_sub = labeled_imgs[labeled_imgs["split"] == sp]
        k = min(3, len(sp_sub))
        if k > 0:
            chosen = sp_sub.iloc[rng.choice(len(sp_sub), size=k, replace=False)]
            sample_rows.append(chosen)
    if sample_rows:
        sample_df = pd.concat(sample_rows, ignore_index=True)
        fig, axes = plt.subplots(3, 3, figsize=(15, 11))
        for ax, (_, r) in zip(axes.flat, sample_df.iterrows()):
            b_sub = box_df[(box_df["split"] == r["split"]) & (box_df["stem"] == r["stem"])]
            draw_annotated_image(
                ax,
                Path(r["rel_path"]),
                b_sub,
                class_map_vn,
                f"[{r['split']}] {r['filename']} ({r['width']}x{r['height']}, {int(r['num_boxes'])} box)",
            )
        fig.suptitle("Ảnh mẫu ngẫu nhiên kèm nhãn Bounding Box (Train / Val / Test)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "07_sample_grid_random.png", dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # 08: Edge cases & anomaly visual inspection (densest, tiniest, darkest, blurriest, class 31)
    # ------------------------------------------------------------------
    edge_cases: list[tuple[str, pd.Series, int | None]] = []
    # Top 2 densest images
    for _, r in valid_img.nlargest(2, "num_boxes").iterrows():
        edge_cases.append((f"Nhiều box nhất ({int(r['num_boxes'])} box) | {r['split']}/{r['filename']}", r, None))
    # Top 2 tiniest boxes
    tiny_boxes = box_df.nsmallest(20, "area_px").drop_duplicates(subset=["split", "stem"]).head(2)
    for _, br in tiny_boxes.iterrows():
        r = valid_img[(valid_img["split"] == br["split"]) & (valid_img["stem"] == br["stem"])].iloc[0]
        edge_cases.append((f"Box siêu nhỏ ({br['w_px']:.0f}x{br['h_px']:.0f}px) | {r['split']}/{r['filename']}", r, int(br["class_id"])))
    # Darkest image
    r_dark = valid_img.nsmallest(1, "brightness_mean").iloc[0]
    edge_cases.append((f"Tối nhất (L={r_dark['brightness_mean']:.1f}) | {r_dark['split']}/{r_dark['filename']}", r_dark, None))
    # Blurriest labeled image
    r_blur = labeled_imgs.nsmallest(1, "blur_laplacian_var").iloc[0]
    edge_cases.append((f"Mờ nhất (LapVar={r_blur['blur_laplacian_var']:.1f}) | {r_blur['split']}/{r_blur['filename']}", r_blur, None))
    # 3 samples of Class 31 (EN: "No Moto Turn Left" vs VN: "Cấm xe máy rẻ phải")
    c31_imgs = box_df[box_df["class_id"] == 31].drop_duplicates(subset=["split", "stem"]).head(3)
    for _, br in c31_imgs.iterrows():
        r = valid_img[(valid_img["split"] == br["split"]) & (valid_img["stem"] == br["stem"])].iloc[0]
        edge_cases.append((f"Verify Class 31 (EN:Left vs VN:Phải) | {r['split']}/{r['filename']}", r, 31))

    if edge_cases:
        n_ec = len(edge_cases)
        ncols = 3
        nrows = math.ceil(n_ec / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.9 * nrows))
        axes_flat = np.atleast_1d(axes).flat
        for idx, ax in enumerate(axes_flat):
            if idx < n_ec:
                title, r, hc = edge_cases[idx]
                b_sub = box_df[(box_df["split"] == r["split"]) & (box_df["stem"] == r["stem"])]
                draw_annotated_image(ax, Path(r["rel_path"]), b_sub, class_map_vn, title, highlight_class=hc)
            else:
                ax.axis("off")
        fig.suptitle("Kiểm tra trực quan các ca biên & nghi vấn nhãn (Edge Cases + Class 31)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / "08_sample_grid_edge_cases.png", dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # 09: Cross-split leakage visual verification (if any exact or near duplicates exist)
    # ------------------------------------------------------------------
    leak_pairs: list[tuple[str, str, str, str, str]] = []
    if len(exact_dup_df) > 0:
        cross_ex = exact_dup_df[exact_dup_df["cross_split"]].head(3)
        for _, r in cross_ex.iterrows():
            leak_pairs.append(("Exact MD5", r["split_a"], r["path_a"], r["split_b"], r["path_b"]))
    if len(near_dup_df) > 0:
        cross_nd = near_dup_df[near_dup_df["cross_split"]].head(3)
        for _, r in cross_nd.iterrows():
            leak_pairs.append((f"pHash d={int(r['hamming_dist'])}", r["split_a"], r["path_a"], r["split_b"], r["path_b"]))

    if leak_pairs:
        nrows = len(leak_pairs)
        fig, axes = plt.subplots(nrows, 2, figsize=(11, 3.4 * nrows))
        if nrows == 1:
            axes = np.array([axes])
        for row_idx, (kind, sp_a, pa, sp_b, pb) in enumerate(leak_pairs):
            for col_idx, (sp, p_str) in enumerate([(sp_a, pa), (sp_b, pb)]):
                p = Path(p_str)
                b_sub = box_df[(box_df["split"] == sp) & (box_df["stem"] == p.stem)]
                draw_annotated_image(
                    axes[row_idx, col_idx],
                    p,
                    b_sub,
                    class_map_vn,
                    f"[{kind}] {sp}/{p.name} ({len(b_sub)} box)",
                )
        fig.suptitle("Minh họa các cặp ảnh rò rỉ dữ liệu giữa các Split (Cross-Split Leakage)", fontsize=12.5, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.975])
        fig.savefig(fig_dir / "09_leakage_examples.png", dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # 10: Zoomed crops of Class 31 (EN: No Moto Turn Left vs VN: Cấm xe máy rẻ phải)
    # ------------------------------------------------------------------
    c31_top = box_df[box_df["class_id"] == 31].nlargest(6, "area_px")
    if len(c31_top) > 0:
        fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.2))
        for ax, (_, br) in zip(axes.flat, c31_top.iterrows()):
            r = valid_img[(valid_img["split"] == br["split"]) & (valid_img["stem"] == br["stem"])].iloc[0]
            with Image.open(r["rel_path"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                W, H = im.size
                x1 = max(0, int((br["x_center"] - br["w"] * 0.8) * W))
                y1 = max(0, int((br["y_center"] - br["h"] * 0.8) * H))
                x2 = min(W, int((br["x_center"] + br["w"] * 0.8) * W))
                y2 = min(H, int((br["y_center"] + br["h"] * 0.8) * H))
                ax.imshow(im.crop((x1, y1, x2, y2)))
            ax.set_title(f"{r['split']}/{r['filename']} ({br['w_px']:.0f}x{br['h_px']:.0f}px)", fontsize=9)
            ax.axis("off")
        fig.suptitle(
            "Phóng to xác minh Class 31 (EN: No Moto Turn Left vs VN: Cấm xe máy rẻ phải)",
            fontsize=10.5,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "10_class31_zoom_verify.png", dpi=150)
        plt.close(fig)


def run_eda(raw_dir: Path, reports_dir: Path, workers: int, phash_threshold: int) -> None:
    project_raw = Path(__file__).resolve().parents[1] / "data/raw"
    if any(reports_dir.resolve().is_relative_to(root.resolve()) for root in (raw_dir, project_raw)):
        raise ValueError("Reports must be outside the raw dataset")
    if not 0 <= phash_threshold <= 64:
        raise ValueError("Expected pHash distance in 0..64")
    dataset_root = find_dataset_root(raw_dir)
    class_df = load_class_metadata(raw_dir, dataset_root)
    valid_class_ids = set(class_df["ID"].astype(int).tolist())
    class_map_en = dict(zip(class_df["ID"].astype(int), class_df["classes-en"].astype(str)))
    class_map_vn = dict(zip(class_df["ID"].astype(int), class_df["classes-vn"].astype(str)))

    anomalies_dir = reports_dir / "anomalies"
    fig_dir = reports_dir / "figures"
    anomalies_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset root: {dataset_root.resolve()}")
    print(f"Loaded {len(class_df)} classes from classid.csv")

    # ------------------------------------------------------------------
    # 1. Scan files & match images <-> labels
    # ------------------------------------------------------------------
    file_integrity_issues: list[dict[str, Any]] = []
    image_tasks: list[tuple[str, Path, Path | None]] = []

    for split in SPLITS:
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing directory: {img_dir}")

        imgs_by_stem: dict[str, list[Path]] = defaultdict(list)
        for p in sorted(img_dir.iterdir()):
            if p.is_file():
                if p.suffix.lower() in IMAGE_EXTS:
                    imgs_by_stem[p.stem].append(p)
                else:
                    file_integrity_issues.append(
                        {"split": split, "issue_type": "unexpected_file_in_images", "path": str(p), "detail": p.suffix}
                    )

        lbls_by_stem: dict[str, Path] = {}
        if lbl_dir.is_dir():
            for p in sorted(lbl_dir.iterdir()):
                if p.is_file():
                    if p.suffix.lower() == ".txt":
                        lbls_by_stem[p.stem] = p
                    else:
                        file_integrity_issues.append(
                            {"split": split, "issue_type": "unexpected_file_in_labels", "path": str(p), "detail": p.suffix}
                        )

        for stem, paths in imgs_by_stem.items():
            if len(paths) > 1:
                file_integrity_issues.append(
                    {
                        "split": split,
                        "issue_type": "duplicate_stem_different_ext",
                        "path": "; ".join(str(x) for x in paths),
                        "detail": f"{len(paths)} files share stem '{stem}'",
                    }
                )
            for img_p in paths:
                lbl_p = lbls_by_stem.get(stem)
                if lbl_p is None:
                    file_integrity_issues.append(
                        {
                            "split": split,
                            "issue_type": "orphan_image_no_label_file",
                            "path": str(img_p),
                            "detail": "Missing corresponding .txt label file",
                        }
                    )
                image_tasks.append((split, img_p, lbl_p))

        for stem, lbl_p in lbls_by_stem.items():
            if stem not in imgs_by_stem:
                file_integrity_issues.append(
                    {
                        "split": split,
                        "issue_type": "orphan_label_no_image",
                        "path": str(lbl_p),
                        "detail": "Missing corresponding image file",
                    }
                )

    print(f"Inspecting {len(image_tasks):,} images using {workers} worker threads...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        img_records = list(
            tqdm(pool.map(inspect_single_image, image_tasks), total=len(image_tasks), desc="Auditing images")
        )
    img_df = pd.DataFrame(img_records)

    # Log corrupt & EXIF-rotated & non-RGB images
    for _, r in img_df[img_df["corrupt"]].iterrows():
        file_integrity_issues.append(
            {"split": r["split"], "issue_type": "corrupt_image", "path": r["rel_path"], "detail": r["error"]}
        )
    for _, r in img_df[(~img_df["corrupt"]) & (img_df["exif_orientation"] != 1)].iterrows():
        file_integrity_issues.append(
            {
                "split": r["split"],
                "issue_type": "exif_orientation_non_standard",
                "path": r["rel_path"],
                "detail": f"EXIF Orientation={int(r['exif_orientation'])}",
            }
        )
    for _, r in img_df[(~img_df["corrupt"]) & (img_df["mode"] != "RGB")].iterrows():
        file_integrity_issues.append(
            {
                "split": r["split"],
                "issue_type": "non_rgb_color_mode",
                "path": r["rel_path"],
                "detail": f"PIL mode={r['mode']}",
            }
        )

    # ------------------------------------------------------------------
    # 2. Parse labels & audit bounding boxes
    # ------------------------------------------------------------------
    print("Auditing YOLO label files & bounding boxes...")
    label_issues: list[dict[str, Any]] = []
    box_records: list[dict[str, Any]] = []
    num_boxes_col: list[int] = []
    label_sig_map: dict[tuple[str, str], str] = {}

    eps = 1e-5
    for r in tqdm(img_df.itertuples(index=False), total=len(img_df), desc="Auditing labels"):
        if not r.has_label_file or not r.label_path:
            num_boxes_col.append(0)
            label_sig_map[(r.split, r.stem)] = ""
            continue

        lbl_path = Path(r.label_path)
        raw_text = lbl_path.read_text(encoding="utf-8-sig", errors="replace")
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        label_sig_map[(r.split, r.stem)] = "\n".join(sorted(lines))

        parsed_boxes_xyxy: list[list[float]] = []
        parsed_cids: list[int] = []
        valid_count = 0

        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "malformed_line_token_count",
                        "detail": f"Expected 5 tokens, got {len(parts)}: '{line[:60]}'",
                    }
                )
                continue
            try:
                cid_f = float(parts[0])
                cid = int(cid_f)
                xc, yc, bw, bh = map(float, parts[1:])
            except (ValueError, OverflowError):
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "non_numeric_value",
                        "detail": line[:60],
                    }
                )
                continue

            if not (cid_f.is_integer() and all(math.isfinite(v) for v in (xc, yc, bw, bh))):
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "invalid_numeric_or_non_int_class",
                        "detail": line[:60],
                    }
                )
                continue

            if cid not in valid_class_ids:
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "invalid_class_id",
                        "detail": f"class_id={cid}",
                    }
                )

            if bw <= 0 or bh <= 0:
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "zero_or_negative_box_dim",
                        "detail": f"w={bw}, h={bh}",
                    }
                )
                continue

            x1 = xc - bw / 2.0
            y1 = yc - bh / 2.0
            x2 = xc + bw / 2.0
            y2 = yc + bh / 2.0

            if xc < -eps or xc > 1 + eps or yc < -eps or yc > 1 + eps or bw > 1 + eps or bh > 1 + eps:
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "coord_out_of_0_1_range",
                        "detail": f"xc={xc:.5f}, yc={yc:.5f}, w={bw:.5f}, h={bh:.5f}",
                    }
                )
            elif x1 < -0.005 or y1 < -0.005 or x2 > 1.005 or y2 > 1.005:
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "box_corner_exceeds_image_border",
                        "detail": f"x1={x1:.4f}, y1={y1:.4f}, x2={x2:.4f}, y2={y2:.4f}",
                    }
                )

            w_px = bw * r.width
            h_px = bh * r.height
            area_px = w_px * h_px
            ar = w_px / max(1e-6, h_px)

            if r.width > 0 and min(w_px, h_px) < 8.0:
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "tiny_box_lt_8px",
                        "detail": f"class={cid}, size={w_px:.1f}x{h_px:.1f}px",
                    }
                )
            if ar > 5.0 or ar < 0.2:
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "extreme_aspect_ratio",
                        "detail": f"class={cid}, AR={ar:.2f} ({w_px:.1f}x{h_px:.1f}px)",
                    }
                )
            if bw * bh > 0.6:
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": line_no,
                        "issue_type": "huge_box_gt_60pct_image",
                        "detail": f"class={cid}, norm_area={bw*bh:.3f}",
                    }
                )

            parsed_boxes_xyxy.append([x1, y1, x2, y2])
            parsed_cids.append(cid)
            valid_count += 1
            box_records.append(
                {
                    "split": r.split,
                    "stem": r.stem,
                    "class_id": cid,
                    "x_center": xc,
                    "y_center": yc,
                    "w": bw,
                    "h": bh,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "img_w": r.width,
                    "img_h": r.height,
                    "w_px": w_px,
                    "h_px": h_px,
                    "area_px": area_px,
                    "norm_area": bw * bh,
                    "aspect_ratio": ar,
                }
            )

        # Check within-image duplicate / conflicting boxes (IoU >= 0.85)
        if len(parsed_boxes_xyxy) >= 2:
            iou_mat = compute_iou_matrix(np.array(parsed_boxes_xyxy, dtype=np.float32))
            rr, cc = np.where(np.triu(iou_mat >= 0.85, k=1))
            for a, b in zip(rr, cc):
                same_cls = parsed_cids[a] == parsed_cids[b]
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "label_path": r.label_path,
                        "line_no": f"{a+1}&{b+1}",
                        "issue_type": "duplicate_box_same_class" if same_cls else "conflicting_box_diff_class",
                        "detail": f"IoU={iou_mat[a, b]:.3f}, classes=({parsed_cids[a]}, {parsed_cids[b]})",
                    }
                )

        num_boxes_col.append(valid_count)

    img_df["num_boxes"] = num_boxes_col
    box_df = pd.DataFrame(box_records)

    # ------------------------------------------------------------------
    # 3. Exact MD5 duplicates & pHash near-duplicates (Leakage audit)
    # ------------------------------------------------------------------
    print("Running exact MD5 & pHash cross-split leakage audit...")
    valid_img = img_df[~img_df["corrupt"]].copy()
    md5_groups = valid_img.groupby("md5")
    exact_dup_pairs: list[dict[str, Any]] = []
    for md5_val, grp in md5_groups:
        if len(grp) < 2:
            continue
        rows_g = grp.to_dict("records")
        for i in range(len(rows_g)):
            for j in range(i + 1, len(rows_g)):
                a, b = rows_g[i], rows_g[j]
                sig_a = label_sig_map.get((a["split"], a["stem"]), "")
                sig_b = label_sig_map.get((b["split"], b["stem"]), "")
                exact_dup_pairs.append(
                    {
                        "md5": md5_val,
                        "cross_split": bool(a["split"] != b["split"]),
                        "same_labels": bool(sig_a == sig_b),
                        "split_a": a["split"],
                        "stem_a": a["stem"],
                        "path_a": a["rel_path"],
                        "boxes_a": a["num_boxes"],
                        "split_b": b["split"],
                        "stem_b": b["stem"],
                        "path_b": b["rel_path"],
                        "boxes_b": b["num_boxes"],
                    }
                )

    exact_dup_df = pd.DataFrame(exact_dup_pairs)
    if len(exact_dup_df) > 0:
        exact_dup_df = exact_dup_df.sort_values(
            ["cross_split", "same_labels", "split_a", "split_b"],
            ascending=[False, True, True, True],
        )

    near_dup_df = find_near_duplicates_phash(img_df, max_hamming=phash_threshold)

    # ------------------------------------------------------------------
    # 4. Class statistics, imbalance & split drift
    # ------------------------------------------------------------------
    cls_split_boxes = (
        box_df.groupby(["class_id", "split"]).size().unstack(fill_value=0).reindex(columns=SPLITS, fill_value=0)
    )
    cls_split_imgs = (
        box_df.drop_duplicates(["split", "stem", "class_id"])
        .groupby(["class_id", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=SPLITS, fill_value=0)
    )

    class_stats = class_df.rename(
        columns={"ID": "class_id", "classes-en": "classes_en", "classes-vn": "classes_vn", "Count": "csv_count"}
    ).copy()
    class_stats["class_id"] = class_stats["class_id"].astype(int)
    class_stats["train_boxes"] = class_stats["class_id"].map(cls_split_boxes["train"]).fillna(0).astype(int)
    class_stats["val_boxes"] = class_stats["class_id"].map(cls_split_boxes["val"]).fillna(0).astype(int)
    class_stats["test_boxes"] = class_stats["class_id"].map(cls_split_boxes["test"]).fillna(0).astype(int)
    class_stats["total_boxes"] = (
        class_stats["train_boxes"] + class_stats["val_boxes"] + class_stats["test_boxes"]
    )
    class_stats["count_diff_vs_csv"] = class_stats["total_boxes"] - class_stats["csv_count"]
    class_stats["train_imgs"] = class_stats["class_id"].map(cls_split_imgs["train"]).fillna(0).astype(int)
    class_stats["val_imgs"] = class_stats["class_id"].map(cls_split_imgs["val"]).fillna(0).astype(int)
    class_stats["test_imgs"] = class_stats["class_id"].map(cls_split_imgs["test"]).fillna(0).astype(int)
    class_stats["train_ratio"] = class_stats["train_boxes"] / class_stats["total_boxes"].clip(lower=1)
    class_stats["val_ratio"] = class_stats["val_boxes"] / class_stats["total_boxes"].clip(lower=1)
    class_stats["test_ratio"] = class_stats["test_boxes"] / class_stats["total_boxes"].clip(lower=1)

    # Median box size per class
    cls_geom = box_df.groupby("class_id").agg(
        median_w_px=("w_px", "median"),
        median_h_px=("h_px", "median"),
        median_ar=("aspect_ratio", "median"),
        small_native_pct=("area_px", lambda s: float((s < 1024).mean() * 100)),
    )
    class_stats = class_stats.merge(cls_geom, on="class_id", how="left")

    # Jensen-Shannon divergence between split class distributions
    p_train = class_stats["train_boxes"].to_numpy(dtype=float)
    p_val = class_stats["val_boxes"].to_numpy(dtype=float)
    p_test = class_stats["test_boxes"].to_numpy(dtype=float)
    js_train_val = float(jensenshannon(p_train, p_val)) if p_val.sum() > 0 else float("nan")
    js_train_test = float(jensenshannon(p_train, p_test)) if p_test.sum() > 0 else float("nan")
    js_val_test = float(jensenshannon(p_val, p_test)) if (p_val.sum() > 0 and p_test.sum() > 0) else float("nan")

    # ------------------------------------------------------------------
    # 5. Bounding box scale projection across training imgsz
    # ------------------------------------------------------------------
    w_norm = box_df["w"].to_numpy()
    h_norm = box_df["h"].to_numpy()
    im_w = box_df["img_w"].to_numpy()
    im_h = box_df["img_h"].to_numpy()

    scale_summary = {
        "native": coco_bucket_percentages(w_norm, h_norm, im_w, im_h, None),
        "640": coco_bucket_percentages(w_norm, h_norm, im_w, im_h, 640),
        "800": coco_bucket_percentages(w_norm, h_norm, im_w, im_h, 800),
        "960": coco_bucket_percentages(w_norm, h_norm, im_w, im_h, 960),
        "1024": coco_bucket_percentages(w_norm, h_norm, im_w, im_h, 1024),
        "1280": coco_bucket_percentages(w_norm, h_norm, im_w, im_h, 1280),
    }

    # ------------------------------------------------------------------
    # 6. Image quality outliers (very dark, overexposed, very blurry)
    # ------------------------------------------------------------------
    blur_p02 = float(valid_img["blur_laplacian_var"].quantile(0.02))
    quality_outliers = valid_img[
        (valid_img["brightness_mean"] < 50)
        | (valid_img["brightness_mean"] > 210)
        | (valid_img["blur_laplacian_var"] <= blur_p02)
    ][
        [
            "split",
            "filename",
            "rel_path",
            "width",
            "height",
            "num_boxes",
            "brightness_mean",
            "contrast_std",
            "saturation_mean",
            "blur_laplacian_var",
        ]
    ].copy()
    quality_outliers["flag_dark"] = quality_outliers["brightness_mean"] < 50
    quality_outliers["flag_overexposed"] = quality_outliers["brightness_mean"] > 210
    quality_outliers["flag_blurry_p02"] = quality_outliers["blur_laplacian_var"] <= blur_p02

    # ------------------------------------------------------------------
    # 7. Save anomaly CSVs & summary JSON
    # ------------------------------------------------------------------
    pd.DataFrame(file_integrity_issues).to_csv(
        anomalies_dir / "file_integrity_issues.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(label_issues).to_csv(
        anomalies_dir / "label_issues.csv", index=False, encoding="utf-8-sig"
    )
    exact_dup_df.to_csv(anomalies_dir / "exact_duplicates_md5.csv", index=False, encoding="utf-8-sig")
    near_dup_df.to_csv(anomalies_dir / "near_duplicates_phash.csv", index=False, encoding="utf-8-sig")
    class_stats.to_csv(anomalies_dir / "class_stats.csv", index=False, encoding="utf-8-sig")
    quality_outliers.to_csv(anomalies_dir / "image_quality_outliers.csv", index=False, encoding="utf-8-sig")

    # Build summary dictionary
    split_summary = {}
    for sp in SPLITS:
        sub_i = img_df[img_df["split"] == sp]
        sub_b = box_df[box_df["split"] == sp]
        split_summary[sp] = {
            "total_images": int(len(sub_i)),
            "corrupt_images": int(sub_i["corrupt"].sum()),
            "labeled_images": int((sub_i["num_boxes"] > 0).sum()),
            "background_images_zero_box": int((sub_i["num_boxes"] == 0).sum()),
            "missing_label_file": int((~sub_i["has_label_file"]).sum()),
            "total_boxes": int(len(sub_b)),
            "avg_boxes_per_image": float(len(sub_b) / max(1, len(sub_i))),
            "max_boxes_in_single_image": int(sub_i["num_boxes"].max()) if len(sub_i) else 0,
            "unique_classes_present": int(sub_b["class_id"].nunique()) if len(sub_b) else 0,
        }

    flip_sensitive = class_stats[class_stats["class_id"].isin(FLIP_SENSITIVE_CLASS_IDS)]

    summary = {
        "dataset_root": dataset_root.as_posix(),
        "raw_sha256": raw_sha256(raw_dir),
        "total_images": int(len(img_df)),
        "total_boxes": int(len(box_df)),
        "num_classes_metadata": int(len(class_df)),
        "num_classes_observed": int(box_df["class_id"].nunique()),
        "splits": split_summary,
        "file_integrity_issue_counts": dict(Counter(x["issue_type"] for x in file_integrity_issues)),
        "label_issue_counts": dict(Counter(x["issue_type"] for x in label_issues)),
        "duplicates_and_leakage": {
            "exact_md5_groups": int(sum(len(g) > 1 for _, g in md5_groups)),
            "exact_md5_pairs_total": int(len(exact_dup_df)),
            "exact_md5_pairs_cross_split": int(exact_dup_df["cross_split"].sum()) if len(exact_dup_df) else 0,
            "exact_md5_pairs_conflicting_labels": int((~exact_dup_df["same_labels"]).sum()) if len(exact_dup_df) else 0,
            "exact_md5_cross_split_breakdown": (
                exact_dup_df[exact_dup_df["cross_split"]]
                .apply(lambda r: "-".join(sorted([r["split_a"], r["split_b"]])), axis=1)
                .value_counts()
                .to_dict()
                if len(exact_dup_df) and exact_dup_df["cross_split"].any()
                else {}
            ),
            "near_phash_threshold": phash_threshold,
            "near_phash_pairs_total": int(len(near_dup_df)),
            "near_phash_pairs_cross_split": int(near_dup_df["cross_split"].sum()) if len(near_dup_df) else 0,
            "near_phash_cross_split_breakdown": (
                near_dup_df[near_dup_df["cross_split"]]
                .apply(lambda r: "-".join(sorted([r["split_a"], r["split_b"]])), axis=1)
                .value_counts()
                .to_dict()
                if len(near_dup_df) and near_dup_df["cross_split"].any()
                else {}
            ),
            "near_phash_cross_split_hamming_hist": (
                near_dup_df[near_dup_df["cross_split"]]["hamming_dist"].value_counts().sort_index().to_dict()
                if len(near_dup_df) and near_dup_df["cross_split"].any()
                else {}
            ),
            # Unique val/test images contaminated by train
            "val_images_leaked_exact_from_train": int(
                len(
                    set(
                        exact_dup_df[
                            ((exact_dup_df["split_a"] == "train") & (exact_dup_df["split_b"] == "val"))
                        ]["stem_b"]
                    )
                    | set(
                        exact_dup_df[
                            ((exact_dup_df["split_b"] == "train") & (exact_dup_df["split_a"] == "val"))
                        ]["stem_a"]
                    )
                )
            )
            if len(exact_dup_df)
            else 0,
            "test_images_leaked_exact_from_train": int(
                len(
                    set(
                        exact_dup_df[
                            ((exact_dup_df["split_a"] == "train") & (exact_dup_df["split_b"] == "test"))
                        ]["stem_b"]
                    )
                    | set(
                        exact_dup_df[
                            ((exact_dup_df["split_b"] == "train") & (exact_dup_df["split_a"] == "test"))
                        ]["stem_a"]
                    )
                )
            )
            if len(exact_dup_df)
            else 0,
            "val_images_leaked_near_from_train": int(
                len(
                    set(
                        near_dup_df[
                            ((near_dup_df["split_a"] == "train") & (near_dup_df["split_b"] == "val"))
                        ]["stem_b"]
                    )
                    | set(
                        near_dup_df[
                            ((near_dup_df["split_b"] == "train") & (near_dup_df["split_a"] == "val"))
                        ]["stem_a"]
                    )
                )
            )
            if len(near_dup_df)
            else 0,
            "test_images_leaked_near_from_train": int(
                len(
                    set(
                        near_dup_df[
                            ((near_dup_df["split_a"] == "train") & (near_dup_df["split_b"] == "test"))
                        ]["stem_b"]
                    )
                    | set(
                        near_dup_df[
                            ((near_dup_df["split_b"] == "train") & (near_dup_df["split_a"] == "test"))
                        ]["stem_a"]
                    )
                )
            )
            if len(near_dup_df)
            else 0,
        },
        "class_imbalance": {
            "max_class": class_stats.loc[class_stats["total_boxes"].idxmax()][
                ["class_id", "classes_en", "classes_vn", "total_boxes"]
            ].to_dict(),
            "min_class": class_stats.loc[class_stats["total_boxes"].idxmin()][
                ["class_id", "classes_en", "classes_vn", "total_boxes"]
            ].to_dict(),
            "imbalance_ratio_max_min": float(
                class_stats["total_boxes"].max() / max(1, class_stats["total_boxes"].min())
            ),
            "classes_lt_50_boxes": int((class_stats["total_boxes"] < 50).sum()),
            "classes_lt_100_boxes": int((class_stats["total_boxes"] < 100).sum()),
            "classes_zero_in_val": class_stats[class_stats["val_boxes"] == 0]["class_id"].tolist(),
            "classes_zero_in_test": class_stats[class_stats["test_boxes"] == 0]["class_id"].tolist(),
            "classes_lt_5_in_val": class_stats[class_stats["val_boxes"] < 5][
                ["class_id", "classes_vn", "val_boxes", "total_boxes"]
            ].to_dict("records"),
            "classes_lt_5_in_test": class_stats[class_stats["test_boxes"] < 5][
                ["class_id", "classes_vn", "test_boxes", "total_boxes"]
            ].to_dict("records"),
            "classes_count_diff_vs_csv": int((class_stats["count_diff_vs_csv"] != 0).sum()),
            "js_divergence_train_val": js_train_val,
            "js_divergence_train_test": js_train_test,
            "js_divergence_val_test": js_val_test,
            "flip_sensitive_class_count": int(len(flip_sensitive)),
            "flip_sensitive_box_share_pct": float(
                flip_sensitive["total_boxes"].sum() / max(1, class_stats["total_boxes"].sum()) * 100
            ),
        },
        "bbox_geometry": {
            "w_px_percentiles": {
                k: float(np.percentile(box_df["w_px"], p))
                for k, p in [("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95)]
            },
            "h_px_percentiles": {
                k: float(np.percentile(box_df["h_px"], p))
                for k, p in [("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95)]
            },
            "aspect_ratio_percentiles": {
                k: float(np.percentile(box_df["aspect_ratio"], p))
                for k, p in [("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95)]
            },
            "norm_area_median_pct": float(box_df["norm_area"].median() * 100),
            "scale_by_imgsz": scale_summary,
            "spatial_center_mean": {
                "x": float(box_df["x_center"].mean()),
                "y": float(box_df["y_center"].mean()),
            },
            "spatial_upper_half_pct": float((box_df["y_center"] < 0.5).mean() * 100),
            "spatial_right_half_pct": float((box_df["x_center"] > 0.5).mean() * 100),
        },
        "image_properties": {
            "unique_resolutions": int(
                (valid_img["width"].astype(str) + "x" + valid_img["height"].astype(str)).nunique()
            ),
            "top_5_resolutions": (
                (valid_img["width"].astype(str) + "x" + valid_img["height"].astype(str))
                .value_counts()
                .head(5)
                .to_dict()
            ),
            "width_min_median_max": [
                int(valid_img["width"].min()),
                int(valid_img["width"].median()),
                int(valid_img["width"].max()),
            ],
            "height_min_median_max": [
                int(valid_img["height"].min()),
                int(valid_img["height"].median()),
                int(valid_img["height"].max()),
            ],
            "extensions": valid_img["ext"].value_counts().to_dict(),
            "color_modes": valid_img["mode"].value_counts().to_dict(),
            "exif_non_default_count": int((valid_img["exif_orientation"] != 1).sum()),
            "brightness_mean_std": [
                float(valid_img["brightness_mean"].mean()),
                float(valid_img["brightness_mean"].std()),
            ],
            "dark_images_lt_50": int((valid_img["brightness_mean"] < 50).sum()),
            "overexposed_images_gt_210": int((valid_img["brightness_mean"] > 210).sum()),
            "letterbox_top_bottom_count": int(valid_img["letterbox_tb"].sum()),
            "letterbox_all4_count": int(valid_img["letterbox_all4"].sum()),
            "active_area_dark_lt_55": int((valid_img["active_brightness_mean"] < 55).sum()),
            "blur_laplacian_percentiles": {
                k: float(np.percentile(valid_img["blur_laplacian_var"], p))
                for k, p in [("p02", 2), ("p10", 10), ("p50", 50), ("p90", 90)]
            },
        },
    }

    (reports_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Generating EDA visualizations...")
    generate_figures(
        fig_dir=fig_dir,
        img_df=img_df,
        box_df=box_df,
        class_stats=class_stats,
        scale_summary=scale_summary,
        exact_dup_df=exact_dup_df,
        near_dup_df=near_dup_df,
        class_map_vn=class_map_vn,
        class_map_en=class_map_en,
    )

    print("\n=== EDA AUDIT COMPLETE ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Object Detection EDA audit.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--workers", type=int, default=min(12, (os.cpu_count() or 4) * 2))
    parser.add_argument("--phash-threshold", type=int, default=6)
    args = parser.parse_args()
    run_eda(args.raw_dir, args.reports_dir, args.workers, args.phash_threshold)


if __name__ == "__main__":
    main()
