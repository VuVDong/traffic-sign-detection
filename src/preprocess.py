"""Deterministic Data-Centric AI Preprocessing Pipeline for Vietnam Traffic Sign Detection.

Reads strictly READ-ONLY from `data/raw/` and builds a tight-cropped
YOLO dataset under `data/processed/`:
1. Clean 82-class metadata (`data/raw/classid.csv` -> `classes.csv` & `data.yaml`)
   - Fix Class 31 VN name (`Cấm xe máy rẻ phải` -> `Cấm xe máy rẽ trái`)
   - Fix spelling/typos (`hm/h` -> `km/h`, `Slown Down` -> `Slow Down`, `ngày lẽ` -> `ngày lẻ`,
     `rẻ trái` -> `rẽ trái`) and strip whitespace
2. Fix malformed YOLO label line (`train/labels/8380.txt` line 4: 6 tokens -> 5 tokens)
3. Exact MD5 deduplication + class-aware/conflict-safe box merge (89 exact MD5 pairs)
4. Tight Active-Area Crop for black-letterboxed images (`row/col mean > 5.0`) with strict
   safety margins around annotated boxes and coordinate re-projection
5. Filter small boxes (`min(w_px, h_px) < min_box_px`, default 6.0 px on
   cropped image), preserving original 0-box background images and dropping images that lose
   all boxes to tiny-box filtering (avoiding false-negative background scenes)
6. Grouped multilabel stratified split (`80/10/10`) using processed-image hashes:
   - Re-encode processed JPEG (`quality=95`) before hashing so hashes match exact written files
   - Deduplicate any post-crop exact MD5 collisions
   - Build connected components (Union-Find) across ALL pairs with Hamming distance <= 6 on
     processed-JPEG pHash and processed active-area pHash. This cannot prove scene independence.
   - Greedy rarest-class-first stratified group allocation + local-search refinement targeting
     80/10/10 image/box ratios, all 82 classes present in train/val/test, and minimal JS drift
7. Generate `calib_images.txt`: 400 diverse `train`-only image paths stratified across all
   82 classes and distinct scene clusters for INT8 PTQ calibration
8. Verify cross-split hash distances, bounds, tiny boxes and within-image conflicts, then write
   `split_manifest.csv` and `preprocess_audit.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm

SPLITS = ("train", "val", "test")
SPLIT_RANK = {"train": 0, "val": 1, "test": 2}
TARGET_FRACS = np.array([0.80, 0.10, 0.10], dtype=np.float64)
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class Box:
    class_id: int
    xc: float
    yc: float
    w: float
    h: float

    def to_xyxy(self) -> tuple[float, float, float, float]:
        return (
            self.xc - self.w / 2.0,
            self.yc - self.h / 2.0,
            self.xc + self.w / 2.0,
            self.yc + self.h / 2.0,
        )


@dataclass
class RawRecord:
    orig_split: str
    orig_stem: str
    img_path: Path
    lbl_path: Path
    orig_md5: str
    orig_w: int
    orig_h: int
    boxes: list[Box]
    malformed_fixes: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ProcessedRecord:
    stem: str
    orig_split: str
    orig_stem: str
    orig_md5: str
    proc_md5: str
    orig_w: int
    orig_h: int
    crop_x1: int
    crop_y1: int
    crop_x2: int
    crop_y2: int
    new_w: int
    new_h: int
    was_cropped: bool
    guard_expanded: bool
    boxes_before: int
    boxes_after: int
    was_orig_bg: bool
    proc_phash_u64: int
    proc_active_phash_u64: int
    brightness_mean: float
    boxes: list[Box]
    jpeg_bytes: bytes
    cluster_id: int = -1
    split: str = ""


# ---------------------------------------------------------------------------
# Helpers: Class Metadata Cleaning
# ---------------------------------------------------------------------------
def find_dataset_root(raw_dir: Path) -> Path:
    for cand in (raw_dir, raw_dir / "dataset"):
        if (cand / "train" / "images").is_dir():
            return cand
    raise FileNotFoundError(f"Could not find train/images under {raw_dir}")


def load_and_clean_classes(raw_dir: Path, dataset_root: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    csv_path = None
    for cand in (raw_dir / "classid.csv", dataset_root / "classid.csv", dataset_root.parent / "classid.csv"):
        if cand.exists():
            csv_path = cand
            break
    if csv_path is None:
        raise FileNotFoundError(f"Could not find classid.csv under {raw_dir}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["ID"] = df["ID"].astype(int)
    df = df.sort_values("ID").reset_index(drop=True)

    en_replacements = {
        "40hm/h": "40km/h",
        "50hm/h": "50km/h",
        "60hm/h": "60km/h",
        "70hm/h": "70km/h",
        "80hm/h": "80km/h",
        "Slown Down": "Slow Down",
    }
    vn_names = {
        9: "Nhiều chỗ ngoặt liên tiếp, chỗ ngoặt đầu tiên bên phải",
        15: "Hạn chế chiều cao",
        31: "Cấm xe máy rẽ trái",
        46: "Cảnh báo khu vực có trẻ em",
        47: "Cảnh báo người đi bộ cắt ngang",
        66: "Cấm đỗ xe vào ngày lẻ",
        70: "Bệnh viện",
        74: "Cấm ô tô rẽ trái",
        75: "Lên dốc nguy hiểm",
        77: "Đường không bằng phẳng",
        78: "Hết giới hạn tốc độ 50km/h",
    }

    changes: list[dict[str, Any]] = []
    clean_en: list[str] = []
    clean_vn: list[str] = []

    for row in df.itertuples(index=False):
        cid = int(row.ID)
        orig_en = str(getattr(row, "classes-en", "") if hasattr(row, "classes-en") else row[1])
        orig_vn = str(getattr(row, "classes-vn", "") if hasattr(row, "classes-vn") else row[2])

        new_en = orig_en.strip()
        for old, new in en_replacements.items():
            new_en = new_en.replace(old, new)

        new_vn = vn_names.get(cid, orig_vn.strip())

        if new_en != orig_en or new_vn != orig_vn:
            changes.append(
                {
                    "class_id": cid,
                    "orig_en": orig_en,
                    "clean_en": new_en,
                    "orig_vn": orig_vn,
                    "clean_vn": new_vn,
                }
            )
        clean_en.append(new_en)
        clean_vn.append(new_vn)

    out_df = pd.DataFrame(
        {
            "ID": df["ID"].astype(int),
            "classes-en": clean_en,
            "classes-vn": clean_vn,
            "raw_count": df["Count"].astype(int),
        }
    )

    assert len(out_df) == 82, f"Expected 82 classes, got {len(out_df)}"
    assert out_df["ID"].tolist() == list(range(82)), "Class IDs must be 0..81"
    assert out_df.loc[out_df["ID"] == 31, "classes-vn"].iloc[0] == "Cấm xe máy rẽ trái"
    assert out_df.loc[out_df["ID"] == 31, "classes-en"].iloc[0] == "No Moto Turn Left"
    assert not out_df["classes-en"].str.contains("hm/h|Slown Down", regex=True).any()
    assert not out_df["classes-vn"].str.contains("ngày lẽ|rẻ trái|rẻ phải", regex=True).any()
    return out_df, changes


# ---------------------------------------------------------------------------
# Helpers: Geometry, IoU, Label Parsing & Merging
# ---------------------------------------------------------------------------
def box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def clamp_and_quantize_box(
    cid: int, x1_norm: float, y1_norm: float, x2_norm: float, y2_norm: float, decimals: int = 6
) -> Box | None:
    """Clamp normalized xyxy strictly to [0, 1] and round so serialized xc±w/2 never exceeds [0, 1]."""
    x1 = max(0.0, min(1.0, x1_norm))
    y1 = max(0.0, min(1.0, y1_norm))
    x2 = max(0.0, min(1.0, x2_norm))
    y2 = max(0.0, min(1.0, y2_norm))
    if x2 <= x1 or y2 <= y1:
        return None

    scale = 10**decimals
    # Round corners inward (ceil x1/y1? standard round then nudge inward if needed)
    xc = round((x1 + x2) / 2.0, decimals)
    yc = round((y1 + y2) / 2.0, decimals)
    w = round(x2 - x1, decimals)
    h = round(y2 - y1, decimals)

    # Guarantee strictly w > 0, h > 0, and x1>=0, y1>=0, x2<=1, y2<=1 after decimal rounding
    step = 1.0 / scale
    if w <= 0.0 or h <= 0.0:
        return None
    while xc - w / 2.0 < 0.0:
        if xc + w / 2.0 + step <= 1.0:
            xc = round(xc + step, decimals)
        else:
            w = round(w - step, decimals)
    while xc + w / 2.0 > 1.0:
        if xc - w / 2.0 - step >= 0.0:
            xc = round(xc - step, decimals)
        else:
            w = round(w - step, decimals)
    while yc - h / 2.0 < 0.0:
        if yc + h / 2.0 + step <= 1.0:
            yc = round(yc + step, decimals)
        else:
            h = round(h - step, decimals)
    while yc + h / 2.0 > 1.0:
        if yc - h / 2.0 - step >= 0.0:
            yc = round(yc - step, decimals)
        else:
            h = round(h - step, decimals)

    if w <= 0.0 or h <= 0.0:
        return None
    return Box(class_id=cid, xc=xc, yc=yc, w=w, h=h)


def parse_yolo_label_file(
    lbl_path: Path, split: str, stem: str, valid_class_ids: set[int]
) -> tuple[list[Box], list[dict[str, Any]]]:
    boxes: list[Box] = []
    fixes: list[dict[str, Any]] = []
    text = lbl_path.read_text(encoding="utf-8-sig")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) == 6 and (split, stem, line_no) == ("train", "8380", 4) and parts[:2] == ["12", "0"]:
            # Known malformed line fix (e.g. train/labels/8380.txt line 4):
            # "12 0 0.63125 0.53984375 0.025 0.0455078125" -> drop stray "0"
            cand = [parts[0]] + parts[2:]
            cid = int(float(cand[0]))
            xc, yc, bw, bh = map(float, cand[1:])
            if cid in valid_class_ids and all(0.0 <= v <= 1.0 for v in (xc, yc, bw, bh)) and bw > 0 and bh > 0:
                fixes.append(
                    {
                        "split": split,
                        "stem": stem,
                        "label_path": str(lbl_path),
                        "line_no": line_no,
                        "original_line": line,
                        "fixed_line": " ".join(cand),
                        "reason": "removed_stray_zero_token_after_class_id",
                    }
                )
                parts = cand
            else:
                raise ValueError(f"Unrecoverable 6-token label in {lbl_path}:{line_no}: {line}")
        elif len(parts) != 5:
            raise ValueError(f"Unexpected token count ({len(parts)}) in {lbl_path}:{line_no}: {line}")

        cid_f = float(parts[0])
        if not cid_f.is_integer():
            raise ValueError(f"Non-integer class_id in {lbl_path}:{line_no}: {line}")
        cid = int(cid_f)
        if cid not in valid_class_ids:
            raise ValueError(f"Invalid class_id {cid} in {lbl_path}:{line_no}")
        xc, yc, bw, bh = map(float, parts[1:])
        if not all(0 <= v <= 1 for v in (xc, yc, bw, bh)) or bw <= 0 or bh <= 0:
            raise ValueError(f"Invalid box dimensions in {lbl_path}:{line_no}: {line}")

        x1 = max(0.0, min(1.0, xc - bw / 2.0))
        y1 = max(0.0, min(1.0, yc - bh / 2.0))
        x2 = max(0.0, min(1.0, xc + bw / 2.0))
        y2 = max(0.0, min(1.0, yc + bh / 2.0))
        boxes.append(
            Box(
                class_id=cid,
                xc=(x1 + x2) / 2.0,
                yc=(y1 + y2) / 2.0,
                w=x2 - x1,
                h=y2 - y1,
            )
        )
    return boxes, fixes


def dedup_within_image_boxes(boxes: list[Box], iou_thresh: float = 0.85) -> tuple[list[Box], int]:
    """Ensure zero duplicate/conflicting within-image boxes with IoU >= iou_thresh."""
    kept: list[Box] = []
    removed = 0
    for b in boxes:
        b_xy = b.to_xyxy()
        is_dup = any(box_iou_xyxy(b_xy, k.to_xyxy()) >= iou_thresh for k in kept)
        if is_dup:
            removed += 1
        else:
            kept.append(b)
    return kept, removed


def merge_duplicate_group_boxes(
    copies: list[RawRecord],
    same_cls_iou: float = 0.65,
    diff_cls_iou: float = 0.80,
) -> tuple[RawRecord, list[Box], dict[str, Any]]:
    """Select canonical copy (most boxes, deterministic tie-break) and merge non-overlapping boxes."""
    def sort_key(r: RawRecord) -> tuple[int, int, int, str]:
        is_num = 0 if r.orig_stem.isdigit() else 1
        num_val = int(r.orig_stem) if r.orig_stem.isdigit() else 0
        return (-len(r.boxes), SPLIT_RANK[r.orig_split], is_num, f"{num_val:010d}_{r.orig_stem}")

    ordered = sorted(copies, key=sort_key)
    canonical = ordered[0]
    merged: list[Box] = list(canonical.boxes)

    boxes_added_from_secondary = 0
    same_cls_skipped = 0
    diff_cls_conflicts_resolved = 0

    for sec in ordered[1:]:
        for b in sec.boxes:
            b_xy = b.to_xyxy()
            best_same = 0.0
            best_diff = 0.0
            for k in merged:
                iou = box_iou_xyxy(b_xy, k.to_xyxy())
                if k.class_id == b.class_id:
                    best_same = max(best_same, iou)
                else:
                    best_diff = max(best_diff, iou)

            if best_same >= same_cls_iou:
                same_cls_skipped += 1
            elif best_diff >= diff_cls_iou:
                diff_cls_conflicts_resolved += 1
            else:
                merged.append(b)
                boxes_added_from_secondary += 1

    merged, within_removed = dedup_within_image_boxes(merged, iou_thresh=0.85)
    meta = {
        "md5": canonical.orig_md5,
        "copies": [f"{r.orig_split}/{r.orig_stem}({len(r.boxes)})" for r in ordered],
        "canonical": f"{canonical.orig_split}/{canonical.orig_stem}",
        "canonical_boxes": len(canonical.boxes),
        "merged_boxes": len(merged),
        "added_from_secondary": boxes_added_from_secondary,
        "same_cls_merged_skipped": same_cls_skipped,
        "diff_cls_conflicts_resolved": diff_cls_conflicts_resolved,
        "within_image_conflicts_removed": within_removed,
    }
    return canonical, merged, meta


# ---------------------------------------------------------------------------
# Helpers: Active-Area Tight Crop & pHash
# ---------------------------------------------------------------------------
def compute_active_bbox(gray: np.ndarray, threshold: float = 5.0) -> tuple[int, int, int, int]:
    """Return [x1, y1, x2, y2] of rows/cols where mean grayscale > threshold."""
    h, w = gray.shape
    row_mean = gray.mean(axis=1)
    col_mean = gray.mean(axis=0)
    active_rows = np.where(row_mean > threshold)[0]
    active_cols = np.where(col_mean > threshold)[0]
    if len(active_rows) == 0 or len(active_cols) == 0:
        return 0, 0, w, h
    y1, y2 = int(active_rows[0]), int(active_rows[-1]) + 1
    x1, x2 = int(active_cols[0]), int(active_cols[-1]) + 1
    return x1, y1, x2, y2


def phash_u64_from_pil(img_rgb: Image.Image) -> int:
    return int(str(imagehash.phash(img_rgb, hash_size=8)), 16)


def inspect_raw_item(task: tuple[str, Path, Path, set[int]]) -> RawRecord:
    split, img_path, lbl_path, valid_cids = task
    raw_bytes = img_path.read_bytes()
    md5 = hashlib.md5(raw_bytes).hexdigest()
    with Image.open(BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
    boxes, fixes = parse_yolo_label_file(lbl_path, split, img_path.stem, valid_cids)
    return RawRecord(
        orig_split=split,
        orig_stem=img_path.stem,
        img_path=img_path,
        lbl_path=lbl_path,
        orig_md5=md5,
        orig_w=w,
        orig_h=h,
        boxes=boxes,
        malformed_fixes=fixes,
    )


def crop_and_filter_item(
    task: tuple[str, RawRecord, list[Box], float, int]
) -> tuple[ProcessedRecord | None, list[dict[str, Any]], dict[str, Any] | None]:
    """Apply tight active-area crop, safety guard, coord recompute, tiny-box filter, and JPEG encode."""
    out_stem, rec, boxes_in, min_box_px, jpeg_quality = task
    was_orig_bg = len(boxes_in) == 0
    boxes_before = len(boxes_in)

    with Image.open(rec.img_path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)

    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    x1, y1, x2, y2 = compute_active_bbox(gray, threshold=5.0)

    border_tb = y1 + (h - y2)
    border_lr = x1 + (w - x2)
    should_crop = (border_tb >= 8 or border_lr >= 8) and (x2 - x1) >= 64 and (y2 - y1) >= 64
    guard_expanded = False

    if should_crop:
        # Safety guard: expand crop to strictly contain every GT box (+2 px margin clipped to bounds)
        gx1, gy1, gx2, gy2 = x1, y1, x2, y2
        for b in boxes_in:
            bx1_norm, by1_norm, bx2_norm, by2_norm = b.to_xyxy()
            bx1_px = max(0, int(math.floor(bx1_norm * w)) - 2)
            by1_px = max(0, int(math.floor(by1_norm * h)) - 2)
            bx2_px = min(w, int(math.ceil(bx2_norm * w)) + 2)
            by2_px = min(h, int(math.ceil(by2_norm * h)) + 2)
            gx1 = min(gx1, bx1_px)
            gy1 = min(gy1, by1_px)
            gx2 = max(gx2, bx2_px)
            gy2 = max(gy2, by2_px)

        if (gx1, gy1, gx2, gy2) != (x1, y1, x2, y2):
            guard_expanded = True
        x1, y1, x2, y2 = gx1, gy1, gx2, gy2
        border_tb = y1 + (h - y2)
        border_lr = x1 + (w - x2)
        should_crop = (border_tb >= 8 or border_lr >= 8) and (x2 - x1) >= 64 and (y2 - y1) >= 64

    if not should_crop:
        x1, y1, x2, y2 = 0, 0, w, h

    new_w = x2 - x1
    new_h = y2 - y1

    # Re-project boxes to cropped image and filter unlearnable tiny boxes (< min_box_px)
    kept_boxes: list[Box] = []
    filtered_tiny_logs: list[dict[str, Any]] = []

    for b in boxes_in:
        bx1_n, by1_n, bx2_n, by2_n = b.to_xyxy()
        nx1_px = max(0.0, min(float(new_w), bx1_n * w - x1))
        ny1_px = max(0.0, min(float(new_h), by1_n * h - y1))
        nx2_px = max(0.0, min(float(new_w), bx2_n * w - x1))
        ny2_px = max(0.0, min(float(new_h), by2_n * h - y1))

        quant = clamp_and_quantize_box(
            b.class_id,
            nx1_px / new_w,
            ny1_px / new_h,
            nx2_px / new_w,
            ny2_px / new_h,
            decimals=6,
        )
        if quant is None:
            filtered_tiny_logs.append(
                {
                    "stem": out_stem,
                    "orig_split": rec.orig_split,
                    "orig_stem": rec.orig_stem,
                    "class_id": b.class_id,
                    "w_px": float(nx2_px - nx1_px),
                    "h_px": float(ny2_px - ny1_px),
                    "reason": "degenerate_after_crop",
                }
            )
            continue

        # Check post-rounding pixel dimensions so serialized labels strictly satisfy >= min_box_px
        w_px_ser = quant.w * new_w
        h_px_ser = quant.h * new_h
        if min(w_px_ser, h_px_ser) < min_box_px:
            filtered_tiny_logs.append(
                {
                    "stem": out_stem,
                    "orig_split": rec.orig_split,
                    "orig_stem": rec.orig_stem,
                    "class_id": b.class_id,
                    "w_px": round(w_px_ser, 3),
                    "h_px": round(h_px_ser, 3),
                    "reason": f"min_side_lt_{min_box_px}px",
                }
            )
            continue

        kept_boxes.append(quant)

    # Final within-image duplicate/conflict safety pass
    kept_boxes, _ = dedup_within_image_boxes(kept_boxes, iou_thresh=0.85)

    # Drop images that originally had labels but lost ALL boxes to tiny-box filtering
    if (not was_orig_bg) and len(kept_boxes) == 0:
        dropped_info = {
            "stem": out_stem,
            "orig_split": rec.orig_split,
            "orig_stem": rec.orig_stem,
            "boxes_before": boxes_before,
            "reason": "all_boxes_filtered_as_tiny",
        }
        return None, filtered_tiny_logs, dropped_info

    # Crop and re-encode JPEG quality=95 in memory so hashes/MD5 match exact written bytes
    proc_pil = rgb.crop((x1, y1, x2, y2)) if should_crop else rgb
    buf = BytesIO()
    proc_pil.save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
    jpeg_bytes = buf.getvalue()
    proc_md5 = hashlib.md5(jpeg_bytes).hexdigest()

    # Decode exact written JPEG bytes to compute processed pHash & processed active-area pHash
    with Image.open(BytesIO(jpeg_bytes)) as reloaded:
        reloaded_rgb = reloaded.convert("RGB")
        proc_phash = phash_u64_from_pil(reloaded_rgb)
        rel_arr = np.asarray(reloaded_rgb, dtype=np.uint8)
        rel_gray = cv2.cvtColor(rel_arr, cv2.COLOR_RGB2GRAY)
        brightness_mean = float(rel_gray.mean())
        ax1, ay1, ax2, ay2 = compute_active_bbox(rel_gray, threshold=5.0)
        if (ax2 - ax1) >= 16 and (ay2 - ay1) >= 16 and (ax1 > 0 or ay1 > 0 or ax2 < new_w or ay2 < new_h):
            active_pil = reloaded_rgb.crop((ax1, ay1, ax2, ay2))
            proc_active_phash = phash_u64_from_pil(active_pil)
        else:
            proc_active_phash = proc_phash

    proc_rec = ProcessedRecord(
        stem=out_stem,
        orig_split=rec.orig_split,
        orig_stem=rec.orig_stem,
        orig_md5=rec.orig_md5,
        proc_md5=proc_md5,
        orig_w=w,
        orig_h=h,
        crop_x1=x1,
        crop_y1=y1,
        crop_x2=x2,
        crop_y2=y2,
        new_w=new_w,
        new_h=new_h,
        was_cropped=should_crop,
        guard_expanded=guard_expanded,
        boxes_before=boxes_before,
        boxes_after=len(kept_boxes),
        was_orig_bg=was_orig_bg,
        proc_phash_u64=proc_phash,
        proc_active_phash_u64=proc_active_phash,
        brightness_mean=brightness_mean,
        boxes=kept_boxes,
        jpeg_bytes=jpeg_bytes,
    )
    return proc_rec, filtered_tiny_logs, None


# ---------------------------------------------------------------------------
# Connected components from processed-image hashes
# ---------------------------------------------------------------------------
class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


def find_phash_pairs(hashes_u64: np.ndarray, max_hamming: int, chunk_size: int = 512) -> list[tuple[int, int]]:
    n = len(hashes_u64)
    pairs: list[tuple[int, int]] = []
    for i in range(0, n, chunk_size):
        i_end = min(i + chunk_size, n)
        h_chunk = hashes_u64[i:i_end, None]
        xor = np.bitwise_xor(h_chunk, hashes_u64[None, i:])
        dist = np.zeros(xor.shape, dtype=np.uint8)
        for shift in range(0, 64, 8):
            dist += POPCOUNT_LUT[(xor >> np.uint64(shift)) & np.uint64(0xFF)]
        rr, cc = np.where(dist <= max_hamming)
        for r, c in zip(rr, cc):
            a = i + int(r)
            b = i + int(c)
            if b > a:
                pairs.append((a, b))
    return pairs


def build_scene_clusters(
    records: list[ProcessedRecord], phash_threshold: int
) -> tuple[list[list[int]], dict[str, int]]:
    """Build connected components on processed-image pHash & active-area pHash (<= phash_threshold).

    Note: We intentionally cluster on post-crop processed pHash (raw + active-area) rather than
    pre-crop raw pHash, because 4-sided black letterbox borders in raw 640x640 frames cause 800+
    unrelated 480x360 scenes across 40 classes to chain into a single false-positive component.
    """
    n = len(records)
    uf = UnionFind(n)

    proc_h = np.array([r.proc_phash_u64 for r in records], dtype=np.uint64)
    act_h = np.array([r.proc_active_phash_u64 for r in records], dtype=np.uint64)

    edge_counts: dict[str, int] = {}
    for name, arr in (
        ("proc_phash_pairs", proc_h),
        ("proc_active_phash_pairs", act_h),
    ):
        pairs = find_phash_pairs(arr, max_hamming=phash_threshold)
        edge_counts[name] = len(pairs)
        for a, b in pairs:
            uf.union(a, b)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_map[uf.find(idx)].append(idx)

    # Deterministic ordering of clusters: largest first, tie-break by smallest member index
    clusters = sorted(comp_map.values(), key=lambda members: (-len(members), members[0]))
    for cid, members in enumerate(clusters):
        for idx in members:
            records[idx].cluster_id = cid
    return clusters, edge_counts


# ---------------------------------------------------------------------------
# Scene-Grouped Multilabel Stratified Split (80 / 10 / 10)
# ---------------------------------------------------------------------------
def stratified_group_split(
    records: list[ProcessedRecord],
    clusters: list[list[int]],
    num_classes: int = 82,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Assign entire scene clusters to train(0) / val(1) / test(2) targeting 80/10/10."""
    n_clusters = len(clusters)
    n_total_imgs = len(records)

    c_imgs = np.zeros(n_clusters, dtype=np.int64)
    c_bg = np.zeros(n_clusters, dtype=np.int64)
    c_cls = np.zeros((n_clusters, num_classes), dtype=np.int64)

    for g, members in enumerate(clusters):
        c_imgs[g] = len(members)
        for idx in members:
            rec = records[idx]
            if rec.boxes_after == 0:
                c_bg[g] += 1
            for b in rec.boxes:
                c_cls[g, b.class_id] += 1

    tot_cls = c_cls.sum(axis=0).astype(np.float64)
    tot_bg = float(c_bg.sum())
    target_imgs = TARGET_FRACS * n_total_imgs
    target_bg = TARGET_FRACS * tot_bg
    target_cls = np.outer(TARGET_FRACS, tot_cls)  # (3, 82)

    assign = np.full(n_clusters, -1, dtype=np.int64)
    split_imgs = np.zeros(3, dtype=np.float64)
    split_bg = np.zeros(3, dtype=np.float64)
    split_cls = np.zeros((3, num_classes), dtype=np.float64)

    def place(g: int, s: int) -> None:
        assign[g] = s
        split_imgs[s] += c_imgs[g]
        split_bg[s] += c_bg[g]
        split_cls[s] += c_cls[g]

    # Step 1: Any giant cluster (> 11% of total images) goes straight to train
    for g in range(n_clusters):
        if c_imgs[g] > 0.11 * n_total_imgs:
            place(g, 0)

    # Step 2: Guarantee coverage of all 82 classes across train, val, and test (rarest-cluster-count first)
    cls_cluster_lists = [np.where(c_cls[:, k] > 0)[0].tolist() for k in range(num_classes)]
    cls_order = sorted(range(num_classes), key=lambda k: (len(cls_cluster_lists[k]), tot_cls[k], k))

    for k in cls_order:
        # Ensure train(0), val(1), test(2) each have >= 1 box of class k
        # Reserve largest available cluster for train if train has 0, and smaller suitable ones for val/test
        for s in (1, 2, 0):
            if split_cls[s, k] > 0:
                continue
            cands = [g for g in cls_cluster_lists[k] if assign[g] == -1]
            if not cands:
                continue
            if s in (1, 2):
                # Avoid consuming the very last unassigned cluster if train still needs it
                if split_cls[0, k] == 0 and len(cands) == 1:
                    continue
                # Prefer clusters that fit comfortably in val/test and match class k's ~10% share
                def cand_score_vt(g: int) -> tuple[float, int]:
                    img_overshoot = max(0.0, (split_imgs[s] + c_imgs[g]) - target_imgs[s] * 1.05) / target_imgs[s]
                    cls_ratio = (split_cls[s, k] + c_cls[g, k]) / max(1.0, target_cls[s, k])
                    # Bonus if cluster also covers other currently-zero classes in split s
                    zero_bonus = float(((split_cls[s] == 0) & (c_cls[g] > 0)).sum())
                    return (
                        img_overshoot * 25.0 + abs(cls_ratio - 1.0) * 1.5 + (c_imgs[g] / target_imgs[s]) * 2.0 - zero_bonus * 0.8,
                        g,
                    )

                best_g = min(cands, key=cand_score_vt)
                place(best_g, s)
            else:
                best_g = max(cands, key=lambda g: (c_cls[g, k], c_imgs[g]))
                place(best_g, 0)

    # Step 3: Greedy multilabel allocation for all remaining clusters
    # Order remaining clusters by rarest class present (so rare-class clusters get placed carefully), then larger clusters
    rem = [g for g in range(n_clusters) if assign[g] == -1]

    def rem_key(g: int) -> tuple[float, int, int, int]:
        present = np.where(c_cls[g] > 0)[0]
        rarest = float(tot_cls[present].min()) if len(present) > 0 else 1e9
        return (rarest, -int(c_cls[g].sum()), -int(c_imgs[g]), g)

    rem.sort(key=rem_key)

    # Precompute inverse-sqrt class weights so rare classes matter strongly
    cls_weights = 1.0 / np.sqrt(np.maximum(1.0, tot_cls))
    cls_weights = cls_weights / cls_weights.mean()

    def greedy_delta_cost(g: int, s: int) -> float:
        # Change in squared normalized class error for split s
        t_c = np.maximum(1.0, target_cls[s])
        before_c = ((split_cls[s] - target_cls[s]) / t_c) ** 2
        after_c = ((split_cls[s] + c_cls[g] - target_cls[s]) / t_c) ** 2
        delta_c = float(np.sum(cls_weights * (after_c - before_c)))

        # Change in squared normalized image count error
        before_i = ((split_imgs[s] - target_imgs[s]) / target_imgs[s]) ** 2
        after_i = ((split_imgs[s] + c_imgs[g] - target_imgs[s]) / target_imgs[s]) ** 2
        delta_i = 45.0 * (after_i - before_i)

        # Background image balance
        if tot_bg > 0 and c_bg[g] > 0:
            t_b = max(1.0, target_bg[s])
            delta_b = 3.0 * (((split_bg[s] + c_bg[g] - target_bg[s]) / t_b) ** 2 - ((split_bg[s] - target_bg[s]) / t_b) ** 2)
        else:
            delta_b = 0.0

        # Extra bonus for lifting val/test classes that currently have < 3 boxes
        lt3_bonus = 0.0
        if s in (1, 2):
            need = (split_cls[s] < 3) & (c_cls[g] > 0)
            lt3_bonus = -1.5 * float(need.sum())

        return delta_c + delta_i + delta_b + lt3_bonus

    for g in rem:
        best_s = min((0, 1, 2), key=lambda s: greedy_delta_cost(g, s))
        place(g, best_s)

    # Step 4: Deterministic local search (moves & swaps) to minimize JS divergence, ratio error, and boost min val/test class counts
    def global_objective(s_imgs: np.ndarray, s_bg: np.ndarray, s_cls: np.ndarray) -> float:
        # Strict hard penalty if any class has 0 boxes in any split
        zeros = int((s_cls == 0).sum())
        if zeros > 0:
            return 1e6 * zeros

        img_err = float(np.sum(((s_imgs / n_total_imgs) - TARGET_FRACS) ** 2))
        box_totals = s_cls.sum(axis=1)
        box_fracs = box_totals / max(1.0, box_totals.sum())
        box_err = float(np.sum((box_fracs - TARGET_FRACS) ** 2))

        # Per-class ratio deviation
        cls_fracs = s_cls / np.maximum(1.0, tot_cls[None, :])
        cls_err = float(np.mean(cls_weights[None, :] * ((cls_fracs - TARGET_FRACS[:, None]) ** 2)))

        # JS divergence across splits
        js_tv = float(jensenshannon(s_cls[0], s_cls[1]))
        js_tt = float(jensenshannon(s_cls[0], s_cls[2]))
        js_vt = float(jensenshannon(s_cls[1], s_cls[2]))
        js_sum = js_tv + js_tt + 0.5 * js_vt

        # Soft penalty for classes with < 3 boxes in val or test (when tot_cls >= 25)
        lt3_pen = 0.0
        for s in (1, 2):
            deficit = np.maximum(0.0, np.minimum(3.0, tot_cls * 0.1) - s_cls[s])
            lt3_pen += float(np.sum(deficit**2))

        bg_err = float(np.sum(((s_bg / max(1.0, tot_bg)) - TARGET_FRACS) ** 2)) if tot_bg > 0 else 0.0

        return (
            250.0 * img_err
            + 80.0 * box_err
            + 35.0 * cls_err
            + 5.0 * js_sum
            + 0.40 * lt3_pen
            + 2.0 * bg_err
        )

    rng = np.random.default_rng(seed)
    cur_obj = global_objective(split_imgs, split_bg, split_cls)
    movable = [g for g in range(n_clusters) if c_imgs[g] <= 0.05 * n_total_imgs]

    improved_moves = 0
    improved_swaps = 0

    for _ in range(4):
        # Single-cluster moves
        order = rng.permutation(movable)
        for g in order:
            s_from = int(assign[g])
            best_s = s_from
            best_obj = cur_obj
            for s_to in (0, 1, 2):
                if s_to == s_from:
                    continue
                # Quick check: would removing g from s_from zero out any class?
                if np.any((split_cls[s_from] - c_cls[g]) <= 0):
                    continue
                split_imgs[s_from] -= c_imgs[g]
                split_imgs[s_to] += c_imgs[g]
                split_bg[s_from] -= c_bg[g]
                split_bg[s_to] += c_bg[g]
                split_cls[s_from] -= c_cls[g]
                split_cls[s_to] += c_cls[g]

                cand_obj = global_objective(split_imgs, split_bg, split_cls)

                split_imgs[s_from] += c_imgs[g]
                split_imgs[s_to] -= c_imgs[g]
                split_bg[s_from] += c_bg[g]
                split_bg[s_to] -= c_bg[g]
                split_cls[s_from] += c_cls[g]
                split_cls[s_to] -= c_cls[g]

                if cand_obj < best_obj - 1e-7:
                    best_obj = cand_obj
                    best_s = s_to

            if best_s != s_from:
                split_imgs[s_from] -= c_imgs[g]
                split_imgs[best_s] += c_imgs[g]
                split_bg[s_from] -= c_bg[g]
                split_bg[best_s] += c_bg[g]
                split_cls[s_from] -= c_cls[g]
                split_cls[best_s] += c_cls[g]
                assign[g] = best_s
                cur_obj = best_obj
                improved_moves += 1

        # Pairwise swaps between splits (focus on val/test balancing against train and each other)
        by_split = {s: [g for g in movable if assign[g] == s] for s in (0, 1, 2)}
        for _swap_iter in range(5000):
            s1, s2 = (1, 0) if rng.random() < 0.4 else ((2, 0) if rng.random() < 0.7 else (1, 2))
            if not by_split[s1] or not by_split[s2]:
                continue
            i1 = int(rng.integers(len(by_split[s1])))
            i2 = int(rng.integers(len(by_split[s2])))
            g1 = by_split[s1][i1]
            g2 = by_split[s2][i2]
            if np.any((split_cls[s1] - c_cls[g1] + c_cls[g2]) <= 0):
                continue
            if np.any((split_cls[s2] - c_cls[g2] + c_cls[g1]) <= 0):
                continue

            split_imgs[s1] += c_imgs[g2] - c_imgs[g1]
            split_imgs[s2] += c_imgs[g1] - c_imgs[g2]
            split_bg[s1] += c_bg[g2] - c_bg[g1]
            split_bg[s2] += c_bg[g1] - c_bg[g2]
            split_cls[s1] += c_cls[g2] - c_cls[g1]
            split_cls[s2] += c_cls[g1] - c_cls[g2]

            cand_obj = global_objective(split_imgs, split_bg, split_cls)
            if cand_obj < cur_obj - 1e-7:
                assign[g1] = s2
                assign[g2] = s1
                by_split[s1][i1] = g2
                by_split[s2][i2] = g1
                cur_obj = cand_obj
                improved_swaps += 1
            else:
                split_imgs[s1] -= c_imgs[g2] - c_imgs[g1]
                split_imgs[s2] -= c_imgs[g1] - c_imgs[g2]
                split_bg[s1] -= c_bg[g2] - c_bg[g1]
                split_bg[s2] -= c_bg[g1] - c_bg[g2]
                split_cls[s1] -= c_cls[g2] - c_cls[g1]
                split_cls[s2] -= c_cls[g1] - c_cls[g2]

    # Write split back to records
    for g, members in enumerate(clusters):
        sp_name = SPLITS[int(assign[g])]
        for idx in members:
            records[idx].split = sp_name

    js_tv = float(jensenshannon(split_cls[0], split_cls[1]))
    js_tt = float(jensenshannon(split_cls[0], split_cls[2]))
    js_vt = float(jensenshannon(split_cls[1], split_cls[2]))
    info = {
        "final_objective": round(cur_obj, 6),
        "refinement_moves": improved_moves,
        "refinement_swaps": improved_swaps,
        "js_divergence_train_val": js_tv,
        "js_divergence_train_test": js_tt,
        "js_divergence_val_test": js_vt,
        "min_class_boxes_train": int(split_cls[0].min()),
        "min_class_boxes_val": int(split_cls[1].min()),
        "min_class_boxes_test": int(split_cls[2].min()),
        "classes_zero_in_train": np.where(split_cls[0] == 0)[0].tolist(),
        "classes_zero_in_val": np.where(split_cls[1] == 0)[0].tolist(),
        "classes_zero_in_test": np.where(split_cls[2] == 0)[0].tolist(),
    }
    return assign, info


# ---------------------------------------------------------------------------
# Calibration Set Selection (400 diverse train-only images)
# ---------------------------------------------------------------------------
def select_calibration_images(
    records: list[ProcessedRecord], calib_count: int = 400, num_classes: int = 82, seed: int = 42
) -> tuple[list[str], dict[str, Any]]:
    train_recs = [r for r in records if r.split == "train"]
    rng = np.random.default_rng(seed)

    cls_to_recs: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(train_recs):
        for cid in sorted({b.class_id for b in r.boxes}):
            cls_to_recs[cid].append(i)

    selected_idx: list[int] = []
    selected_set: set[int] = set()
    used_clusters: set[int] = set()
    covered_cls: Counter[int] = Counter()

    def add_idx(i: int) -> None:
        selected_idx.append(i)
        selected_set.add(i)
        used_clusters.add(train_recs[i].cluster_id)
        for b in train_recs[i].boxes:
            covered_cls[b.class_id] += 1

    # Round 1: Guarantee every single one of the 82 classes is covered (rarest first, distinct clusters preferred)
    cls_order = sorted(range(num_classes), key=lambda c: (len(cls_to_recs[c]), c))
    for cid in cls_order:
        if covered_cls[cid] > 0:
            continue
        cands = [i for i in cls_to_recs[cid] if i not in selected_set]
        if not cands:
            raise RuntimeError(f"Class {cid} has 0 images in train split; cannot cover in calib_images.txt")
        fresh = [i for i in cands if train_recs[i].cluster_id not in used_clusters]
        pool = fresh if fresh else cands
        # Prefer images covering more uncovered classes and good visual richness
        best = max(
            pool,
            key=lambda i: (
                sum(1 for b in train_recs[i].boxes if covered_cls[b.class_id] == 0),
                train_recs[i].boxes_after,
                -train_recs[i].cluster_id,
            ),
        )
        add_idx(best)

    # Round 2: Add diverse dark/night images (~10) and background images (~2) from distinct clusters
    dark_cands = [
        i
        for i, r in enumerate(train_recs)
        if i not in selected_set and r.brightness_mean < 65.0 and r.boxes_after > 0
    ]
    dark_cands.sort(key=lambda i: (train_recs[i].brightness_mean, train_recs[i].stem))
    dark_added = 0
    for i in dark_cands:
        if len(selected_idx) >= calib_count or dark_added >= 10:
            break
        if train_recs[i].cluster_id not in used_clusters:
            add_idx(i)
            dark_added += 1

    bg_cands = [i for i, r in enumerate(train_recs) if i not in selected_set and r.boxes_after == 0]
    bg_added = 0
    for i in bg_cands:
        if len(selected_idx) >= calib_count or bg_added >= 2:
            break
        if train_recs[i].cluster_id not in used_clusters:
            add_idx(i)
            bg_added += 1

    # Round 3: Fill up to calib_count prioritizing least-covered classes & unused scene clusters
    while len(selected_idx) < min(calib_count, len(train_recs)):
        # Pick class with fewest selected instances that still has unused-cluster candidates
        ordered_cls = sorted(range(num_classes), key=lambda c: (covered_cls[c], len(cls_to_recs[c]), c))
        picked = False
        for cid in ordered_cls:
            fresh = [
                i
                for i in cls_to_recs[cid]
                if i not in selected_set and train_recs[i].cluster_id not in used_clusters
            ]
            if fresh:
                # Deterministic pseudo-random choice among top candidates for scene diversity
                chosen = fresh[int(rng.integers(len(fresh)))]
                add_idx(chosen)
                picked = True
                break
        if not picked:
            # Fallback if all clusters exhausted: pick any remaining train image
            rem = [i for i in range(len(train_recs)) if i not in selected_set]
            if not rem:
                break
            add_idx(rem[int(rng.integers(len(rem)))])

    rel_paths = sorted(f"train/images/{train_recs[i].stem}.jpg" for i in selected_idx)
    stats = {
        "count": len(rel_paths),
        "unique_clusters": len(used_clusters),
        "classes_covered": len([c for c in range(num_classes) if covered_cls[c] > 0]),
        "min_boxes_per_class_in_calib": int(min(covered_cls[c] for c in range(num_classes))),
        "dark_images_lt_65": int(sum(1 for i in selected_idx if train_recs[i].brightness_mean < 65.0)),
        "background_images": int(sum(1 for i in selected_idx if train_recs[i].boxes_after == 0)),
    }
    return rel_paths, stats


# ---------------------------------------------------------------------------
# Internal self-verification of hashes and label integrity
# ---------------------------------------------------------------------------
def self_verify_processed(
    records: list[ProcessedRecord], phash_threshold: int, min_box_px: float
) -> dict[str, Any]:
    n = len(records)
    md5s = [r.proc_md5 for r in records]
    unique_md5 = len(set(md5s))
    assert unique_md5 == n, f"Post-crop MD5 duplicate detected: {n - unique_md5}"

    splits_arr = np.array([r.split for r in records])
    cross_leak: dict[str, int] = {}
    for name, hashes in (
        (f"proc_phash_cross_split_le{phash_threshold}", np.array([r.proc_phash_u64 for r in records], dtype=np.uint64)),
        (f"proc_active_phash_cross_split_le{phash_threshold}", np.array([r.proc_active_phash_u64 for r in records], dtype=np.uint64)),
    ):
        pairs = find_phash_pairs(hashes, max_hamming=phash_threshold)
        cross = sum(1 for a, b in pairs if splits_arr[a] != splits_arr[b])
        cross_leak[name] = cross
        assert cross == 0, f"Leakage check failed for {name}: {cross} cross-split pairs!"

    # Also verify all 82 classes are present in train, val, and test
    split_cls_sets: dict[str, set[int]] = {sp: set() for sp in SPLITS}
    for r in records:
        for b in r.boxes:
            split_cls_sets[r.split].add(b.class_id)
    for sp in SPLITS:
        assert len(split_cls_sets[sp]) == 82, f"Split '{sp}' missing classes: {set(range(82)) - split_cls_sets[sp]}"

    # Check every box strictly valid
    oob_cnt = 0
    tiny_cnt = 0
    conflict_cnt = 0
    for r in records:
        xyxys = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.to_xyxy()
            if x1 < 0.0 or y1 < 0.0 or x2 > 1.0 or y2 > 1.0 or b.w <= 0.0 or b.h <= 0.0:
                oob_cnt += 1
            if min(b.w * r.new_w, b.h * r.new_h) < min_box_px - 1e-6:
                tiny_cnt += 1
            xyxys.append((x1, y1, x2, y2))
        for i in range(len(xyxys)):
            for j in range(i + 1, len(xyxys)):
                if box_iou_xyxy(xyxys[i], xyxys[j]) >= 0.85:
                    conflict_cnt += 1

    assert oob_cnt == 0, f"OOB boxes found: {oob_cnt}"
    assert tiny_cnt == 0, f"Tiny boxes < {min_box_px}px found: {tiny_cnt}"
    assert conflict_cnt == 0, f"Within-image conflicting boxes (IoU>=0.85) found: {conflict_cnt}"

    return {
        "exact_md5_duplicates": n - unique_md5,
        **cross_leak,
        "oob_boxes": oob_cnt,
        "tiny_boxes_lt_threshold": tiny_cnt,
        "within_image_conflicts_ge_085": conflict_cnt,
        "all_checks_passed": True,
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def run_preprocess(
    raw_dir: Path,
    out_dir: Path,
    min_box_px: float,
    phash_threshold: int,
    calib_count: int,
    jpeg_quality: int,
    seed: int,
    workers: int,
) -> None:
    raw_dir, out_dir = raw_dir.resolve(), out_dir.resolve()
    project_raw = (Path(__file__).resolve().parents[1] / "data/raw").resolve()
    if out_dir.is_relative_to(project_raw) or out_dir.is_relative_to(raw_dir) or raw_dir.is_relative_to(out_dir):
        raise ValueError("Raw and processed directories must not overlap")
    if not 0 <= phash_threshold <= 64 or not math.isfinite(min_box_px) or min_box_px < 0:
        raise ValueError("Expected pHash distance in 0..64 and a finite, nonnegative box threshold")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise FileExistsError(f"Use a new or empty --out-dir to preserve existing files: {out_dir}")
    dataset_root = find_dataset_root(raw_dir)
    print(f"[1/7] Loading & cleaning 82-class metadata from {raw_dir} ...")
    class_df, class_changes = load_and_clean_classes(raw_dir, dataset_root)
    valid_cids = set(class_df["ID"].tolist())
    print(f"      Cleaned {len(class_changes)} class entries (incl. Class 31 -> 'Cấm xe máy rẽ trái').")

    # 2. Scan raw dataset strictly read-only
    print(f"[2/7] Scanning raw dataset ({dataset_root}) read-only ...")
    scan_tasks: list[tuple[str, Path, Path, set[int]]] = []
    for sp in SPLITS:
        img_dir = dataset_root / sp / "images"
        lbl_dir = dataset_root / sp / "labels"
        images = sorted(img_dir.glob("*.jpg"))
        if not images:
            raise FileNotFoundError(f"No JPEG images in {img_dir}")
        for img_p in images:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                raise FileNotFoundError(f"Missing label file: {lbl_p}")
            scan_tasks.append((sp, img_p, lbl_p, valid_cids))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        raw_records = list(
            tqdm(pool.map(inspect_raw_item, scan_tasks), total=len(scan_tasks), desc="Reading raw")
        )

    raw_total_images = len(raw_records)
    raw_total_boxes = sum(len(r.boxes) for r in raw_records)
    malformed_fixes = [f for r in raw_records for f in r.malformed_fixes]
    print(
        f"      Scanned {raw_total_images:,} images, {raw_total_boxes:,} boxes; "
        f"fixed {len(malformed_fixes)} malformed label line(s)."
    )

    # 3. Exact MD5 deduplication + label merge
    print("[3/7] Deduplicating exact MD5 copies & merging boxes ...")
    by_md5: dict[str, list[RawRecord]] = defaultdict(list)
    for r in raw_records:
        by_md5[r.orig_md5].append(r)

    dedup_items: list[tuple[RawRecord, list[Box]]] = []
    md5_merge_logs: list[dict[str, Any]] = []
    # Deterministic iteration over MD5 groups sorted by canonical (split_rank, stem)
    for md5_val in sorted(by_md5.keys()):
        grp = by_md5[md5_val]
        if len(grp) == 1:
            r0 = grp[0]
            clean_boxes, _ = dedup_within_image_boxes(r0.boxes, iou_thresh=0.85)
            dedup_items.append((r0, clean_boxes))
        else:
            canon, merged, meta = merge_duplicate_group_boxes(grp, same_cls_iou=0.65, diff_cls_iou=0.80)
            dedup_items.append((canon, merged))
            md5_merge_logs.append(meta)

    # Sort dedup_items deterministically and assign unique output stems
    dedup_items.sort(
        key=lambda item: (
            SPLIT_RANK[item[0].orig_split],
            0 if item[0].orig_stem.isdigit() else 1,
            int(item[0].orig_stem) if item[0].orig_stem.isdigit() else 0,
            item[0].orig_stem,
        )
    )

    stem_counts = Counter(item[0].orig_stem for item in dedup_items)
    crop_tasks: list[tuple[str, RawRecord, list[Box], float, int]] = []
    used_stems: set[str] = set()
    for rec, boxes in dedup_items:
        cand_stem = rec.orig_stem if stem_counts[rec.orig_stem] == 1 else f"{rec.orig_split}_{rec.orig_stem}"
        while cand_stem in used_stems:
            cand_stem = f"{cand_stem}_dup"
        used_stems.add(cand_stem)
        crop_tasks.append((cand_stem, rec, boxes, min_box_px, jpeg_quality))

    print(
        f"      Exact MD5 groups merged: {len(md5_merge_logs)} "
        f"({raw_total_images:,} -> {len(dedup_items):,} unique images; "
        f"+{sum(x['added_from_secondary'] for x in md5_merge_logs)} secondary boxes rescued, "
        f"{sum(x['diff_cls_conflicts_resolved'] for x in md5_merge_logs)} class conflict(s) resolved)."
    )

    # 4. Tight active-area crop + tiny-box filter + JPEG quality=95 encode
    print(f"[4/7] Applying Tight Active-Area Crop + filtering boxes < {min_box_px}px ...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        crop_results = list(
            tqdm(pool.map(crop_and_filter_item, crop_tasks), total=len(crop_tasks), desc="Cropping & filtering")
        )

    proc_records: list[ProcessedRecord] = []
    filtered_tiny_boxes: list[dict[str, Any]] = []
    dropped_empty_after_filter: list[dict[str, Any]] = []

    for rec_opt, tiny_logs, drop_opt in crop_results:
        filtered_tiny_boxes.extend(tiny_logs)
        if drop_opt is not None:
            dropped_empty_after_filter.append(drop_opt)
        if rec_opt is not None:
            proc_records.append(rec_opt)

    # Post-crop exact MD5 dedup guard (in case two differently-letterboxed images became identical after crop)
    post_md5_groups: dict[str, list[ProcessedRecord]] = defaultdict(list)
    for r in proc_records:
        post_md5_groups[r.proc_md5].append(r)

    post_crop_md5_removed = 0
    if any(len(g) > 1 for g in post_md5_groups.values()):
        deduped_proc: list[ProcessedRecord] = []
        for g in post_md5_groups.values():
            if len(g) == 1:
                deduped_proc.append(g[0])
            else:
                g_sorted = sorted(g, key=lambda r: (-len(r.boxes), r.stem))
                keep = g_sorted[0]
                for sec in g_sorted[1:]:
                    for b in sec.boxes:
                        b_xy = b.to_xyxy()
                        if not any(
                            box_iou_xyxy(b_xy, k.to_xyxy()) >= (0.65 if k.class_id == b.class_id else 0.80)
                            for k in keep.boxes
                        ):
                            keep.boxes.append(b)
                    post_crop_md5_removed += 1
                keep.boxes, _ = dedup_within_image_boxes(keep.boxes, iou_thresh=0.85)
                keep.boxes_after = len(keep.boxes)
                deduped_proc.append(keep)
        deduped_proc.sort(key=lambda r: r.stem)
        proc_records = deduped_proc

    cropped_cnt = sum(1 for r in proc_records if r.was_cropped)
    guard_cnt = sum(1 for r in proc_records if r.guard_expanded)
    print(
        f"      Surviving images: {len(proc_records):,} | Cropped: {cropped_cnt:,} "
        f"({cropped_cnt / len(proc_records) * 100:.1f}%) | Guard expanded: {guard_cnt:,} | "
        f"Tiny boxes dropped: {len(filtered_tiny_boxes):,} | "
        f"Empty-after-filter images dropped: {len(dropped_empty_after_filter):,} | "
        f"Post-crop MD5 duplicates removed: {post_crop_md5_removed}."
    )

    # 5. Connected components on processed JPEG and active-area pHash
    print(f"[5/7] Building multi-pHash connected components (Hamming <= {phash_threshold}) & 80/10/10 split ...")
    clusters, edge_counts = build_scene_clusters(proc_records, phash_threshold=phash_threshold)
    cluster_sizes = [len(c) for c in clusters]
    print(
        f"      Built {len(clusters):,} scene clusters (max={cluster_sizes[0]}, "
        f"median={int(np.median(cluster_sizes))}, singletons={sum(s == 1 for s in cluster_sizes):,})."
    )

    _, split_opt_info = stratified_group_split(proc_records, clusters, num_classes=82, seed=seed)
    print(
        f"      Split JS distance: train-val={split_opt_info['js_divergence_train_val']:.4f}, "
        f"train-test={split_opt_info['js_divergence_train_test']:.4f}, "
        f"val-test={split_opt_info['js_divergence_val_test']:.4f} | "
        f"Min class boxes (train/val/test): "
        f"{split_opt_info['min_class_boxes_train']}/"
        f"{split_opt_info['min_class_boxes_val']}/"
        f"{split_opt_info['min_class_boxes_test']}"
    )

    # 6. Internal self-verification before writing
    print("[6/7] Checking processed pHash overlaps, box bounds, tiny boxes and conflicts ...")
    verify_res = self_verify_processed(proc_records, phash_threshold=phash_threshold, min_box_px=min_box_px)
    print(f"      Self-verification PASSED: {verify_res}")

    # 7. Write processed dataset, manifest, data.yaml, classes.csv, calib_images.txt, audit JSON
    print(f"[7/7] Writing outputs to {out_dir.resolve()} ...")
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in SPLITS:
        sp_dir = out_dir / sp
        (sp_dir / "images").mkdir(parents=True)
        (sp_dir / "labels").mkdir()

    def write_one(rec: ProcessedRecord) -> None:
        img_out = out_dir / rec.split / "images" / f"{rec.stem}.jpg"
        lbl_out = out_dir / rec.split / "labels" / f"{rec.stem}.txt"
        img_out.write_bytes(rec.jpeg_bytes)
        lines = [f"{b.class_id} {b.xc:.6f} {b.yc:.6f} {b.w:.6f} {b.h:.6f}" for b in rec.boxes]
        lbl_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(tqdm(pool.map(write_one, proc_records), total=len(proc_records), desc="Writing dataset"))

    # Write split_manifest.csv
    manifest_rows = [
        {
            "split": r.split,
            "stem": r.stem,
            "orig_split": r.orig_split,
            "orig_stem": r.orig_stem,
            "md5": r.proc_md5,
            "cluster_id": r.cluster_id,
            "orig_w": r.orig_w,
            "orig_h": r.orig_h,
            "crop_x1": r.crop_x1,
            "crop_y1": r.crop_y1,
            "crop_x2": r.crop_x2,
            "crop_y2": r.crop_y2,
            "new_w": r.new_w,
            "new_h": r.new_h,
            "was_cropped": r.was_cropped,
            "boxes_before": r.boxes_before,
            "boxes_after": r.boxes_after,
            "orig_md5": r.orig_md5,
        }
        for r in proc_records
    ]
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(out_dir / "split_manifest.csv", index=False, encoding="utf-8-sig")

    # Compute processed per-class counts and write classes.csv
    cls_split_counts: dict[str, Counter[int]] = {sp: Counter() for sp in SPLITS}
    for r in proc_records:
        for b in r.boxes:
            cls_split_counts[r.split][b.class_id] += 1

    classes_out = class_df[["ID", "classes-en", "classes-vn"]].copy()
    classes_out["train_boxes"] = [cls_split_counts["train"][cid] for cid in classes_out["ID"]]
    classes_out["val_boxes"] = [cls_split_counts["val"][cid] for cid in classes_out["ID"]]
    classes_out["test_boxes"] = [cls_split_counts["test"][cid] for cid in classes_out["ID"]]
    classes_out["Count"] = classes_out["train_boxes"] + classes_out["val_boxes"] + classes_out["test_boxes"]
    classes_out = classes_out[["ID", "classes-en", "classes-vn", "Count", "train_boxes", "val_boxes", "test_boxes"]]
    classes_out.to_csv(out_dir / "classes.csv", index=False, encoding="utf-8-sig")

    # Write Ultralytics data.yaml
    data_yaml = {
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 82,
        "names": {int(r["ID"]): str(r["classes-en"]) for _, r in classes_out.iterrows()},
    }
    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # Generate calib_images.txt (400 diverse train-only relative paths)
    calib_paths, calib_stats = select_calibration_images(
        proc_records, calib_count=calib_count, num_classes=82, seed=seed
    )
    (out_dir / "calib_images.txt").write_text("\n".join(calib_paths) + "\n", encoding="utf-8")
    # Verify every calibration path exists inside out_dir/train/images
    for rp in calib_paths:
        assert rp.startswith("train/images/"), f"Non-train calib path: {rp}"
        assert (out_dir / rp).exists(), f"Missing calib image: {rp}"

    # Split summary metrics
    split_summary: dict[str, Any] = {}
    total_proc_imgs = len(proc_records)
    total_proc_boxes = sum(r.boxes_after for r in proc_records)
    for sp in SPLITS:
        sp_recs = [r for r in proc_records if r.split == sp]
        sp_boxes = sum(r.boxes_after for r in sp_recs)
        sp_bg = sum(1 for r in sp_recs if r.boxes_after == 0)
        sp_clusters = len({r.cluster_id for r in sp_recs})
        sp_classes = len({b.class_id for r in sp_recs for b in r.boxes})
        split_summary[sp] = {
            "images": len(sp_recs),
            "image_ratio": round(len(sp_recs) / max(1, total_proc_imgs), 4),
            "boxes": sp_boxes,
            "box_ratio": round(sp_boxes / max(1, total_proc_boxes), 4),
            "background_images": sp_bg,
            "scene_clusters": sp_clusters,
            "unique_classes_present": sp_classes,
        }

    # Write preprocess_audit.json
    audit = {
        "config": {
            "raw_dir": str(raw_dir.resolve()),
            "out_dir": str(out_dir.resolve()),
            "min_box_px": min_box_px,
            "phash_threshold": phash_threshold,
            "calib_count": calib_count,
            "jpeg_quality": jpeg_quality,
            "seed": seed,
        },
        "raw_totals": {
            "images": raw_total_images,
            "boxes": raw_total_boxes,
            "classes": 82,
        },
        "processed_totals": {
            "images": total_proc_imgs,
            "boxes": total_proc_boxes,
            "classes": 82,
            "background_images": sum(1 for r in proc_records if r.boxes_after == 0),
        },
        "class_metadata_fixes": {
            "count": len(class_changes),
            "changes": class_changes,
        },
        "malformed_label_fixes": {
            "count": len(malformed_fixes),
            "fixes": malformed_fixes,
        },
        "exact_md5_deduplication": {
            "exact_md5_groups_merged": len(md5_merge_logs),
            "copies_removed": raw_total_images - len(dedup_items),
            "boxes_added_from_secondary": int(sum(x["added_from_secondary"] for x in md5_merge_logs)),
            "same_cls_overlaps_merged": int(sum(x["same_cls_merged_skipped"] for x in md5_merge_logs)),
            "diff_cls_conflicts_resolved": int(sum(x["diff_cls_conflicts_resolved"] for x in md5_merge_logs)),
            "post_crop_md5_duplicates_removed": post_crop_md5_removed,
            "groups": md5_merge_logs,
        },
        "tight_active_area_crop": {
            "threshold_gray_mean": 5.0,
            "min_border_margin_px": 8,
            "min_active_dim_px": 64,
            "images_cropped": cropped_cnt,
            "images_cropped_pct": round(cropped_cnt / max(1, total_proc_imgs) * 100.0, 2),
            "gt_safety_guard_expansions": guard_cnt,
            "width_min_median_max": [
                int(min(r.new_w for r in proc_records)),
                int(np.median([r.new_w for r in proc_records])),
                int(max(r.new_w for r in proc_records)),
            ],
            "height_min_median_max": [
                int(min(r.new_h for r in proc_records)),
                int(np.median([r.new_h for r in proc_records])),
                int(max(r.new_h for r in proc_records)),
            ],
        },
        "tiny_box_filtering": {
            "min_box_px": min_box_px,
            "boxes_dropped_count": len(filtered_tiny_boxes),
            "empty_after_filter_images_dropped_count": len(dropped_empty_after_filter),
            "dropped_images_policy": "preserve_original_background_drop_empty_after_filter",
            "dropped_images": dropped_empty_after_filter,
            "filtered_boxes": filtered_tiny_boxes,
        },
        "scene_clustering_and_split": {
            "phash_threshold": phash_threshold,
            "edge_counts": edge_counts,
            "total_scene_clusters": len(clusters),
            "largest_cluster_size": cluster_sizes[0],
            "top_10_cluster_sizes": cluster_sizes[:10],
            "singleton_clusters": int(sum(s == 1 for s in cluster_sizes)),
            "split_optimization": split_opt_info,
            "splits": split_summary,
        },
        "calibration_set": calib_stats,
        "self_verification": verify_res,
    }
    (out_dir / "preprocess_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== PREPROCESSING COMPLETE ===")
    print(
        json.dumps(
            {
                "processed_totals": audit["processed_totals"],
                "splits": split_summary,
                "split_optimization": split_opt_info,
                "calibration_set": calib_stats,
                "self_verification": verify_res,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Vietnam Traffic Sign Detection dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--min-box-px", type=float, default=6.0)
    parser.add_argument("--phash-threshold", type=int, default=6)
    parser.add_argument("--calib-count", type=int, default=400)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(12, (os.cpu_count() or 4) * 2))
    args = parser.parse_args()

    run_preprocess(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        min_box_px=args.min_box_px,
        phash_threshold=args.phash_threshold,
        calib_count=args.calib_count,
        jpeg_quality=args.jpeg_quality,
        seed=args.seed,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
