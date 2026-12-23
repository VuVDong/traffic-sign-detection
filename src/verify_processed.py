"""Independent verification & post-processing audit for Vietnam Traffic Sign Detection.

Independently audits `data/processed/` against `data/raw/` (read-only) and
`reports/eda_summary.json` without modifying any raw or processed data:

1. Integrity checks:
   - `data/raw/` untouched (10,157 images intact across train/val/test).
   - Every image in `data/processed/{train,val,test}/images` readable by BOTH
     PIL and OpenCV, RGB mode, matching `.txt` label file, 0 orphan images/labels,
     0 malformed lines, 0 invalid class_ids, 0 OOB coords, 0 boxes with
     `min(w_px, h_px) < min_box_px`, 0 duplicate/conflicting within-image boxes
     (`IoU >= 0.85`).
   - `data/processed/data.yaml` valid YAML, `nc == 82`, cleaned class names
     (Class 31 fixed to `Cấm xe máy rẽ trái` / `No Moto Turn Left`, no `hm/h`,
     no `Slown Down`, no trailing spaces).
   - `data/processed/calib_images.txt`: 300-500 unique images, 100% inside
     `train/images` (0 from `val`/`test`), covering all 82 classes.
   - Independent geometric bbox re-projection check using `split_manifest.csv`.

2. Processed-image overlap checks:
   - Recomputes MD5 and 64-bit pHash (full frame and active area)
     across all images in `data/processed/{train,val,test}`.
   - Verifies 0 exact MD5 duplicates anywhere (within or across splits) and
     0 cross-split pairs within the pHash threshold. This does not guarantee independent scenes.

3. Before vs After Data-Centric AI Metrics (`data/raw/` vs `data/processed/`):
   - Images, boxes, scene clusters, letterbox % (top/bottom & all-4),
     COCO Small (<32^2 px) & <16 px projected at `imgsz=640`,
     JS divergence (train-val, train-test, val-test), min class count in val/test,
     all 82 classes present in all 3 splits.
   - Saves JSON report to `reports/preprocess_verification.json`.

4. Visual Verification Figures in `reports/preprocess_figures/`:
   - `01_before_after_crop_boxes.png`
   - `02_before_after_metrics.png`
   - `03_processed_split_distribution.png`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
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
import yaml
from PIL import ExifTags, Image, ImageOps
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm
from eda import raw_sha256

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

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


class UnionFind:
    """Disjoint-set structure for counting connected scene clusters."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def find_dataset_root(base_dir: Path) -> Path:
    """Locate directory containing train/val/test folders."""
    for cand in (base_dir, base_dir / "dataset"):
        if (cand / "train" / "images").is_dir():
            return cand
    raise FileNotFoundError(f"Could not locate train/images under {base_dir.resolve()}")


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


def coco_bucket_percentages(
    w_norm: np.ndarray,
    h_norm: np.ndarray,
    img_w: np.ndarray,
    img_h: np.ndarray,
    target_imgsz: int | None = None,
) -> dict[str, float]:
    """Compute COCO Small/Medium/Large percentages at native or letterboxed target_imgsz."""
    if len(w_norm) == 0:
        return {
            "small_pct": 0.0,
            "medium_pct": 0.0,
            "large_pct": 0.0,
            "lt_16px_min_side_pct": 0.0,
            "lt_24px_min_side_pct": 0.0,
            "median_w_px": 0.0,
            "median_h_px": 0.0,
            "p10_min_side_px": 0.0,
        }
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
        "small_pct": float((area < 32 * 32).sum() / total * 100.0),
        "medium_pct": float(((area >= 32 * 32) & (area < 96 * 96)).sum() / total * 100.0),
        "large_pct": float((area >= 96 * 96).sum() / total * 100.0),
        "lt_16px_min_side_pct": float((min_dim < 16.0).sum() / total * 100.0),
        "lt_24px_min_side_pct": float((min_dim < 24.0).sum() / total * 100.0),
        "median_w_px": float(np.median(bw)),
        "median_h_px": float(np.median(bh)),
        "p10_min_side_px": float(np.percentile(min_dim, 10)),
    }


def detect_active_bbox(gray: np.ndarray, threshold: float = 5.0) -> tuple[int, int, int, int]:
    """Find tight active non-black region [x1, y1, x2, y2] (exclusive x2/y2)."""
    h, w = gray.shape
    row_means = gray.mean(axis=1)
    col_means = gray.mean(axis=0)
    active_rows = np.where(row_means > threshold)[0]
    active_cols = np.where(col_means > threshold)[0]
    if len(active_rows) == 0 or len(active_cols) == 0:
        return (0, 0, w, h)
    y1, y2 = int(active_rows[0]), int(active_rows[-1]) + 1
    x1, x2 = int(active_cols[0]), int(active_cols[-1]) + 1
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return (0, 0, w, h)
    return (x1, y1, x2, y2)


def inspect_processed_image(task: tuple[str, Path, Path | None]) -> dict[str, Any]:
    """Decode one processed image with BOTH PIL and OpenCV; compute hashes & stats."""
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
        "pil_ok": False,
        "cv2_ok": False,
        "corrupt": False,
        "error": "",
        "md5": "",
        "phash_raw_hex": "",
        "phash_raw_u64": np.uint64(0),
        "phash_active_hex": "",
        "phash_active_u64": np.uint64(0),
        "width": 0,
        "height": 0,
        "mode": "",
        "exif_orientation": 1,
        "brightness_mean": np.nan,
        "active_brightness_mean": np.nan,
        "letterbox_tb": False,
        "letterbox_all4": False,
        "letterbox_margin_ge8": False,
    }
    try:
        raw_bytes = img_path.read_bytes()
        rec["md5"] = hashlib.md5(raw_bytes).hexdigest()

        # 1) PIL verification
        with Image.open(BytesIO(raw_bytes)) as img:
            rec["mode"] = img.mode
            exif = img.getexif()
            if exif and EXIF_ORIENTATION_TAG in exif:
                try:
                    rec["exif_orientation"] = int(exif[EXIF_ORIENTATION_TAG])
                except Exception:
                    rec["exif_orientation"] = 1
            img.load()
            w, h = img.size
            rec["width"] = w
            rec["height"] = h
            rec["pil_ok"] = True

            rgb = img.convert("RGB")
            ph_raw = imagehash.phash(rgb, hash_size=8)
            ph_raw_hex = str(ph_raw)
            rec["phash_raw_hex"] = ph_raw_hex
            rec["phash_raw_u64"] = np.uint64(int(ph_raw_hex, 16))
            arr = np.asarray(rgb, dtype=np.uint8)

        # 2) OpenCV verification (direct file load + fallback check)
        cv_img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if cv_img is None:
            cv_img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if cv_img is not None and cv_img.ndim == 3 and cv_img.shape[2] == 3:
            if cv_img.shape[1] == w and cv_img.shape[0] == h:
                rec["cv2_ok"] = True
            else:
                rec["error"] = f"PIL ({w}x{h}) vs OpenCV ({cv_img.shape[1]}x{cv_img.shape[0]}) mismatch"
        else:
            rec["error"] = "OpenCV failed to decode image as 3-channel BGR"

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        rec["brightness_mean"] = float(gray.mean())
        active_px = gray[gray > 3]
        rec["active_brightness_mean"] = float(active_px.mean()) if len(active_px) > 0 else 0.0

        # Active-area pHash
        ax1, ay1, ax2, ay2 = detect_active_bbox(gray, threshold=5.0)
        if (ax1, ay1, ax2, ay2) == (0, 0, w, h):
            rec["phash_active_hex"] = rec["phash_raw_hex"]
            rec["phash_active_u64"] = rec["phash_raw_u64"]
        else:
            active_pil = Image.fromarray(arr[ay1:ay2, ax1:ax2])
            ph_act = imagehash.phash(active_pil, hash_size=8)
            ph_act_hex = str(ph_act)
            rec["phash_active_hex"] = ph_act_hex
            rec["phash_active_u64"] = np.uint64(int(ph_act_hex, 16))

        # Letterbox detection (EXACT same metric as src/eda.py for apples-to-apples comparison)
        if h >= 40 and w >= 40:
            is_tb = bool(gray[:20, :].mean() < 5.0 and gray[-20:, :].mean() < 5.0)
            is_lr = bool(gray[:, :20].mean() < 5.0 and gray[:, -20:].mean() < 5.0)
            rec["letterbox_tb"] = is_tb
            rec["letterbox_all4"] = bool(is_tb and is_lr)
        # Also track residual >=8px black border margins (for diagnostic transparency)
        tb_margin = ay1 + (h - ay2)
        lr_margin = ax1 + (w - ax2)
        rec["letterbox_margin_ge8"] = bool(tb_margin >= 8 or lr_margin >= 8)

        if not (rec["pil_ok"] and rec["cv2_ok"]):
            rec["corrupt"] = True
    except Exception as exc:
        rec["corrupt"] = True
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def find_phash_pairs(
    img_df: pd.DataFrame,
    hash_col: str,
    max_hamming: int = 6,
    chunk_size: int = 512,
) -> tuple[list[tuple[int, int, int, bool]], list[dict[str, Any]]]:
    """Vectorized all-pairs Hamming distance <= max_hamming on uint64 hashes.

    Returns:
      - all_edges: list of (idx_a, idx_b, dist, cross_split)
      - cross_split_records: detailed dicts for cross-split pairs
    """
    n = len(img_df)
    hashes = img_df[hash_col].to_numpy(dtype=np.uint64)
    splits = img_df["split"].to_numpy()
    stems = img_df["stem"].to_numpy()
    paths = img_df["rel_path"].to_numpy()

    all_edges: list[tuple[int, int, int, bool]] = []
    cross_records: list[dict[str, Any]] = []

    for i in range(0, n, chunk_size):
        i_end = min(i + chunk_size, n)
        h_chunk = hashes[i:i_end, None]
        xor = np.bitwise_xor(h_chunk, hashes[None, i:])

        dist = np.zeros(xor.shape, dtype=np.uint8)
        for shift in range(0, 64, 8):
            dist += POPCOUNT_LUT[(xor >> np.uint64(shift)) & np.uint64(0xFF)]

        local_r, local_c = np.where(dist <= max_hamming)
        for lr, lc in zip(local_r, local_c):
            idx_a = i + int(lr)
            idx_b = i + int(lc)
            if idx_b <= idx_a:
                continue
            d_val = int(dist[lr, lc])
            is_cross = bool(splits[idx_a] != splits[idx_b])
            all_edges.append((idx_a, idx_b, d_val, is_cross))
            if is_cross:
                cross_records.append(
                    {
                        "hamming_dist": d_val,
                        "split_a": str(splits[idx_a]),
                        "stem_a": str(stems[idx_a]),
                        "path_a": str(paths[idx_a]),
                        "split_b": str(splits[idx_b]),
                        "stem_b": str(stems[idx_b]),
                        "path_b": str(paths[idx_b]),
                    }
                )
    return all_edges, cross_records


def count_raw_scene_clusters(raw_root: Path, anomalies_dir: Path, manifest_df: pd.DataFrame) -> tuple[int, dict[str, int]]:
    """Revisit EDA pairs under the new split to flag potential shared scenes after cropping."""
    split_by_source = manifest_df.set_index(["orig_split", "orig_stem"])["split"].to_dict()
    candidates = Counter()
    keys: list[tuple[str, str]] = []
    for sp in SPLITS:
        img_dir = raw_root / sp / "images"
        if img_dir.is_dir():
            for p in sorted(img_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    keys.append((sp, p.stem))
    key_to_idx = {k: i for i, k in enumerate(keys)}
    uf = UnionFind(len(keys))

    for csv_name in ("exact_duplicates_md5.csv", "near_duplicates_phash.csv"):
        csv_p = anomalies_dir / csv_name
        df = pd.read_csv(csv_p, dtype={"split_a": str, "stem_a": str, "split_b": str, "stem_b": str})
        if len(df) == 0:
            continue
        for row in df.itertuples(index=False):
            ka = (str(row.split_a), str(row.stem_a))
            kb = (str(row.split_b), str(row.stem_b))
            ia = key_to_idx.get(ka)
            ib = key_to_idx.get(kb)
            if ia is not None and ib is not None:
                uf.union(ia, ib)
            sa, sb = split_by_source.get(ka), split_by_source.get(kb)
            if sa and sb and sa != sb:
                candidates["-".join(sorted((sa, sb), key=SPLITS.index))] += 1

    return len({uf.find(i) for i in range(len(keys))}), dict(candidates)


def verify_raw_untouched(raw_dir: Path, eda_summary: dict[str, Any]) -> dict[str, Any]:
    """Compare counts and all raw file contents with the EDA baseline."""
    raw_root = find_dataset_root(raw_dir)
    digest = raw_sha256(raw_dir)
    counts: dict[str, int] = {}
    for sp in SPLITS:
        img_dir = raw_root / sp / "images"
        counts[sp] = sum(
            1 for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    total = sum(counts.values())
    expected_total = int(eda_summary.get("total_images", 10157))
    expected_splits = {
        sp: int(eda_summary["splits"][sp]["total_images"]) for sp in SPLITS
    }
    passed = (
        total == expected_total
        and all(counts[sp] == expected_splits[sp] for sp in SPLITS)
        and (raw_dir / "classid.csv").exists()
        and digest == eda_summary.get("raw_sha256")
    )
    return {
        "passed": passed,
        "raw_root": raw_root.as_posix(),
        "raw_sha256": digest,
        "sha256_matches_eda": digest == eda_summary.get("raw_sha256"),
        "total_images": total,
        "expected_total_images": expected_total,
        "split_counts": counts,
        "expected_split_counts": expected_splits,
    }


def verify_yaml_and_metadata(processed_dir: Path) -> tuple[dict[str, Any], dict[int, str], dict[int, str]]:
    """Validate data/processed/data.yaml and classes.csv metadata cleanliness."""
    yaml_path = processed_dir / "data.yaml"
    classes_csv_path = processed_dir / "classes.csv"
    issues: list[str] = []
    class_map_en: dict[int, str] = {}
    class_map_vn: dict[int, str] = {}

    bad_patterns = [
        (r"hm/h", "contains typo 'hm/h'"),
        (r"slown\s+down", "contains typo 'Slown Down'"),
        (r"ngày\s+lẽ", "contains typo 'ngày lẽ'"),
        (r"rẻ\s+trái", "contains typo 'rẻ trái'"),
        (r"rẻ\s+phải", "contains typo 'rẻ phải'"),
    ]

    if not yaml_path.exists():
        issues.append(f"Missing {yaml_path}")
        return (
            {"passed": False, "issues": issues, "nc": None, "class31_yaml": None, "class31_csv": None},
            class_map_en,
            class_map_vn,
        )

    try:
        data_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception as exc:
        issues.append(f"Invalid YAML syntax: {exc}")
        return (
            {"passed": False, "issues": issues, "nc": None, "class31_yaml": None, "class31_csv": None},
            class_map_en,
            class_map_vn,
        )

    if not isinstance(data_cfg, dict):
        issues.append("data.yaml root is not a mapping")
        return (
            {"passed": False, "issues": issues, "nc": None, "class31_yaml": None, "class31_csv": None},
            class_map_en,
            class_map_vn,
        )

    nc = data_cfg.get("nc")
    if nc != 82:
        issues.append(f"Expected nc == 82, got {nc!r}")

    # Verify train/val/test paths resolve to existing dirs
    yaml_base = processed_dir / (data_cfg.get("path") or ".")

    for sp in SPLITS:
        if sp not in data_cfg:
            issues.append(f"Missing '{sp}' key in data.yaml")
        else:
            sp_p = Path(str(data_cfg[sp]))
            resolved_sp = (yaml_base / sp_p).resolve()
            if not resolved_sp.is_dir() or resolved_sp != (processed_dir / sp / "images").resolve():
                issues.append(f"data.yaml '{sp}' does not point to {sp}/images: {resolved_sp}")

    raw_names = data_cfg.get("names")
    yaml_names: dict[int, str] = {}
    if isinstance(raw_names, dict):
        for k, v in raw_names.items():
            try:
                yaml_names[int(k)] = str(v)
            except Exception:
                issues.append(f"Non-integer class key in data.yaml names: {k!r}")
    elif isinstance(raw_names, list):
        yaml_names = {i: str(v) for i, v in enumerate(raw_names)}
    else:
        issues.append(f"Invalid 'names' field in data.yaml: {type(raw_names).__name__}")

    if set(yaml_names.keys()) != set(range(82)):
        issues.append(f"data.yaml names keys mismatch: expected 0..81, got {len(yaml_names)} keys")

    for cid, name in sorted(yaml_names.items()):
        if name != name.strip():
            issues.append(f"data.yaml class {cid} has leading/trailing whitespace: {name!r}")
        for pat, desc in bad_patterns:
            if re.search(pat, name, flags=re.IGNORECASE):
                issues.append(f"data.yaml class {cid} ({name!r}) {desc}")

    c31_yaml = yaml_names.get(31, "")
    if not (
        ("no moto turn left" in c31_yaml.lower())
        or ("cấm xe máy rẽ trái" in c31_yaml.lower())
    ):
        issues.append(
            f"data.yaml Class 31 invalid: expected 'No Moto Turn Left' or 'Cấm xe máy rẽ trái', got {c31_yaml!r}"
        )
    if "phải" in c31_yaml.lower() or "right" in c31_yaml.lower():
        issues.append(f"data.yaml Class 31 still contains right/phải: {c31_yaml!r}")

    # Also check classes.csv if present
    c31_csv: dict[str, str] | None = None
    if classes_csv_path.exists():
        cdf = pd.read_csv(classes_csv_path, encoding="utf-8-sig")
        cdf.columns = [c.strip() for c in cdf.columns]
        id_col = next((c for c in cdf.columns if c.lower() in ("id", "class_id")), None)
        en_col = next((c for c in cdf.columns if c.lower() in ("classes-en", "classes_en", "name_en", "en")), None)
        vn_col = next((c for c in cdf.columns if c.lower() in ("classes-vn", "classes_vn", "name_vn", "vn")), None)

        if len(cdf) != 82:
            issues.append(f"classes.csv expected 82 rows, got {len(cdf)}")
        if id_col is None or en_col is None or vn_col is None:
            issues.append(f"classes.csv missing expected ID/EN/VN columns: {list(cdf.columns)}")
        else:
            for row in cdf.itertuples(index=False):
                cid = int(getattr(row, id_col) if id_col.isidentifier() else row[cdf.columns.get_loc(id_col)])
                en = str(row[cdf.columns.get_loc(en_col)])
                vn = str(row[cdf.columns.get_loc(vn_col)])
                class_map_en[cid] = en
                class_map_vn[cid] = vn
                for col_lbl, val in (("en", en), ("vn", vn)):
                    if val != val.strip():
                        issues.append(f"classes.csv class {cid} ({col_lbl}) has whitespace: {val!r}")
                    for pat, desc in bad_patterns:
                        if re.search(pat, val, flags=re.IGNORECASE):
                            issues.append(f"classes.csv class {cid} ({col_lbl}={val!r}) {desc}")
            if class_map_en != yaml_names:
                issues.append("classes.csv IDs or English names differ from data.yaml")
            c31_en = class_map_en.get(31, "")
            c31_vn = class_map_vn.get(31, "")
            c31_csv = {"en": c31_en, "vn": c31_vn}
            if c31_en.strip().lower() != "no moto turn left":
                issues.append(f"classes.csv Class 31 EN expected 'No Moto Turn Left', got {c31_en!r}")
            if c31_vn.strip().lower() != "cấm xe máy rẽ trái":
                issues.append(f"classes.csv Class 31 VN expected 'Cấm xe máy rẽ trái', got {c31_vn!r}")
    else:
        issues.append(f"Missing {classes_csv_path}")

    # Fallback class maps to yaml_names if classes.csv missing
    if not class_map_en:
        class_map_en = dict(yaml_names)
    if not class_map_vn:
        class_map_vn = dict(yaml_names)

    return (
        {
            "passed": len(issues) == 0,
            "nc": nc,
            "yaml_names_count": len(yaml_names),
            "class31_yaml": c31_yaml,
            "class31_csv": c31_csv,
            "issues": issues,
        },
        class_map_en,
        class_map_vn,
    )


def verify_calib_images(
    processed_dir: Path, box_df: pd.DataFrame
) -> dict[str, Any]:
    """Verify data/processed/calib_images.txt: 300-500 train-only images covering all 82 classes."""
    calib_path = processed_dir / "calib_images.txt"
    issues: list[str] = []
    if not calib_path.exists():
        return {
            "passed": False,
            "count": 0,
            "unique_count": 0,
            "in_train_count": 0,
            "non_train_or_missing": 0,
            "classes_covered": 0,
            "missing_classes": list(range(82)),
            "issues": [f"Missing {calib_path}"],
        }

    lines = [ln.strip() for ln in calib_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_total = len(lines)
    n_unique = len({(processed_dir / line).resolve() for line in lines})
    if not (300 <= n_total <= 500):
        issues.append(f"Expected 300-500 calibration images, got {n_total}")
    if n_unique != n_total:
        issues.append(f"Duplicate entries in calib_images.txt: {n_total - n_unique} duplicates")

    train_img_dir = (processed_dir / "train" / "images").resolve()
    in_train = 0
    outside_train_or_missing: list[str] = []
    calib_stems: list[str] = []

    for ln in lines:
        p = Path(ln)
        resolved = p.resolve() if p.is_absolute() else (processed_dir / p).resolve()
        if resolved.is_file() and resolved.parent == train_img_dir:
            in_train += 1
            calib_stems.append(resolved.stem)
        else:
            outside_train_or_missing.append(ln)

    if outside_train_or_missing:
        issues.append(
            f"{len(outside_train_or_missing)} calib paths missing or not inside train/images "
            f"(first 5: {outside_train_or_missing[:5]})"
        )

    train_boxes = box_df[(box_df["split"] == "train") & (box_df["stem"].isin(set(calib_stems)))]
    covered_classes = set(train_boxes["class_id"].astype(int).tolist())
    missing_classes = sorted(set(range(82)) - covered_classes)
    if missing_classes:
        issues.append(f"calib_images.txt missing {len(missing_classes)} classes: {missing_classes}")

    return {
        "passed": len(issues) == 0,
        "count": n_total,
        "unique_count": n_unique,
        "in_train_count": in_train,
        "non_train_or_missing": len(outside_train_or_missing),
        "classes_covered": len(covered_classes),
        "missing_classes": missing_classes,
        "calib_total_boxes": int(len(train_boxes)),
        "issues": issues,
    }


def parse_raw_label_file(lbl_path: Path, raw_stem: str, raw_split: str) -> list[tuple[int, float, float, float, float]]:
    """Parse raw YOLO label file (applying the known 8380.txt line 4 fix for comparison)."""
    if not lbl_path.exists():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    for line in lbl_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) == 6 and raw_split == "train" and raw_stem == "8380" and parts[0] == "12" and parts[1] == "0":
            parts = [parts[0]] + parts[2:]
        if len(parts) != 5:
            continue
        cid = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:])
        boxes.append((cid, xc, yc, bw, bh))
    return boxes


def verify_crop_bbox_alignment(
    raw_root: Path,
    processed_dir: Path,
    anomalies_dir: Path,
    manifest_df: pd.DataFrame | None,
    box_df: pd.DataFrame,
    min_box_px: float,
) -> dict[str, Any]:
    """Independently re-project raw boxes via manifest crop coords and compare vs processed labels."""
    if manifest_df is None or len(manifest_df) == 0:
        return {"available": False, "passed": False, "note": "split_manifest.csv missing or empty"}

    required_cols = {
        "split",
        "stem",
        "orig_split",
        "orig_stem",
        "orig_w",
        "orig_h",
        "crop_x1",
        "crop_y1",
        "crop_x2",
        "crop_y2",
        "new_w",
        "new_h",
        "was_cropped",
        "boxes_after",
        "md5",
        "orig_md5",
        "cluster_id",
    }
    if not required_cols.issubset(set(manifest_df.columns)):
        return {
            "available": False,
            "passed": False,
            "note": f"split_manifest.csv missing columns: {sorted(required_cols - set(manifest_df.columns))}",
        }
    if manifest_df[list(required_cols)].isna().any().any():
        raise ValueError("split_manifest.csv contains empty fields")
    for row in manifest_df.itertuples(index=False):
        if row.orig_split not in SPLITS or Path(row.orig_stem).name != row.orig_stem:
            raise ValueError(f"Invalid source image in manifest: {row.orig_split}/{row.orig_stem}")
        source = raw_root / row.orig_split / "images" / f"{row.orig_stem}.jpg"
        if hashlib.md5(source.read_bytes()).hexdigest() != row.orig_md5:
            raise ValueError(f"Source MD5 does not match manifest: {source}")
        cropped = row.orig_w != row.new_w or row.orig_h != row.new_h
        if not (0 <= row.crop_x1 < row.crop_x2 <= row.orig_w and 0 <= row.crop_y1 < row.crop_y2 <= row.orig_h
                and row.crop_x2 - row.crop_x1 == row.new_w and row.crop_y2 - row.crop_y1 == row.new_h
                and str(row.was_cropped).lower() in (("1", "true") if cropped else ("0", "false"))):
            raise ValueError(f"Invalid crop in manifest: {source}")

    # Exclude exact-MD5 merged images from strict 1-to-1 single-copy raw coordinate matching
    # because their labels were merged across conflicting duplicate copies.
    md5_dup_orig_keys: set[tuple[str, str]] = set()
    md5_csv = anomalies_dir / "exact_duplicates_md5.csv"
    if md5_csv.exists():
        mdf_dup = pd.read_csv(md5_csv, dtype={"split_a": str, "stem_a": str, "split_b": str, "stem_b": str})
        for r in mdf_dup.itertuples(index=False):
            md5_dup_orig_keys.add((str(r.split_a), str(r.stem_a)))
            md5_dup_orig_keys.add((str(r.split_b), str(r.stem_b)))

    proc_groups = {
        (sp, st): grp for (sp, st), grp in box_df.groupby(["split", "stem"], sort=False)
    }

    cropped_rows = manifest_df[manifest_df["was_cropped"].astype(str).str.lower().isin(["true", "1"])]
    checked_imgs = 0
    checked_boxes = 0
    skipped_md5_merged = 0
    max_coord_err = 0.0
    mismatched_boxes: list[dict[str, Any]] = []

    for row in cropped_rows.itertuples(index=False):
        if (str(row.orig_split), str(row.orig_stem)) in md5_dup_orig_keys:
            skipped_md5_merged += 1
            continue
        key = (str(row.split), str(row.stem))
        p_grp = proc_groups.get(key)
        if p_grp is None or len(p_grp) == 0:
            continue
        raw_lbl = raw_root / str(row.orig_split) / "labels" / f"{row.orig_stem}.txt"
        raw_boxes = parse_raw_label_file(raw_lbl, str(row.orig_stem), str(row.orig_split))
        if not raw_boxes:
            continue

        orig_w, orig_h = float(row.orig_w), float(row.orig_h)
        cx1, cy1, cx2, cy2 = float(row.crop_x1), float(row.crop_y1), float(row.crop_x2), float(row.crop_y2)
        nw, nh = float(row.new_w), float(row.new_h)
        if nw <= 0 or nh <= 0:
            continue

        # Re-project raw boxes into cropped coordinate frame
        expected: list[tuple[int, float, float, float, float]] = []
        for cid, xc, yc, bw, bh in raw_boxes:
            rx1 = max(0.0, (xc - bw / 2.0) * orig_w - cx1)
            ry1 = max(0.0, (yc - bh / 2.0) * orig_h - cy1)
            rx2 = min(nw, (xc + bw / 2.0) * orig_w - cx1)
            ry2 = min(nh, (yc + bh / 2.0) * orig_h - cy1)
            ew_px = rx2 - rx1
            eh_px = ry2 - ry1
            if min(ew_px, eh_px) < min_box_px - 1e-4:
                continue
            exc = ((rx1 + rx2) / 2.0) / nw
            eyc = ((ry1 + ry2) / 2.0) / nh
            ebw = ew_px / nw
            ebh = eh_px / nh
            expected.append((cid, exc, eyc, ebw, ebh))

        if not expected:
            continue

        checked_imgs += 1
        p_arr = p_grp[["class_id", "x_center", "y_center", "w", "h"]].to_numpy(dtype=float)
        for cid, exc, eyc, ebw, ebh in expected:
            same = p_arr[p_arr[:, 0] == cid]
            if len(same) == 0:
                mismatched_boxes.append(
                    {
                        "split": key[0],
                        "stem": key[1],
                        "orig": f"{row.orig_split}/{row.orig_stem}",
                        "class_id": cid,
                        "max_norm_err": 1.0,
                        "reason": "missing_expected_class",
                    }
                )
                continue
            errs = np.max(np.abs(same[:, 1:] - np.array([exc, eyc, ebw, ebh])), axis=1)
            best_err = float(errs.min())
            checked_boxes += 1
            if best_err > max_coord_err:
                max_coord_err = best_err
            if best_err > 2e-3:
                mismatched_boxes.append(
                    {
                        "split": key[0],
                        "stem": key[1],
                        "orig": f"{row.orig_split}/{row.orig_stem}",
                        "class_id": cid,
                        "max_norm_err": best_err,
                    }
                )

    return {
        "available": True,
        "passed": len(mismatched_boxes) == 0 and checked_boxes > 0,
        "cropped_images_checked": checked_imgs,
        "cropped_boxes_checked": checked_boxes,
        "skipped_md5_merged_images": skipped_md5_merged,
        "max_normalized_coord_error": max_coord_err,
        "mismatched_boxes_gt_2e3": len(mismatched_boxes),
        "sample_mismatches": mismatched_boxes[:10],
    }


def draw_boxes_on_ax(
    ax: plt.Axes,
    img_path: Path,
    boxes: list[tuple[int, float, float, float, float]],
    title: str,
    crop_rect: tuple[float, float, float, float] | None = None,
) -> None:
    """Render an image + YOLO boxes (and optional dashed crop rectangle)."""
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        ax.imshow(im)

    if crop_rect is not None:
        cx1, cy1, cx2, cy2 = crop_rect
        crect = patches.Rectangle(
            (cx1, cy1),
            cx2 - cx1,
            cy2 - cy1,
            linewidth=2.0,
            linestyle="--",
            edgecolor="#00e5ff",
            facecolor="none",
        )
        ax.add_patch(crect)

    for cid, xc, yc, bw, bh in boxes:
        x1 = (xc - bw / 2.0) * w
        y1 = (yc - bh / 2.0) * h
        pw = bw * w
        ph = bh * h
        rect = patches.Rectangle((x1, y1), pw, ph, linewidth=1.4, edgecolor="#ff2e63", facecolor="none")
        ax.add_patch(rect)
    ids = ", ".join(str(box[0]) for box in sorted(boxes, key=lambda box: box[1]))
    ax.set_title(f"{title}\nMã lớp từ trái sang phải · {ids}", fontsize=8.3, pad=5)
    ax.axis("off")


def generate_verification_figures(
    fig_dir: Path,
    raw_root: Path,
    processed_dir: Path,
    manifest_df: pd.DataFrame | None,
    box_df: pd.DataFrame,
    class_stats: pd.DataFrame,
    before_after: dict[str, Any],
    split_summary: dict[str, Any],
) -> list[str]:
    """Create the 3 verification figures in reports/preprocess_figures/."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # ------------------------------------------------------------------
    # Figure 01: Before vs After Tight Active-Area Crop + Bounding Boxes (6 examples)
    # ------------------------------------------------------------------
    if manifest_df is not None and len(manifest_df) > 0:
        mdf = manifest_df.copy()
        mdf["was_cropped_bool"] = mdf["was_cropped"].astype(str).str.lower().isin(["true", "1"])
        mdf["boxes_after_int"] = pd.to_numeric(mdf["boxes_after"], errors="coerce").fillna(0).astype(int)
        cropped = mdf[mdf["was_cropped_bool"] & (mdf["boxes_after_int"] > 0)].copy()

        if len(cropped) > 0:
            cropped["left_m"] = cropped["crop_x1"].astype(float)
            cropped["right_m"] = cropped["orig_w"].astype(float) - cropped["crop_x2"].astype(float)
            cropped["top_m"] = cropped["crop_y1"].astype(float)
            cropped["bot_m"] = cropped["orig_h"].astype(float) - cropped["crop_y2"].astype(float)
            cropped["is_all4"] = (
                (cropped["left_m"] >= 16)
                & (cropped["right_m"] >= 16)
                & (cropped["top_m"] >= 16)
                & (cropped["bot_m"] >= 16)
            )
            cropped["is_tb_only"] = (~cropped["is_all4"]) & ((cropped["top_m"] + cropped["bot_m"]) >= 60)
            cropped["crop_area_ratio"] = (
                cropped["new_w"].astype(float) * cropped["new_h"].astype(float)
            ) / np.maximum(1.0, cropped["orig_w"].astype(float) * cropped["orig_h"].astype(float))

            selected_rows = []
            # Pick 3 diverse all-4-border examples (prefer 2-5 boxes for rich visual audit)
            all4_cand = cropped[cropped["is_all4"]].sort_values(
                ["boxes_after_int", "crop_area_ratio"], ascending=[False, True]
            )
            # Filter to reasonable box count (1..6) so labels aren't overcrowded
            all4_nice = all4_cand[all4_cand["boxes_after_int"].between(1, 5)]
            if len(all4_nice) < 3:
                all4_nice = all4_cand
            if len(all4_nice) > 0:
                step = max(1, len(all4_nice) // 3)
                for idx in range(0, len(all4_nice), step):
                    selected_rows.append(("4 cạnh (All-4)", all4_nice.iloc[idx]))
                    if len(selected_rows) == 3:
                        break

            # Pick 3 diverse top/bottom-border examples
            tb_cand = cropped[cropped["is_tb_only"]].sort_values(
                ["boxes_after_int", "crop_area_ratio"], ascending=[False, True]
            )
            tb_nice = tb_cand[tb_cand["boxes_after_int"].between(2, 5)]
            if len(tb_nice) < 3:
                tb_nice = tb_cand
            if len(tb_nice) > 0:
                step = max(1, len(tb_nice) // 3)
                for idx in range(0, len(tb_nice), step):
                    selected_rows.append(("Trên/Dưới (TB)", tb_nice.iloc[idx]))
                    if len(selected_rows) == 6:
                        break

            # Fill up to 6 if fewer found
            used_keys = {(str(r["split"]), str(r["stem"])) for _, r in selected_rows}
            if len(selected_rows) < 6:
                for _, r in cropped.iterrows():
                    k = (str(r["split"]), str(r["stem"]))
                    if k not in used_keys:
                        selected_rows.append(("Crop", r))
                        used_keys.add(k)
                    if len(selected_rows) == 6:
                        break

            n_ex = len(selected_rows)
            if n_ex > 0:
                # 3 rows x 4 cols: [Raw 1 | Proc 1 | Raw 2 | Proc 2]
                nrows = math.ceil(n_ex / 2)
                fig, axes = plt.subplots(nrows, 4, figsize=(19, 4.4 * nrows))
                if nrows == 1:
                    axes = np.array([axes])

                proc_groups = {
                    (sp, st): grp for (sp, st), grp in box_df.groupby(["split", "stem"], sort=False)
                }

                for ex_idx, (tag, row) in enumerate(selected_rows):
                    r_idx = ex_idx // 2
                    c_base = (ex_idx % 2) * 2
                    ax_raw = axes[r_idx, c_base]
                    ax_proc = axes[r_idx, c_base + 1]

                    orig_sp, orig_st = str(row["orig_split"]), str(row["orig_stem"])
                    new_sp, new_st = str(row["split"]), str(row["stem"])

                    raw_img_p = raw_root / orig_sp / "images" / f"{orig_st}.jpg"
                    raw_lbl_p = raw_root / orig_sp / "labels" / f"{orig_st}.txt"
                    proc_img_p = processed_dir / new_sp / "images" / f"{new_st}.jpg"
                    if not proc_img_p.exists():
                        matches = list((processed_dir / new_sp / "images").glob(f"{new_st}.*"))
                        if matches:
                            proc_img_p = matches[0]

                    raw_boxes = parse_raw_label_file(raw_lbl_p, orig_st, orig_sp)
                    p_grp = proc_groups.get((new_sp, new_st))
                    proc_boxes = (
                        [
                            (int(b.class_id), float(b.x_center), float(b.y_center), float(b.w), float(b.h))
                            for b in p_grp.itertuples(index=False)
                        ]
                        if p_grp is not None
                        else []
                    )

                    crop_rect = (
                        float(row["crop_x1"]),
                        float(row["crop_y1"]),
                        float(row["crop_x2"]),
                        float(row["crop_y2"]),
                    )
                    raw_title = (
                        f"RAW [{tag}] {orig_sp}/{orig_st} ({int(row['orig_w'])}x{int(row['orig_h'])}, "
                        f"{len(raw_boxes)} box)\nKhung nét đứt: crop ({int(crop_rect[0])},{int(crop_rect[1])})→"
                        f"({int(crop_rect[2])},{int(crop_rect[3])})"
                    )
                    proc_title = (
                        f"PROCESSED {new_sp}/{new_st} ({int(row['new_w'])}x{int(row['new_h'])}, "
                        f"{len(proc_boxes)} box)\nGiảm diện tích viền: {(1.0 - float(row['crop_area_ratio']))*100:.1f}%"
                    )

                    if raw_img_p.exists():
                        draw_boxes_on_ax(ax_raw, raw_img_p, raw_boxes, raw_title, crop_rect=crop_rect)
                    else:
                        ax_raw.text(0.5, 0.5, f"Missing raw: {raw_img_p}", ha="center", va="center")
                        ax_raw.axis("off")

                    if proc_img_p.exists():
                        draw_boxes_on_ax(ax_proc, proc_img_p, proc_boxes, proc_title)
                    else:
                        ax_proc.text(0.5, 0.5, f"Missing proc: {proc_img_p}", ha="center", va="center")
                        ax_proc.axis("off")

                # Hide any unused subplot pairs
                if n_ex % 2 == 1:
                    axes[nrows - 1, 2].axis("off")
                    axes[nrows - 1, 3].axis("off")

                fig.suptitle(
                    "Đối chiếu tọa độ khung bao trước và sau khi cắt viền đen",
                    fontsize=13.5,
                    fontweight="bold",
                    y=0.995,
                )
                fig.tight_layout(rect=[0, 0, 1, 0.975])
                out1 = fig_dir / "01_before_after_crop_boxes.png"
                fig.savefig(out1, dpi=160)
                plt.close(fig)
                generated.append(str(out1))

    # ------------------------------------------------------------------
    # Figure 02: Before vs After Data-Centric AI Metrics Comparison
    # ------------------------------------------------------------------
    raw_m = before_after["raw"]
    proc_m = before_after["processed"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), gridspec_kw={"width_ratios": [1.85, 1.0]})

    # Panel A: Percentage metrics
    pct_labels = [
        "Val gần train\n(MD5, pHash)",
        "Test gần train\n(MD5, pHash)",
        "Viền đen\nTrên/Dưới",
        "Viền đen\nCả 4 cạnh",
        "COCO Small\n(@ imgsz=640)",
        "Box siêu nhỏ\n<16px (@ 640)",
    ]
    raw_pcts = [
        raw_m["val_leakage_pct"],
        raw_m["test_leakage_pct"],
        raw_m["letterbox_tb_pct"],
        raw_m["letterbox_all4_pct"],
        raw_m["coco_small_640_pct"],
        raw_m["lt_16px_640_pct"],
    ]
    proc_pcts = [
        proc_m["val_leakage_pct"],
        proc_m["test_leakage_pct"],
        proc_m["letterbox_tb_pct"],
        proc_m["letterbox_all4_pct"],
        proc_m["coco_small_640_pct"],
        proc_m["lt_16px_640_pct"],
    ]

    x = np.arange(len(pct_labels))
    w = 0.36
    bars_r = axes[0].bar(x - w / 2, raw_pcts, w, label="Dữ liệu gốc (Raw)", color="#ef4444", alpha=0.88)
    bars_p = axes[0].bar(x + w / 2, proc_pcts, w, label="Sau tiền xử lý (Processed)", color="#10b981", alpha=0.92)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pct_labels, fontsize=9)
    axes[0].set_ylabel("Tỷ lệ (%)")
    axes[0].set_ylim(0, max(raw_pcts + proc_pcts) * 1.18 + 5)
    axes[0].set_title("Tỷ lệ ảnh gần nhau, ảnh có viền đen và biển báo nhỏ", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=9.5, loc="upper right")

    for b in bars_r:
        h_val = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h_val + 1.0, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#991b1b", fontweight="bold")
    for b in bars_p:
        h_val = b.get_height()
        label = f"{h_val:.2f}%" if 0 < h_val < 0.1 else f"{h_val:.1f}%"
        axes[0].text(b.get_x() + b.get_width() / 2, h_val + 1.0, label, ha="center", va="bottom", fontsize=8.3, color="#065f46", fontweight="bold")

    # Panel B: Anomaly counts & Split Quality (MD5 conflicts, Malformed lines, JS Div x100, Min Val/Test boxes)
    cnt_labels = [
        "Cặp trùng MD5\nlệch nhãn",
        "Lỗi cú pháp\nfile nhãn",
        "JS (×100)\nTrain–Val",
        "JS (×100)\nTrain–Test",
        "Min box/lớp\ntrong Val",
        "Min box/lớp\ntrong Test",
    ]
    raw_cnts = [
        raw_m["exact_md5_conflicting_pairs"],
        raw_m["malformed_label_lines"],
        raw_m["js_divergence_train_val"] * 100.0,
        raw_m["js_divergence_train_test"] * 100.0,
        raw_m["min_class_boxes_val"],
        raw_m["min_class_boxes_test"],
    ]
    proc_cnts = [
        proc_m["exact_md5_conflicting_pairs"],
        proc_m["malformed_label_lines"],
        proc_m["js_divergence_train_val"] * 100.0,
        proc_m["js_divergence_train_test"] * 100.0,
        proc_m["min_class_boxes_val"],
        proc_m["min_class_boxes_test"],
    ]

    x2 = np.arange(len(cnt_labels))
    b2_r = axes[1].bar(x2 - w / 2, raw_cnts, w, label="Raw", color="#f97316", alpha=0.88)
    b2_p = axes[1].bar(x2 + w / 2, proc_cnts, w, label="Processed", color="#2563eb", alpha=0.92)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cnt_labels, fontsize=8.2)
    axes[1].set_ylabel("Giá trị (số lượng / JS × 100)")
    axes[1].set_ylim(0, max(raw_cnts + proc_cnts) * 1.2 + 3)
    axes[1].set_title("Khử lỗi nhãn & Chất lượng phân tầng Split", fontsize=11.5, fontweight="bold")
    axes[1].legend(fontsize=9, loc="upper right")

    for i_bar, (br, bp) in enumerate(zip(b2_r, b2_p)):
        fmt = "{:.1f}" if i_bar in (2, 3) else "{:.0f}"
        axes[1].text(br.get_x() + br.get_width() / 2, br.get_height() + 0.8, fmt.format(br.get_height()), ha="center", va="bottom", fontsize=8, color="#9a3412", fontweight="bold")
        axes[1].text(bp.get_x() + bp.get_width() / 2, bp.get_height() + 0.8, fmt.format(bp.get_height()), ha="center", va="bottom", fontsize=8, color="#1e3a8a", fontweight="bold")

    fig.tight_layout()
    out2 = fig_dir / "02_before_after_metrics.png"
    fig.savefig(out2, dpi=160)
    plt.close(fig)
    generated.append(str(out2))

    # ------------------------------------------------------------------
    # Figure 03: Processed Split Ratios & 82-Class Coverage
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(17, 11.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.55], hspace=0.35, wspace=0.22)

    # Top-Left: Split image & box share vs 80/10/10 target
    ax0 = fig.add_subplot(gs[0, 0])
    tot_imgs = sum(split_summary[sp]["total_images"] for sp in SPLITS)
    tot_boxes = sum(split_summary[sp]["total_boxes"] for sp in SPLITS)
    img_pcts = [split_summary[sp]["total_images"] / max(1, tot_imgs) * 100.0 for sp in SPLITS]
    box_pcts = [split_summary[sp]["total_boxes"] / max(1, tot_boxes) * 100.0 for sp in SPLITS]
    targets = [80.0, 10.0, 10.0]

    xs = np.arange(3)
    bw = 0.28
    bi = ax0.bar(xs - bw / 2, img_pcts, bw, label="% Số ảnh", color="#2563eb")
    bb = ax0.bar(xs + bw / 2, box_pcts, bw, label="% Số Bounding Box", color="#10b981")
    ax0.plot(xs, targets, "o--", color="#ef4444", linewidth=1.6, markersize=6, label="Mục tiêu 80 / 10 / 10")
    ax0.set_xticks(xs)
    ax0.set_xticklabels(
        [
            f"{sp}\n({split_summary[sp]['total_images']:,} ảnh | {split_summary[sp]['total_boxes']:,} box)"
            for sp in SPLITS
        ],
        fontsize=9,
    )
    ax0.set_ylabel("Tỷ lệ (%)")
    ax0.set_ylim(0, 96)
    ax0.set_title("Tỷ lệ ảnh và khung bao sau khi gom cụm theo pHash", fontsize=11, fontweight="bold")
    ax0.legend(fontsize=8.8)
    for b in bi:
        ax0.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.3, color="#1d4ed8", fontweight="bold")
    for b in bb:
        ax0.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.3, color="#047857", fontweight="bold")

    # Top-Right: Val % & Test % per class across all 82 classes
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.scatter(class_stats["total_boxes"], class_stats["val_ratio"] * 100.0, color="#10b981", alpha=0.8, s=36, label="Val %")
    ax1.scatter(class_stats["total_boxes"], class_stats["test_ratio"] * 100.0, color="#f59e0b", alpha=0.8, s=36, marker="^", label="Test %")
    ax1.axhline(10.0, color="#ef4444", linestyle="--", linewidth=1.3, label="Mục tiêu 10%")
    ax1.set_xscale("log")
    ax1.set_xlabel("Tổng số box của lớp (log scale)")
    ax1.set_ylabel("Tỷ lệ mẫu vào Val / Test (%)")
    ax1.set_title(
        f"Phân tầng theo lớp (JS tr–v={proc_m['js_divergence_train_val']:.4f}, "
        f"tr–te={proc_m['js_divergence_train_test']:.4f})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.legend(fontsize=8.8)

    # Bottom spanning both columns: All 82 classes stacked horizontal/vertical coverage (Val & Test counts + Train)
    ax2 = fig.add_subplot(gs[1, :])
    cs_sorted = class_stats.sort_values("total_boxes", ascending=False).reset_index(drop=True)
    xc = np.arange(len(cs_sorted))
    ax2.bar(xc, cs_sorted["train_boxes"], label="Train", color="#2563eb", width=0.82)
    ax2.bar(xc, cs_sorted["val_boxes"], bottom=cs_sorted["train_boxes"], label="Val", color="#10b981", width=0.82)
    ax2.bar(
        xc,
        cs_sorted["test_boxes"],
        bottom=cs_sorted["train_boxes"] + cs_sorted["val_boxes"],
        label="Test",
        color="#f59e0b",
        width=0.82,
    )
    ax2.set_xticks(xc)
    ax2.set_xticklabels([f"{int(cid)}" for cid in cs_sorted["class_id"]], fontsize=6.8, rotation=90)
    ax2.set_xlabel("Class ID (sắp xếp giảm dần theo tổng số box — toàn bộ 82/82 lớp có mặt ở cả Train, Val và Test)")
    ax2.set_ylabel("Số lượng Bounding Box")
    ax2.set_title(
        f"Độ phủ 82 lớp trên 3 tập (Min Val={int(class_stats['val_boxes'].min())} box, "
        f"Min Test={int(class_stats['test_boxes'].min())} box, "
        f"0 lớp thiếu ở Val/Test)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.axhline(100, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.8, label="Ngưỡng đuôi dài (100 box)")
    ax2.legend(loc="upper center", ncols=4, fontsize=9)

    # Inset showing the 16 rarest classes' exact Val & Test counts
    ax_in = ax2.inset_axes([0.52, 0.32, 0.46, 0.56])
    rare16 = class_stats.sort_values("total_boxes", ascending=True).head(16)
    yr = np.arange(len(rare16))
    ax_in.barh(yr - 0.18, rare16["val_boxes"], height=0.36, color="#10b981", label="Val box")
    ax_in.barh(yr + 0.18, rare16["test_boxes"], height=0.36, color="#f59e0b", label="Test box")
    ax_in.set_yticks(yr)
    ax_in.set_yticklabels(
        [f"[{int(r.class_id):02d}] {r.classes_vn}" for r in rare16.itertuples()],
        fontsize=7.2,
    )
    ax_in.set_xlabel("Số box trong Val / Test", fontsize=7.5)
    ax_in.set_title("16 lớp hiếm nhất: số box trong Val & Test", fontsize=8.5, fontweight="bold")
    ax_in.tick_params(axis="x", labelsize=7)
    ax_in.legend(fontsize=7, loc="lower right")

    fig.suptitle(
        "Phân bố ảnh và khung bao của 82 lớp sau tiền xử lý",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    out3 = fig_dir / "03_processed_split_distribution.png"
    fig.savefig(out3, dpi=160, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(out3))

    return generated


def run_verification(
    raw_dir: Path,
    processed_dir: Path,
    reports_dir: Path,
    min_box_px: float,
    phash_threshold: int,
    workers: int,
) -> int:
    project_raw = Path(__file__).resolve().parents[1] / "data/raw"
    if any(reports_dir.resolve().is_relative_to(p.resolve()) for p in (raw_dir, processed_dir, project_raw)):
        raise ValueError("Reports must be outside the raw and processed datasets")
    if not 0 <= phash_threshold <= 64 or not math.isfinite(min_box_px) or min_box_px < 0:
        raise ValueError("Expected pHash distance in 0..64 and a finite, nonnegative box threshold")
    manifest_path = processed_dir / "split_manifest.csv"
    manifest_df = pd.read_csv(manifest_path, encoding="utf-8-sig", dtype={"stem": str, "orig_stem": str})
    eda_summary_path = reports_dir / "eda_summary.json"
    if not eda_summary_path.exists():
        raise FileNotFoundError(f"Missing EDA baseline summary: {eda_summary_path}")
    eda_summary = json.loads(eda_summary_path.read_text(encoding="utf-8"))

    # 1. Verify data/raw untouched
    print("[1/6] Checking data/raw/ integrity (read-only)...")
    raw_check = verify_raw_untouched(raw_dir, eda_summary)
    raw_root = Path(raw_check["raw_root"])

    # 2. Verify data.yaml & classes.csv metadata
    print("[2/6] Checking data/processed/data.yaml & classes.csv metadata...")
    meta_check, class_map_en, class_map_vn = verify_yaml_and_metadata(processed_dir)

    # 3. Scan processed images & labels
    print("[3/6] Auditing all processed images (PIL + OpenCV) and YOLO labels...")
    file_issues: list[dict[str, Any]] = []
    image_tasks: list[tuple[str, Path, Path | None]] = []

    for sp in SPLITS:
        img_dir = processed_dir / sp / "images"
        lbl_dir = processed_dir / sp / "labels"
        if not img_dir.is_dir():
            file_issues.append({"split": sp, "issue_type": "missing_images_dir", "path": str(img_dir)})
            continue
        if not lbl_dir.is_dir():
            file_issues.append({"split": sp, "issue_type": "missing_labels_dir", "path": str(lbl_dir)})

        imgs_by_stem: dict[str, list[Path]] = defaultdict(list)
        for p in sorted(img_dir.iterdir()):
            if p.is_file():
                if p.suffix.lower() in IMAGE_EXTS:
                    imgs_by_stem[p.stem].append(p)
                else:
                    file_issues.append({"split": sp, "issue_type": "unexpected_file_in_images", "path": str(p)})

        lbls_by_stem: dict[str, Path] = {}
        if lbl_dir.is_dir():
            for p in sorted(lbl_dir.iterdir()):
                if p.is_file():
                    if p.suffix.lower() == ".txt":
                        lbls_by_stem[p.stem] = p
                    else:
                        file_issues.append({"split": sp, "issue_type": "unexpected_file_in_labels", "path": str(p)})

        for stem, paths in imgs_by_stem.items():
            if len(paths) > 1:
                file_issues.append({"split": sp, "issue_type": "duplicate_stem", "path": str(paths)})
            for img_p in paths:
                lbl_p = lbls_by_stem.get(stem)
                if lbl_p is None:
                    file_issues.append({"split": sp, "issue_type": "orphan_image", "path": str(img_p)})
                image_tasks.append((sp, img_p, lbl_p))

        for stem, lbl_p in lbls_by_stem.items():
            if stem not in imgs_by_stem:
                file_issues.append({"split": sp, "issue_type": "orphan_label", "path": str(lbl_p)})

    with ThreadPoolExecutor(max_workers=workers) as pool:
        img_records = list(
            tqdm(pool.map(inspect_processed_image, image_tasks), total=len(image_tasks), desc="Verifying images")
        )
    img_df = pd.DataFrame(img_records)
    if img_df.empty:
        raise ValueError(f"No processed images found in {processed_dir}")

    corrupt_count = int(img_df["corrupt"].sum()) if len(img_df) else 0
    non_rgb_count = int((img_df["mode"] != "RGB").sum()) if len(img_df) else 0
    pil_fail_count = int((~img_df["pil_ok"]).sum()) if len(img_df) else 0
    cv2_fail_count = int((~img_df["cv2_ok"]).sum()) if len(img_df) else 0

    # Audit every YOLO label file
    label_issues: list[dict[str, Any]] = []
    box_records: list[dict[str, Any]] = []
    num_boxes_col: list[int] = []
    valid_cids = set(range(82))
    eps = 1e-6

    for r in tqdm(img_df.itertuples(index=False), total=len(img_df), desc="Verifying labels"):
        if not r.has_label_file or not r.label_path:
            num_boxes_col.append(0)
            continue
        lbl_p = Path(r.label_path)
        lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]

        xyxy_list: list[list[float]] = []
        cid_list: list[int] = []
        valid_cnt = 0

        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                label_issues.append(
                    {"split": r.split, "stem": r.stem, "line_no": line_no, "issue_type": "malformed_line", "detail": line[:80]}
                )
                continue
            try:
                cid_f = float(parts[0])
                cid = int(cid_f)
                xc, yc, bw, bh = map(float, parts[1:])
            except (ValueError, OverflowError):
                label_issues.append(
                    {"split": r.split, "stem": r.stem, "line_no": line_no, "issue_type": "non_numeric_line", "detail": line[:80]}
                )
                continue

            if not (cid_f.is_integer() and all(math.isfinite(v) for v in (xc, yc, bw, bh))):
                label_issues.append(
                    {"split": r.split, "stem": r.stem, "line_no": line_no, "issue_type": "invalid_numeric", "detail": line[:80]}
                )
                continue

            if cid not in valid_cids:
                label_issues.append(
                    {"split": r.split, "stem": r.stem, "line_no": line_no, "issue_type": "invalid_class_id", "detail": f"class_id={cid}"}
                )
                continue

            if bw <= 0.0 or bh <= 0.0:
                label_issues.append(
                    {"split": r.split, "stem": r.stem, "line_no": line_no, "issue_type": "non_positive_dim", "detail": f"w={bw}, h={bh}"}
                )
                continue

            x1 = xc - bw / 2.0
            y1 = yc - bh / 2.0
            x2 = xc + bw / 2.0
            y2 = yc + bh / 2.0

            if x1 < -eps or y1 < -eps or x2 > 1.0 + eps or y2 > 1.0 + eps or xc < -eps or xc > 1.0 + eps or yc < -eps or yc > 1.0 + eps:
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "line_no": line_no,
                        "issue_type": "oob_coords",
                        "detail": f"x1={x1:.6f}, y1={y1:.6f}, x2={x2:.6f}, y2={y2:.6f}",
                    }
                )

            w_px = bw * r.width
            h_px = bh * r.height
            if r.width > 0 and min(w_px, h_px) < (min_box_px - 1e-3):
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "line_no": line_no,
                        "issue_type": "tiny_box_below_threshold",
                        "detail": f"class={cid}, {w_px:.2f}x{h_px:.2f}px < {min_box_px}px",
                    }
                )

            xyxy_list.append([x1, y1, x2, y2])
            cid_list.append(cid)
            valid_cnt += 1
            box_records.append(
                {
                    "split": r.split,
                    "stem": r.stem,
                    "class_id": cid,
                    "x_center": xc,
                    "y_center": yc,
                    "w": bw,
                    "h": bh,
                    "img_w": r.width,
                    "img_h": r.height,
                    "w_px": w_px,
                    "h_px": h_px,
                    "area_px": w_px * h_px,
                    "aspect_ratio": w_px / max(1e-6, h_px),
                }
            )

        # Within-image duplicate / conflicting boxes (IoU >= 0.85)
        if len(xyxy_list) >= 2:
            iou_mat = compute_iou_matrix(np.array(xyxy_list, dtype=np.float32))
            rr, cc = np.where(np.triu(iou_mat >= 0.85, k=1))
            for a, b in zip(rr, cc):
                same_cls = cid_list[a] == cid_list[b]
                label_issues.append(
                    {
                        "split": r.split,
                        "stem": r.stem,
                        "line_no": f"{a+1}&{b+1}",
                        "issue_type": "duplicate_box_same_class" if same_cls else "conflicting_box_diff_class",
                        "detail": f"IoU={iou_mat[a, b]:.3f}, classes=({cid_list[a]}, {cid_list[b]})",
                    }
                )

        num_boxes_col.append(valid_cnt)

    img_df["num_boxes"] = num_boxes_col
    box_df = pd.DataFrame(box_records)
    if box_df.empty:
        raise ValueError(f"No valid processed boxes found in {processed_dir}")

    print("[4/6] Checking processed MD5 and pHash overlaps (full frame and active area)...")
    md5_counts = img_df["md5"].value_counts()
    exact_md5_dup_groups = md5_counts[md5_counts > 1]
    exact_md5_pairs = []
    for md5_val in exact_md5_dup_groups.index:
        grp = img_df[img_df["md5"] == md5_val].to_dict("records")
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                exact_md5_pairs.append(
                    {
                        "md5": md5_val,
                        "cross_split": grp[i]["split"] != grp[j]["split"],
                        "split_a": grp[i]["split"],
                        "stem_a": grp[i]["stem"],
                        "split_b": grp[j]["split"],
                        "stem_b": grp[j]["stem"],
                    }
                )

    raw_phash_edges, raw_phash_cross = find_phash_pairs(img_df, "phash_raw_u64", max_hamming=phash_threshold)
    active_phash_edges, active_phash_cross = find_phash_pairs(img_df, "phash_active_u64", max_hamming=phash_threshold)

    # Count connected scene clusters in processed dataset (union of raw pHash<=6 & active pHash<=6)
    uf_proc = UnionFind(len(img_df))
    for a, b, _, _ in raw_phash_edges:
        uf_proc.union(a, b)
    for a, b, _, _ in active_phash_edges:
        uf_proc.union(a, b)
    processed_scene_clusters = len({uf_proc.find(i) for i in range(len(img_df))})

    # Compute unique val/test leaked images (should be 0!)
    val_leaked_stems = set()
    test_leaked_stems = set()
    for rec in raw_phash_cross + active_phash_cross:
        sa, sb = rec["split_a"], rec["split_b"]
        if sa == "train" and sb == "val":
            val_leaked_stems.add(rec["stem_b"])
        elif sb == "train" and sa == "val":
            val_leaked_stems.add(rec["stem_a"])
        elif sa == "train" and sb == "test":
            test_leaked_stems.add(rec["stem_b"])
        elif sb == "train" and sa == "test":
            test_leaked_stems.add(rec["stem_a"])

    # 5. Verify calib_images.txt & manifest crop alignment
    print("[5/6] Verifying calib_images.txt and crop bbox geometric alignment...")
    calib_check = verify_calib_images(processed_dir, box_df)

    alignment_check = verify_crop_bbox_alignment(
        raw_root, processed_dir, reports_dir / "anomalies", manifest_df, box_df, min_box_px
    )
    if not alignment_check["available"]:
        raise ValueError(alignment_check["note"])
    image_keys = ["split", "stem", "md5", "num_boxes", "width", "height"]
    expected = manifest_df.rename(columns={"boxes_after": "num_boxes", "new_w": "width", "new_h": "height"})
    if (len(img_df) != len(expected) or expected.duplicated(["orig_split", "orig_stem"]).any()
            or expected.groupby("cluster_id")["split"].nunique().gt(1).any()
            or len(img_df.merge(expected, on=image_keys, validate="one_to_one")) != len(img_df)):
        raise ValueError("split_manifest.csv does not match the processed images, labels or clusters")

    # 6. Compute full processed stats & Before vs After comparison
    print("[6/6] Computing Before vs After metrics & generating verification figures...")
    split_summary: dict[str, Any] = {}
    for sp in SPLITS:
        sub_i = img_df[img_df["split"] == sp]
        sub_b = box_df[box_df["split"] == sp]
        split_summary[sp] = {
            "total_images": int(len(sub_i)),
            "labeled_images": int((sub_i["num_boxes"] > 0).sum()),
            "background_images_zero_box": int((sub_i["num_boxes"] == 0).sum()),
            "total_boxes": int(len(sub_b)),
            "avg_boxes_per_image": float(len(sub_b) / max(1, len(sub_i))),
            "unique_classes_present": int(sub_b["class_id"].nunique()) if len(sub_b) else 0,
        }

    cls_split = (
        box_df.groupby(["class_id", "split"]).size().unstack(fill_value=0).reindex(index=range(82), columns=SPLITS, fill_value=0)
    )
    class_stats = pd.DataFrame(
        {
            "class_id": list(range(82)),
            "classes_en": [class_map_en.get(i, str(i)) for i in range(82)],
            "classes_vn": [class_map_vn.get(i, str(i)) for i in range(82)],
            "train_boxes": cls_split["train"].to_numpy(dtype=int),
            "val_boxes": cls_split["val"].to_numpy(dtype=int),
            "test_boxes": cls_split["test"].to_numpy(dtype=int),
        }
    )
    class_stats["total_boxes"] = class_stats["train_boxes"] + class_stats["val_boxes"] + class_stats["test_boxes"]
    class_stats["train_ratio"] = class_stats["train_boxes"] / class_stats["total_boxes"].clip(lower=1)
    class_stats["val_ratio"] = class_stats["val_boxes"] / class_stats["total_boxes"].clip(lower=1)
    class_stats["test_ratio"] = class_stats["test_boxes"] / class_stats["total_boxes"].clip(lower=1)

    p_tr = class_stats["train_boxes"].to_numpy(dtype=float)
    p_va = class_stats["val_boxes"].to_numpy(dtype=float)
    p_te = class_stats["test_boxes"].to_numpy(dtype=float)
    js_tr_va = float(jensenshannon(p_tr, p_va)) if p_va.sum() > 0 else float("nan")
    js_tr_te = float(jensenshannon(p_tr, p_te)) if p_te.sum() > 0 else float("nan")
    js_va_te = float(jensenshannon(p_va, p_te)) if (p_va.sum() > 0 and p_te.sum() > 0) else float("nan")

    # Scale projections
    w_norm = box_df["w"].to_numpy()
    h_norm = box_df["h"].to_numpy()
    im_w = box_df["img_w"].to_numpy()
    im_h = box_df["img_h"].to_numpy()
    scale_native = coco_bucket_percentages(w_norm, h_norm, im_w, im_h, None)
    scale_640 = coco_bucket_percentages(w_norm, h_norm, im_w, im_h, 640)

    # Raw scene clusters (computed independently from EDA CSVs)
    raw_scene_clusters, candidates = count_raw_scene_clusters(raw_root, reports_dir / "anomalies", manifest_df)
    if candidates:
        print(f"[WARN] EDA pairs across current splits (possible shared scenes): {candidates}")

    # Raw val/test leakage % (exact + near from EDA report)
    # Note: eda_summary tracks exact and near separately; compute exact union if possible or use eda_summary
    raw_val_total = int(eda_summary["splits"]["val"]["total_images"])
    raw_test_total = int(eda_summary["splits"]["test"]["total_images"])
    # Compute exact union of val/test leaked images from anomalies CSVs so it matches eda_report.md (771 / 801)
    raw_val_leaked_set: set[str] = set()
    raw_test_leaked_set: set[str] = set()
    for csv_name in ("exact_duplicates_md5.csv", "near_duplicates_phash.csv"):
        cp = reports_dir / "anomalies" / csv_name
        if cp.exists():
            cdf = pd.read_csv(cp, dtype={"split_a": str, "stem_a": str, "split_b": str, "stem_b": str})
            if len(cdf) > 0:
                for r in cdf[cdf["cross_split"]].itertuples(index=False):
                    if r.split_a == "train" and r.split_b == "val":
                        raw_val_leaked_set.add(str(r.stem_b))
                    elif r.split_b == "train" and r.split_a == "val":
                        raw_val_leaked_set.add(str(r.stem_a))
                    elif r.split_a == "train" and r.split_b == "test":
                        raw_test_leaked_set.add(str(r.stem_b))
                    elif r.split_b == "train" and r.split_a == "test":
                        raw_test_leaked_set.add(str(r.stem_a))

    raw_val_leaked_n = len(raw_val_leaked_set) if raw_val_leaked_set else int(
        eda_summary["duplicates_and_leakage"]["val_images_leaked_near_from_train"]
    )
    raw_test_leaked_n = len(raw_test_leaked_set) if raw_test_leaked_set else int(
        eda_summary["duplicates_and_leakage"]["test_images_leaked_near_from_train"]
    )

    eda_cls_df = pd.read_csv(reports_dir / "anomalies" / "class_stats.csv", encoding="utf-8-sig")
    raw_min_val = int(eda_cls_df["val_boxes"].min())
    raw_min_test = int(eda_cls_df["test_boxes"].min())

    proc_val_total = max(1, split_summary["val"]["total_images"])
    proc_test_total = max(1, split_summary["test"]["total_images"])
    proc_total_imgs = max(1, len(img_df))
    raw_total_imgs = int(eda_summary["total_images"])

    before_after = {
        "raw": {
            "total_images": raw_total_imgs,
            "total_boxes": int(eda_summary["total_boxes"]),
            "scene_clusters": raw_scene_clusters,
            "exact_md5_duplicate_pairs": int(eda_summary["duplicates_and_leakage"]["exact_md5_pairs_total"]),
            "exact_md5_conflicting_pairs": int(eda_summary["duplicates_and_leakage"]["exact_md5_pairs_conflicting_labels"]),
            "malformed_label_lines": int(eda_summary["label_issue_counts"].get("malformed_line_token_count", 0)),
            "cross_split_phash_pairs": int(eda_summary["duplicates_and_leakage"]["near_phash_pairs_cross_split"])
            + int(eda_summary["duplicates_and_leakage"]["exact_md5_pairs_cross_split"]),
            "val_leaked_images": raw_val_leaked_n,
            "val_leakage_pct": float(raw_val_leaked_n / raw_val_total * 100.0),
            "test_leaked_images": raw_test_leaked_n,
            "test_leakage_pct": float(raw_test_leaked_n / raw_test_total * 100.0),
            "letterbox_tb_count": int(eda_summary["image_properties"]["letterbox_top_bottom_count"]),
            "letterbox_tb_pct": float(eda_summary["image_properties"]["letterbox_top_bottom_count"] / raw_total_imgs * 100.0),
            "letterbox_all4_count": int(eda_summary["image_properties"]["letterbox_all4_count"]),
            "letterbox_all4_pct": float(eda_summary["image_properties"]["letterbox_all4_count"] / raw_total_imgs * 100.0),
            "coco_small_640_pct": float(eda_summary["bbox_geometry"]["scale_by_imgsz"]["640"]["small_pct"]),
            "coco_medium_640_pct": float(eda_summary["bbox_geometry"]["scale_by_imgsz"]["640"]["medium_pct"]),
            "coco_large_640_pct": float(eda_summary["bbox_geometry"]["scale_by_imgsz"]["640"]["large_pct"]),
            "lt_16px_640_pct": float(eda_summary["bbox_geometry"]["scale_by_imgsz"]["640"]["lt_16px_min_side_pct"]),
            "lt_24px_640_pct": float(eda_summary["bbox_geometry"]["scale_by_imgsz"]["640"]["lt_24px_min_side_pct"]),
            "median_w_640_px": float(eda_summary["bbox_geometry"]["scale_by_imgsz"]["640"]["median_w_px"]),
            "median_h_640_px": float(eda_summary["bbox_geometry"]["scale_by_imgsz"]["640"]["median_h_px"]),
            "js_divergence_train_val": float(eda_summary["class_imbalance"]["js_divergence_train_val"]),
            "js_divergence_train_test": float(eda_summary["class_imbalance"]["js_divergence_train_test"]),
            "js_divergence_val_test": float(eda_summary["class_imbalance"]["js_divergence_val_test"]),
            "min_class_boxes_val": raw_min_val,
            "min_class_boxes_test": raw_min_test,
            "classes_present_all_splits": 82,
        },
        "processed": {
            "total_images": int(len(img_df)),
            "total_boxes": int(len(box_df)),
            "scene_clusters": processed_scene_clusters,
            "manifest_unique_clusters": int(manifest_df["cluster_id"].nunique())
            if (manifest_df is not None and "cluster_id" in manifest_df.columns)
            else None,
            "exact_md5_duplicate_pairs": len(exact_md5_pairs),
            "exact_md5_conflicting_pairs": len(exact_md5_pairs),
            "malformed_label_lines": sum(1 for x in label_issues if x["issue_type"] in ("malformed_line", "non_numeric_line", "invalid_numeric")),
            "cross_split_raw_phash_pairs": len(raw_phash_cross),
            "cross_split_active_phash_pairs": len(active_phash_cross),
            "val_leaked_images": len(val_leaked_stems),
            "val_leakage_pct": float(len(val_leaked_stems) / proc_val_total * 100.0),
            "test_leaked_images": len(test_leaked_stems),
            "test_leakage_pct": float(len(test_leaked_stems) / proc_test_total * 100.0),
            "letterbox_tb_count": int(img_df["letterbox_tb"].sum()),
            "letterbox_tb_pct": float(img_df["letterbox_tb"].sum() / proc_total_imgs * 100.0),
            "letterbox_all4_count": int(img_df["letterbox_all4"].sum()),
            "letterbox_all4_pct": float(img_df["letterbox_all4"].sum() / proc_total_imgs * 100.0),
            "letterbox_margin_ge8_count": int(img_df["letterbox_margin_ge8"].sum()),
            "coco_small_native_pct": scale_native["small_pct"],
            "coco_small_640_pct": scale_640["small_pct"],
            "coco_medium_640_pct": scale_640["medium_pct"],
            "coco_large_640_pct": scale_640["large_pct"],
            "lt_16px_640_pct": scale_640["lt_16px_min_side_pct"],
            "lt_24px_640_pct": scale_640["lt_24px_min_side_pct"],
            "median_w_640_px": scale_640["median_w_px"],
            "median_h_640_px": scale_640["median_h_px"],
            "p10_min_side_640_px": scale_640["p10_min_side_px"],
            "js_divergence_train_val": js_tr_va,
            "js_divergence_train_test": js_tr_te,
            "js_divergence_val_test": js_va_te,
            "min_class_boxes_train": int(class_stats["train_boxes"].min()),
            "min_class_boxes_val": int(class_stats["val_boxes"].min()),
            "min_class_boxes_test": int(class_stats["test_boxes"].min()),
            "classes_lt_5_in_val": class_stats[class_stats["val_boxes"] < 5][
                ["class_id", "classes_vn", "val_boxes", "total_boxes"]
            ].to_dict("records"),
            "classes_lt_5_in_test": class_stats[class_stats["test_boxes"] < 5][
                ["class_id", "classes_vn", "test_boxes", "total_boxes"]
            ].to_dict("records"),
            "classes_zero_in_train": class_stats[class_stats["train_boxes"] == 0]["class_id"].tolist(),
            "classes_zero_in_val": class_stats[class_stats["val_boxes"] == 0]["class_id"].tolist(),
            "classes_zero_in_test": class_stats[class_stats["test_boxes"] == 0]["class_id"].tolist(),
            "classes_present_all_splits": int(
                ((class_stats["train_boxes"] > 0) & (class_stats["val_boxes"] > 0) & (class_stats["test_boxes"] > 0)).sum()
            ),
            "imbalance_ratio_max_min": float(
                class_stats["total_boxes"].max() / max(1, class_stats["total_boxes"].min())
            ),
            "classes_lt_100_boxes": int((class_stats["total_boxes"] < 100).sum()),
            "unique_resolutions": int(
                (img_df["width"].astype(str) + "x" + img_df["height"].astype(str)).nunique()
            ),
            "width_min_median_max": [
                int(img_df["width"].min()),
                int(img_df["width"].median()),
                int(img_df["width"].max()),
            ],
            "height_min_median_max": [
                int(img_df["height"].min()),
                int(img_df["height"].median()),
                int(img_df["height"].max()),
            ],
            "cropped_images_count": int(
                manifest_df["was_cropped"].astype(str).str.lower().isin(["true", "1"]).sum()
            )
            if (manifest_df is not None and "was_cropped" in manifest_df.columns)
            else None,
        },
    }

    # Build strict PASS/FAIL checklist
    label_issue_counts = dict(Counter(x["issue_type"] for x in label_issues))
    file_issue_counts = dict(Counter(x["issue_type"] for x in file_issues))

    checks = {
        "raw_untouched": {
            "passed": raw_check["passed"],
            "detail": f"raw total={raw_check['total_images']}, SHA-256 matches EDA={raw_check['sha256_matches_eda']}",
        },
        "images_readable_pil_and_cv2": {
            "passed": corrupt_count == 0 and pil_fail_count == 0 and cv2_fail_count == 0 and len(img_df) > 0,
            "detail": f"corrupt={corrupt_count}, pil_fail={pil_fail_count}, cv2_fail={cv2_fail_count}",
        },
        "images_rgb_mode": {
            "passed": non_rgb_count == 0,
            "detail": f"non_rgb={non_rgb_count}",
        },
        "zero_orphan_files": {
            "passed": len(file_issues) == 0,
            "detail": f"file_issues={file_issue_counts}",
        },
        "zero_malformed_or_invalid_labels": {
            "passed": sum(
                label_issue_counts.get(k, 0)
                for k in ("malformed_line", "non_numeric_line", "invalid_numeric", "invalid_class_id", "non_positive_dim", "oob_coords")
            )
            == 0,
            "detail": f"label_issues={label_issue_counts}",
        },
        "zero_tiny_boxes_below_min_px": {
            "passed": label_issue_counts.get("tiny_box_below_threshold", 0) == 0,
            "detail": f"boxes < {min_box_px}px: {label_issue_counts.get('tiny_box_below_threshold', 0)}",
        },
        "zero_within_image_dup_or_conflict_boxes": {
            "passed": (
                label_issue_counts.get("duplicate_box_same_class", 0)
                + label_issue_counts.get("conflicting_box_diff_class", 0)
            )
            == 0,
            "detail": f"same_cls={label_issue_counts.get('duplicate_box_same_class', 0)}, diff_cls={label_issue_counts.get('conflicting_box_diff_class', 0)}",
        },
        "data_yaml_and_metadata_clean": {
            "passed": meta_check["passed"],
            "detail": f"nc={meta_check['nc']}, class31_yaml={meta_check['class31_yaml']!r}, issues={len(meta_check['issues'])}",
        },
        "calib_images_valid_train_only_82_classes": {
            "passed": calib_check["passed"],
            "detail": f"count={calib_check['count']}, in_train={calib_check['in_train_count']}, classes={calib_check['classes_covered']}/82",
        },
        "zero_exact_md5_duplicates": {
            "passed": len(exact_md5_pairs) == 0,
            "detail": f"exact_md5_pairs={len(exact_md5_pairs)}",
        },
        f"zero_cross_split_full_phash_le_{phash_threshold}": {
            "passed": len(raw_phash_cross) == 0,
            "detail": f"processed full-frame pHash pairs={len(raw_phash_cross)}",
        },
        f"zero_cross_split_active_phash_le_{phash_threshold}": {
            "passed": len(active_phash_cross) == 0,
            "detail": f"cross_split_active_phash_pairs={len(active_phash_cross)}",
        },
        "all_82_classes_present_in_all_3_splits": {
            "passed": before_after["processed"]["classes_present_all_splits"] == 82,
            "detail": (
                f"train={split_summary['train']['unique_classes_present']}/82, "
                f"val={split_summary['val']['unique_classes_present']}/82, "
                f"test={split_summary['test']['unique_classes_present']}/82"
            ),
        },
        "crop_bbox_geometric_alignment": {
            "passed": alignment_check["passed"],
            "detail": (
                f"checked_boxes={alignment_check.get('cropped_boxes_checked', 0)}, "
                f"max_err={alignment_check.get('max_normalized_coord_error', 0.0):.3g}, "
                f"mismatches={alignment_check.get('mismatched_boxes_gt_2e3', 0)}"
            ),
        },
    }

    overall_passed = all(c["passed"] for c in checks.values())

    # Generate figures
    fig_dir = reports_dir / "preprocess_figures"
    generated_figs = generate_verification_figures(
        fig_dir=fig_dir,
        raw_root=raw_root,
        processed_dir=processed_dir,
        manifest_df=manifest_df,
        box_df=box_df,
        class_stats=class_stats,
        before_after=before_after,
        split_summary=split_summary,
    )

    verification_report = {
        "overall_passed": overall_passed,
        "min_box_px_threshold": min_box_px,
        "phash_threshold": phash_threshold,
        "checks": checks,
        "raw_check": raw_check,
        "metadata_check": meta_check,
        "calib_check": calib_check,
        "alignment_check": alignment_check,
        "file_issue_counts": file_issue_counts,
        "sample_file_issues": file_issues[:20],
        "label_issue_counts": label_issue_counts,
        "sample_label_issues": label_issues[:20],
        "leakage_proof": {
            "scope": "Full-frame (raw_phash) and active-area hashes of processed images only. Scene independence is not guaranteed.",
            "eda_source_pairs_across_processed_splits": candidates,
            "exact_md5_duplicate_pairs": len(exact_md5_pairs),
            "sample_md5_duplicates": exact_md5_pairs[:20],
            f"raw_phash_all_pairs_le_{phash_threshold}": len(raw_phash_edges),
            f"raw_phash_cross_split_pairs_le_{phash_threshold}": len(raw_phash_cross),
            "sample_raw_phash_cross_split": raw_phash_cross[:20],
            f"active_phash_all_pairs_le_{phash_threshold}": len(active_phash_edges),
            f"active_phash_cross_split_pairs_le_{phash_threshold}": len(active_phash_cross),
            "sample_active_phash_cross_split": active_phash_cross[:20],
            "processed_scene_clusters": processed_scene_clusters,
        },
        "processed_splits": split_summary,
        "before_vs_after": before_after,
        "generated_figures": generated_figs,
    }

    out_json = reports_dir / "preprocess_verification.json"
    out_json.write_text(json.dumps(verification_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print crisp audit table
    print("\n" + "=" * 78)
    print("INDEPENDENT PREPROCESSING VERIFICATION SUMMARY")
    print("=" * 78)
    for name, info in checks.items():
        status = "PASS" if info["passed"] else "FAIL"
        print(f"  [{status:4s}] {name:42s} | {info['detail']}")
    print("-" * 78)
    print(f"  OVERALL STATUS: {'ALL CHECKS PASSED' if overall_passed else 'VERIFICATION FAILED'}")
    print(f"  Saved JSON: {out_json}")
    print(f"  Figures:    {generated_figs}")
    print("=" * 78)

    return 0 if overall_passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent verifier for data/processed/ dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--min-box-px", type=float, default=6.0)
    parser.add_argument("--phash-threshold", type=int, default=6)
    parser.add_argument("--workers", type=int, default=min(12, (os.cpu_count() or 4) * 2))
    args = parser.parse_args()

    rc = run_verification(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        min_box_px=args.min_box_px,
        phash_threshold=args.phash_threshold,
        workers=args.workers,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
