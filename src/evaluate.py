"""Independent COCO & Traffic-Sign Domain Evaluator (pycocotools).

Evaluates any trained YOLO11 / YOLO26 checkpoint on the processed split
(`test` or `val`) of `data/processed/`, producing all KPI metrics required by
`GEMINI.md` and `traffic_sign_detection.md`:
  1. Overall COCO metrics (projected cleanly to imgsz=640 scale for apples-to-apples AP_S):
     - mAP@50, mAP@50-95, AP75
     - AP_S (<32^2 px), AP_M (32^2-96^2 px), AP_L (>=96^2 px)
     - AR@100 overall & AR_small (<32^2 px)
  2. Subgroup Macro Metrics (AP@50, AP@50-95, AR@100):
     - 16 Long-Tail classes (<100 raw boxes)
     - 20 Flip-Sensitive directional / odd-even classes
  3. Domain-Stratified Evaluation:
     - Real street scenes vs cropped single-sign scenes (max bbox norm_area > 0.25)

Outputs:
  - reports/eval/<exp_name>_<split>_metrics.json
  - reports/eval/<exp_name>_<split>_per_class.csv
  - reports/eval/leaderboard.csv (auto-updated)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from augmentations import (
    CROPPED_DOMINANT_CLASS_IDS,
    FLIP_SENSITIVE_CLASS_IDS,
    LONG_TAIL_CLASS_IDS,
)

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path, dict[int, str]]:
    cfg = load_yaml(data_yaml)
    root = Path(cfg.get("path") or ".")
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    img_dir = root / cfg[split]
    lbl_dir = img_dir.parent / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(f"Expected images in {img_dir} and labels in {lbl_dir}")
    raw_names = cfg["names"]
    if isinstance(raw_names, list):
        names = {i: str(n) for i, n in enumerate(raw_names)}
    else:
        names = {int(k): str(v) for k, v in raw_names.items()}
    if not names or set(names) != set(range(int(cfg.get("nc", len(names))))):
        raise ValueError(f"Class IDs in {data_yaml} must cover 0..nc-1")
    return img_dir, lbl_dir, names


def build_coco_gt(
    img_paths: list[Path],
    lbl_dir: Path,
    names: dict[int, str],
    eval_imgsz: int = 640,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], set[int], set[int]]:
    """Build COCO ground-truth dict scaled to letterbox eval_imgsz (640) so AP_S matches imgsz=640."""
    if not img_paths or eval_imgsz <= 0:
        raise ValueError("COCO evaluation requires images and a positive image size")
    images = []
    annotations = []
    categories = [{"id": cid, "name": cname} for cid, cname in sorted(names.items())]
    img_meta: dict[int, dict[str, Any]] = {}
    street_img_ids: set[int] = set()
    cropped_img_ids: set[int] = set()

    ann_id = 1
    for img_id, img_p in enumerate(img_paths, start=1):
        # Ultralytics patches PIL.Image.open to auto-install HEIF support on any unknown input.
        data = np.fromfile(img_p, dtype=np.uint8)
        try:
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except cv2.error as exc:
            raise OSError(f"Cannot decode evaluation image {img_p}: {exc}") from exc
        if image is None:
            raise OSError(f"Cannot decode evaluation image {img_p}")
        h_orig, w_orig = image.shape[:2]
        scale = eval_imgsz / max(w_orig, h_orig)
        w_eval = w_orig * scale
        h_eval = h_orig * scale

        images.append(
            {
                "id": img_id,
                "file_name": img_p.name,
                "width": w_eval,
                "height": h_eval,
            }
        )
        img_meta[img_id] = {
            "path": img_p,
            "w_orig": w_orig,
            "h_orig": h_orig,
            "scale": scale,
        }

        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        max_norm_area = 0.0
        has_cropped_dom = False
        for line_no, line in enumerate(lbl_p.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                cls, *coords = line.split()
                cid = int(cls)
                xc, yc, bw, bh = map(float, coords)
            except ValueError as exc:
                raise ValueError(f"Invalid YOLO label at {lbl_p}:{line_no}") from exc
            # Normalized labels are rounded to six decimals at export.
            if not (cid in names and 0 < bw <= 1 and 0 < bh <= 1
                    and bw / 2 - 1e-6 <= xc <= 1 - bw / 2 + 1e-6
                    and bh / 2 - 1e-6 <= yc <= 1 - bh / 2 + 1e-6):
                raise ValueError(f"Invalid class or bounding box at {lbl_p}:{line_no}")
            norm_area = bw * bh
            max_norm_area = max(max_norm_area, norm_area)
            if cid in CROPPED_DOMINANT_CLASS_IDS and norm_area > 0.15:
                has_cropped_dom = True

            bw_px = bw * w_eval
            bh_px = bh * h_eval
            x1 = (xc - bw / 2.0) * w_eval
            y1 = (yc - bh / 2.0) * h_eval
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": [x1, y1, bw_px, bh_px],
                    "area": bw_px * bh_px,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        if max_norm_area > 0.25 or has_cropped_dom:
            cropped_img_ids.add(img_id)
        else:
            street_img_ids.add(img_id)

    gt_dict = {"images": images, "annotations": annotations, "categories": categories}
    return gt_dict, img_meta, street_img_ids, cropped_img_ids


def run_coco_eval(
    gt_coco: COCO,
    dt_list: list[dict[str, Any]],
    img_ids: list[int] | None = None,
) -> tuple[dict[str, float], COCOeval | None]:
    """Run COCOeval silently and return standard 12 COCO stats."""
    if not dt_list:
        return {
            "mAP50_95": 0.0,
            "mAP50": 0.0,
            "AP75": 0.0,
            "AP_S": 0.0,
            "AP_M": 0.0,
            "AP_L": 0.0,
            "AR_1": 0.0,
            "AR_10": 0.0,
            "AR_100": 0.0,
            "AR_small": 0.0,
            "AR_medium": 0.0,
            "AR_large": 0.0,
        }, None

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dt_coco = gt_coco.loadRes(dt_list)
        ce = COCOeval(gt_coco, dt_coco, iouType="bbox")
        if img_ids is not None:
            ce.params.imgIds = img_ids
        ce.evaluate()
        ce.accumulate()
        ce.summarize()

    s = ce.stats
    return {
        "mAP50_95": float(s[0]),
        "mAP50": float(s[1]),
        "AP75": float(s[2]),
        "AP_S": float(s[3]),
        "AP_M": float(s[4]),
        "AP_L": float(s[5]),
        "AR_1": float(s[6]),
        "AR_10": float(s[7]),
        "AR_100": float(s[8]),
        "AR_small": float(s[9]),
        "AR_medium": float(s[10]),
        "AR_large": float(s[11]),
    }, ce


def extract_per_class_metrics(ce: COCOeval | None, names: dict[int, str], gt_counts: dict[int, int]) -> pd.DataFrame:
    """Extract per-class AP@50-95, AP@50, and AR@100 from COCOeval precision/recall tensors."""
    rows = []
    if ce is None or ce.eval is None:
        for cid, cname in sorted(names.items()):
            rows.append(
                {
                    "class_id": cid,
                    "name": cname,
                    "gt_boxes": gt_counts.get(cid, 0),
                    "AP50_95": 0.0,
                    "AP50": 0.0,
                    "AR100": 0.0,
                    "is_long_tail": cid in LONG_TAIL_CLASS_IDS,
                    "is_flip_sensitive": cid in FLIP_SENSITIVE_CLASS_IDS,
                }
            )
        return pd.DataFrame(rows)

    # precision shape: [T, R, K, A, M]; recall shape: [T, K, A, M]
    # area index 0 = 'all', maxDets index 2 = 100; iou index 0 = 0.50
    prec = ce.eval["precision"]
    rec = ce.eval["recall"]
    cat_ids = ce.params.catIds

    for k_idx, cid in enumerate(cat_ids):
        p_all = prec[:, :, k_idx, 0, 2]
        p_50 = prec[0, :, k_idx, 0, 2]
        r_all = rec[:, k_idx, 0, 2]

        ap50_95 = float(np.mean(p_all[p_all > -1])) if np.any(p_all > -1) else float("nan")
        ap50 = float(np.mean(p_50[p_50 > -1])) if np.any(p_50 > -1) else float("nan")
        ar100 = float(np.mean(r_all[r_all > -1])) if np.any(r_all > -1) else float("nan")
        rows.append(
            {
                "class_id": int(cid),
                "name": names.get(int(cid), str(cid)),
                "gt_boxes": gt_counts.get(int(cid), 0),
                "AP50_95": ap50_95,
                "AP50": ap50,
                "AR100": ar100,
                "is_long_tail": int(cid) in LONG_TAIL_CLASS_IDS,
                "is_flip_sensitive": int(cid) in FLIP_SENSITIVE_CLASS_IDS,
            }
        )
    return pd.DataFrame(rows)


def update_leaderboard(lb_path: Path, row: dict[str, Any]) -> None:
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])
    if lb_path.exists():
        old_df = pd.read_csv(lb_path)
        mask = (old_df["exp_name"] == row["exp_name"]) & (old_df["split"] == row["split"])
        old_df = old_df[~mask]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df["_raw"] = out_df["exp_name"].str.contains("ablation_raw_data", regex=False)
    out_df = out_df.sort_values(["split", "_raw", "mAP50_95"], ascending=[True, True, False]).drop(columns="_raw")
    pending = lb_path.with_suffix(".csv.tmp")
    out_df.to_csv(pending, index=False, encoding="utf-8-sig")
    pending.replace(lb_path)


def resolve_weights_path(weights_arg: Path) -> Path:
    """Resolve --weights whether pointing to a .pt file or a checkpoint/run directory."""
    if weights_arg.is_dir():
        candidates = (
            weights_arg / "best.pt",
            weights_arg / "weights" / "best.pt",
            weights_arg / "last.pt",
            weights_arg / "weights" / "last.pt",
        )
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"No checkpoint (.pt) found in directory: {weights_arg} "
            "(checked best.pt, weights/best.pt, last.pt, weights/last.pt)"
        )
    if not weights_arg.is_file() or weights_arg.suffix.lower() != ".pt":
        raise FileNotFoundError(f"Weights not found: {weights_arg}")
    return weights_arg


def infer_exp_name(weights_path: Path) -> str:
    """Derive a clean experiment name from runs/train/<exp>/weights/best.pt or ckpt/<group>/<exp>/best.pt."""
    if weights_path.parent.name.lower() == "weights":
        return weights_path.parent.parent.name
    if weights_path.stem.lower() in {"best", "last"}:
        return weights_path.parent.name
    return weights_path.stem


def discover_ckpt_weights(ckpt_root: Path) -> list[Path]:
    """Find trained best.pt (or fallback last.pt) checkpoints inside ckpt/main and ckpt/ablation."""
    found: list[Path] = []
    for group in ("main", "ablation"):
        group_dir = ckpt_root / group
        if not group_dir.exists():
            continue
        for entry in sorted(group_dir.iterdir()):
            if entry.is_dir():
                for cand in (entry / "best.pt", entry / "weights" / "best.pt", entry / "last.pt"):
                    if cand.exists():
                        found.append(cand)
                        break
            elif entry.is_file() and entry.suffix.lower() == ".pt":
                found.append(entry)
    return found


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO checkpoint with full COCO & subgroup metrics.")
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to trained .pt weights or checkpoint directory (e.g. ckpt/main/yolo11n_processed_640)",
    )
    target_group.add_argument(
        "--all-ckpt",
        action="store_true",
        help="Evaluate all trained checkpoints found under --ckpt-dir (main/ and ablation/)",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("ckpt"),
        help="Root checkpoint directory scanned by --all-ckpt (default: ckpt)",
    )
    parser.add_argument("--data", type=Path, default=Path("data/processed/data.yaml"), help="Path to data.yaml")
    parser.add_argument("--split", type=str, default="test", choices=("val", "test"), help="Split to evaluate")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment label override (single --weights mode)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference & COCO scale image size")
    parser.add_argument("--batch", type=int, default=16, help="Inference batch size")
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold for mAP eval")
    parser.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold for one-to-many predictions")
    parser.add_argument("--max-det", type=int, default=300, help="Max detections per image")
    parser.add_argument("--device", type=str, default=None, help="Device: '0' or 'cpu'")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/eval"), help="Output directory")
    args = parser.parse_args()
    if min(args.imgsz, args.batch, args.max_det) <= 0 or not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        parser.error("imgsz, batch and max-det must be positive, conf and iou must be in [0,1]")
    if args.exp_name and (Path(args.exp_name).name != args.exp_name or args.exp_name in (".", "..")):
        parser.error("--exp-name must be a single name without directories")
    root = Path(__file__).resolve().parents[1]
    if any(args.out_dir.resolve().is_relative_to(p.resolve()) for p in (root / "data/raw", root / "ckpt")):
        parser.error("Evaluation outputs must be outside raw data and checkpoints")
    return args


def evaluate_checkpoint(
    weights_path: Path,
    exp_name: str,
    args: argparse.Namespace,
    device: str,
    img_paths: list[Path],
    names: dict[int, str],
    gt_coco: COCO,
    gt_dict: dict[str, Any],
    gt_counts: dict[int, int],
    img_meta: dict[int, dict[str, Any]],
    street_ids: set[int],
    cropped_ids: set[int],
) -> dict[str, Any]:
    from ultralytics import YOLO, __version__

    model = YOLO(str(weights_path))
    model_size_mb = weights_path.stat().st_size / (1024**2)
    print(f"Running inference with {weights_path} ({model_size_mb:.2f} MiB) on device={device}...")

    detections: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for start in tqdm(range(0, len(img_paths), args.batch), desc=f"Evaluating {exp_name} ({args.split})"):
        batch_paths = img_paths[start : start + args.batch]
        preds = model.predict(
            source=[str(p) for p in batch_paths],
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            nms=None,  # Request external NMS and record the actual head after inference.
            max_det=args.max_det,
            device=device,
            verbose=False,
        )
        if len(preds) != len(batch_paths):
            raise RuntimeError(f"Missing predictions in {exp_name} batch starting at image {start + 1}")
        for offset, res in enumerate(preds):
            img_id = start + offset + 1
            scale = img_meta[img_id]["scale"]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            clss = res.boxes.cls.detach().cpu().numpy().astype(int)
            for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
                bw = max(0.0, (x2 - x1) * scale)
                bh = max(0.0, (y2 - y1) * scale)
                detections.append(
                    {
                        "image_id": img_id,
                        "category_id": int(cid),
                        "bbox": [float(x1 * scale), float(y1 * scale), float(bw), float(bh)],
                        "score": float(sc),
                    }
                )
    elapsed_sec = time.perf_counter() - t0

    overall_stats, ce_overall = run_coco_eval(gt_coco, detections)
    street_stats, _ = run_coco_eval(gt_coco, detections, img_ids=sorted(street_ids)) if street_ids else ({}, None)
    cropped_stats, _ = run_coco_eval(gt_coco, detections, img_ids=sorted(cropped_ids)) if cropped_ids else ({}, None)

    per_class_df = extract_per_class_metrics(ce_overall, names, gt_counts)

    def subgroup_summary(df_sub: pd.DataFrame) -> dict[str, float]:
        return {
            "num_classes": int(len(df_sub)),
            "macro_mAP50": float(df_sub["AP50"].mean(skipna=True)),
            "macro_mAP50_95": float(df_sub["AP50_95"].mean(skipna=True)),
            "macro_AR100": float(df_sub["AR100"].mean(skipna=True)),
        }

    long_tail_summary = subgroup_summary(per_class_df[per_class_df["is_long_tail"]])
    flip_sens_summary = subgroup_summary(per_class_df[per_class_df["is_flip_sensitive"]])

    head = "one2one" if model.predictor.model.end2end else "one2many"
    summary = {
        "exp_name": exp_name,
        "weights": str(weights_path.resolve()),
        "weights_size_mb": round(model_size_mb, 2),
        "split": args.split,
        "num_images": len(img_paths),
        "num_gt_boxes": len(gt_dict["annotations"]),
        "num_detections": len(detections),
        "eval_imgsz": args.imgsz,
        "head": head,
        "ultralytics_version": __version__,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "device": device,
        "eval_elapsed_sec": round(elapsed_sec, 2),
        "overall": overall_stats,
        "subgroups": {
            "long_tail_16": long_tail_summary,
            "flip_sensitive_20": flip_sens_summary,
        },
        "domain_breakdown": {
            "street_scenes": {"num_images": len(street_ids), **street_stats},
            "cropped_single_sign": {"num_images": len(cropped_ids), **cropped_stats},
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"{exp_name}_{args.split}_metrics.json"
    csv_path = args.out_dir / f"{exp_name}_{args.split}_per_class.csv"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    per_class_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    leaderboard = args.out_dir / ("leaderboard.csv" if args.split == "test" else "leaderboard_val.csv")
    update_leaderboard(
        leaderboard,
        {
            "exp_name": exp_name,
            "split": args.split,
            "weights_mb": round(model_size_mb, 2),
            "mAP50": round(overall_stats["mAP50"], 4),
            "mAP50_95": round(overall_stats["mAP50_95"], 4),
            "AP_S": round(overall_stats["AP_S"], 4),
            "AR_small": round(overall_stats["AR_small"], 4),
            "AP_M": round(overall_stats["AP_M"], 4),
            "AP_L": round(overall_stats["AP_L"], 4),
            "long_tail_mAP50": round(long_tail_summary["macro_mAP50"], 4),
            "flip_sens_mAP50": round(flip_sens_summary["macro_mAP50"], 4),
            "street_mAP50": round(street_stats.get("mAP50", 0.0), 4),
            "cropped_mAP50": round(cropped_stats.get("mAP50", 0.0), 4),
        },
    )

    print(f"\n=== EVALUATION SUMMARY: {exp_name} ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved metrics JSON : {json_path}")
    print(f"Saved per-class CSV: {csv_path}")
    print(f"Updated leaderboard: {leaderboard}")
    return summary


def main() -> None:
    args = parse_args()

    if args.all_ckpt:
        targets = [(p, infer_exp_name(p)) for p in discover_ckpt_weights(args.ckpt_dir)]
        if not targets:
            raise FileNotFoundError(
                f"No trained checkpoints (.pt) found under {args.ckpt_dir / 'main'} or {args.ckpt_dir / 'ablation'}"
            )
    else:
        weights_path = resolve_weights_path(args.weights)
        exp_name = args.exp_name or infer_exp_name(weights_path)
        targets = [(weights_path, exp_name)]

    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")

    img_dir, lbl_dir, names = resolve_split_dirs(args.data, args.split)
    img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not img_paths:
        raise RuntimeError(f"No images found in {img_dir}")

    print(f"Building COCO GT ({len(img_paths):,} images from {args.split}, scaled to imgsz={args.imgsz})...")
    gt_dict, img_meta, street_ids, cropped_ids = build_coco_gt(img_paths, lbl_dir, names, eval_imgsz=args.imgsz)
    gt_counts: dict[int, int] = {}
    for ann in gt_dict["annotations"]:
        gt_counts[ann["category_id"]] = gt_counts.get(ann["category_id"], 0) + 1

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt_coco = COCO()
        gt_coco.dataset = gt_dict
        gt_coco.createIndex()

    for weights_path, exp_name in targets:
        evaluate_checkpoint(
            weights_path=weights_path,
            exp_name=exp_name,
            args=args,
            device=device,
            img_paths=img_paths,
            names=names,
            gt_coco=gt_coco,
            gt_dict=gt_dict,
            gt_counts=gt_counts,
            img_meta=img_meta,
            street_ids=street_ids,
            cropped_ids=cropped_ids,
        )


if __name__ == "__main__":
    main()
