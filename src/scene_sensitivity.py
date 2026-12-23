"""Sensitivity to raw pHash neighbours. Never reassign images or use test labels to build groups."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO

from benchmark_cpu import evaluate_runner_coco
from evaluate import build_coco_gt, resolve_split_dirs, run_coco_eval
from inference_pipeline import ROOT_DIR, build_cpu_runner

DATA = ROOT_DIR / "data/processed"
OUT = ROOT_DIR / "reports/scene_review"


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def scene_groups():
    records = {(r["orig_split"], r["orig_stem"]): r for r in read_rows(DATA / "split_manifest.csv")}
    test = {r["stem"]: r["cluster_id"] for r in records.values() if r["split"] == "test"}
    edges = defaultdict(set)
    adjacent = set()
    pairs = []
    for pair in read_rows(ROOT_DIR / "reports/anomalies/near_duplicates_phash.csv"):
        a, b = [records.get((pair["split_" + k], pair["stem_" + k])) for k in "ab"]
        if not a or not b or int(pair["hamming_dist"]) > 6:
            continue
        edges[a["cluster_id"]].add(b["cluster_id"])
        edges[b["cluster_id"]].add(a["cluster_id"])
        if a["split"] == b["split"]:
            continue
        pairs.append((a["split"], a["stem"] + ".jpg", b["split"], b["stem"] + ".jpg", pair["hamming_dist"]))
        adjacent.update(r["stem"] for r in (a, b) if r["split"] == "test")

    # Follow raw edges between processed clusters, including chains through other test images.
    seen = {r["cluster_id"] for r in records.values() if r["split"] != "test"}
    stack = list(seen)
    while stack:
        for neighbour in edges[stack.pop()]:
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    groups = {"full": set(test), "direct": set(test) - adjacent,
              "component": {s for s, cluster in test.items() if cluster not in seen}}
    assert groups["component"] <= groups["direct"] <= groups["full"] and groups["component"]
    OUT.mkdir(parents=True, exist_ok=True)
    for key in ("direct", "component"):
        (OUT / f"test_{key}.txt").write_text("".join(f"test/images/{s}.jpg\n" for s in sorted(groups[key])), encoding="utf-8")
    pd.DataFrame(pairs, columns=["split_a", "image_a", "split_b", "image_b", "raw_hamming"]).to_csv(
        OUT / "candidates.csv", index=False)
    return groups


def main():
    groups = scene_groups()
    images, labels, names = resolve_split_dirs(DATA / "data.yaml", "test")
    paths = sorted(images.glob("*.jpg"))
    if {p.stem for p in paths} != groups["full"]:
        raise ValueError("Test image inventory differs from split_manifest.csv")
    gt, meta, street, cropped = build_coco_gt(paths, labels, names)
    counts = Counter(a["category_id"] for a in gt["annotations"])
    coco = COCO()
    coco.dataset = gt
    coco.createIndex()
    rows = []
    for model, level in [("yolo26n", "pytorch_fp32"), ("yolo26n", "openvino_int8"),
                         ("yolo26n_pa1v2_p2p5", "openvino_int8")]:
        runner, _ = build_cpu_runner(model, level)
        predictions = []
        evaluate_runner_coco(runner, model, paths, names, coco, counts, meta, street, cropped, detections=predictions)
        for key, stems in groups.items():
            ids = [i for i, p in enumerate(paths, 1) if p.stem in stems]
            stats, evaluation = run_coco_eval(coco, predictions, img_ids=ids)
            precision = evaluation.eval["precision"][:, :, :, 0, -1]
            if key == "full":
                baseline = precision
            # Restrict the comparison to categories represented in the subset.
            mask = (precision >= 0).any(axis=(0, 1))
            matching = baseline[:, :, mask]
            rows.append(dict(model=model, level=level, subset=key, images=len(ids),
                             boxes=len(coco.getAnnIds(imgIds=ids)), classes=int(mask.sum()),
                             missing_ids=" ".join(map(str, np.flatnonzero(~mask))),
                             **{k: stats[k] for k in ["mAP50", "mAP50_95", "AP_S", "AR_small"]},
                             full_same_classes_mAP50=matching[0][matching[0] >= 0].mean(),
                             full_same_classes_mAP50_95=matching[matching >= 0].mean()))
            print(model, level, key, len(ids), rows[-1]["mAP50"], flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
