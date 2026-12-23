"""Score the unchanged 1,013 test images twice, changing only the 18 flagged speed labels in memory."""
import argparse
import csv
from pathlib import Path
import sys

import cv2
from pycocotools.coco import COCO

sys.path.insert(0, str(Path("src").resolve()))
from evaluate import build_coco_gt, resolve_split_dirs, run_coco_eval
from inference_pipeline import load_export_manifest, ProducerConsumerPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    images, labels, names = resolve_split_dirs(Path("data/processed/data.yaml"), "test")
    paths = sorted(images.glob("*.jpg"))
    gt, meta, _, _ = build_coco_gt(paths, labels, names, eval_imgsz=640)
    assert len(paths) == 1013 and len(names) == 82
    with Path("reports/scene_review/speed_sensitivity.csv").open(encoding="utf-8-sig") as f:
        changes = {r["stem"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    assert len(changes) == 18
    targets = []
    for stem, change in changes.items():
        lines = (labels / (stem + ".txt")).read_text().splitlines()
        index = int(change["row"]) - 1
        boxes = [a for a in gt["annotations"] if meta[a["image_id"]]["path"].stem == stem]
        assert len(lines) == len(boxes) and 0 <= index < len(lines) and lines[index] == change["annotation"]
        assert boxes[index]["category_id"] == int(change["class_id"])
        targets.append((boxes[index], int(change["proposed_class_id"])))
    pipe = ProducerConsumerPipeline(args.model, "openvino_int8", .001, queue_size=1, num_requests=4,
                                    manifest=load_export_manifest(args.manifest))
    results = pipe.stream_frames(cv2.imread(str(p)) for p in paths)
    detections = []
    n = 0
    for n, result in enumerate(results, 1):
        assert result.frame_idx == n-1
        scale = meta[n]["scale"]
        for (x, y, right, bottom), score, c in zip(result.boxes, result.scores, result.class_ids):
            detections.append(dict(image_id=n, category_id=int(c), score=float(score),
                                   bbox=[float(d)*scale for d in (x, y, right-x, bottom-y)]))
    assert n == len(paths)
    rows = []
    for protocol in ("original", "speed_review_18"):
        if protocol != "original":
            for ann, category_id in targets:
                ann["category_id"] = category_id
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        stats, _ = run_coco_eval(coco, detections)
        rows.append(dict(model=args.model, protocol=protocol, frames=n,
                         detections=len(detections), **{k: stats[k] for k in ("mAP50", "mAP50_95", "AP_S", "AR_small")}))
        print(rows[-1])
    with args.out.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
