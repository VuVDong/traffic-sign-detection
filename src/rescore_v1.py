"""Paired V1 test scores. Keep both label trees and the historical benchmark intact."""
import hashlib
import json
from collections import Counter
from datetime import datetime

from pycocotools.coco import COCO

from benchmark_cpu import evaluate_runner_coco
from evaluate import build_coco_gt, resolve_split_dirs, run_coco_eval
from inference_pipeline import ROOT_DIR, build_cpu_runner


def main():
    data = ROOT_DIR / "data/processed"
    overlay = ROOT_DIR / "data/generalization/v2/20261223/duyet_031350Z/test/labels"
    expected = {
        "0759": "4913f5b70997a307a9ec49e66fcef2b8f3d75b03b1278b9c79bcf06b4b6a56d4",
        "6367": "259e8b76b5871ccf5364df3683ae5aaccfc10c8136771a6aa7e50a26532caba6",
    }
    hashes = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in overlay.glob("*.txt")}
    if hashes != expected:
        raise ValueError("Reviewed label inputs differ from the December 23 snapshot")
    images, labels, names = resolve_split_dirs(data / "data.yaml", "test")
    paths = sorted(images.glob("*.jpg"))
    assert len(paths) == 1013 and len(names) == 82
    gt, meta, street, cropped = build_coco_gt(paths, labels, names)
    counts = Counter(a["category_id"] for a in gt["annotations"])
    coco = COCO()
    coco.dataset = gt
    coco.createIndex()
    runner, _ = build_cpu_runner("yolo26n", "openvino_int8")
    predictions = []
    baseline = evaluate_runner_coco(runner, "V1", paths, names, coco, counts, meta, street, cropped,
                                    detections=predictions)
    out = ROOT_DIR / "reports/acceptance_20261223" / datetime.now().strftime("rescore_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    raw = json.dumps(predictions, separators=(",", ":")).encode()
    (out / "predictions.json").write_bytes(raw)
    results = {}
    for stage in ("original", "0759", "6367"):
        if stage != "original":
            path = images / (stage + ".jpg")
            image_id = paths.index(path) + 1
            revised = build_coco_gt([path], overlay, names)[0]["annotations"]
            old = [a for a in gt["annotations"] if a["image_id"] == image_id]
            if stage == "0759":
                assert old[5]["category_id"] == 9 and revised[5]["category_id"] == 12
                old[5]["category_id"] = 12
            else:
                assert len(old) == 2 and [a["category_id"] for a in revised] == [7, 18, 12, 8]
                for a in revised[2:]:
                    gt["annotations"].append(dict(a, image_id=image_id, id=len(gt["annotations"]) + 1))
                    old.append(gt["annotations"][-1])
            assert [(a["category_id"], a["bbox"]) for a in old] == [(a["category_id"], a["bbox"]) for a in revised]
            coco.createIndex()
        stats, _ = run_coco_eval(coco, predictions)
        results[stage] = dict(boxes=len(coco.anns), **stats)
        print(stage, len(coco.anns), stats["mAP50"], stats["mAP50_95"], flush=True)
    assert round(results["original"]["mAP50"], 4) == baseline["mAP50"]
    assert results["6367"]["boxes"] == results["original"]["boxes"] + 2
    record = dict(images=len(paths), detections=len(predictions), labels=hashes,
                  predictions_sha256=hashlib.sha256(raw).hexdigest(), scores=results)
    (out / "scores.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
