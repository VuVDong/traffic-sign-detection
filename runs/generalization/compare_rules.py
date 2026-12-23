"""Compare fixed postprocessing rules on the two development samples in one detector pass."""
import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path("src").resolve()))
from evaluate_dashcam import COURSE_DATA, DATA, LIGHTS, images, load_sample, score
from inference_pipeline import ProducerConsumerPipeline, load_export_manifest
from sign_verifier import load_verifier, patch

OUT = Path("runs/generalization")
CONF = .275


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--contrast", action="store_true", help="Evaluate the contrast verifier separately")
    args = parser.parse_args()
    variants = ("contrast",) if args.contrast else ("templates", "review")
    path = OUT / (args.name + ("_contrast" if args.contrast else "") + "_dev_rules.csv")
    if path.exists():
        raise FileExistsError(path)
    manifest = load_export_manifest(OUT / "export" / args.name / "export_manifest.json")
    model = ProducerConsumerPipeline(args.name, "openvino_int8", CONF**2, queue_size=1,
                                     num_requests=4, manifest=manifest)
    results = []
    for folder in (COURSE_DATA, DATA):
        frames, labels = load_sample(folder)
        crops, rows = [], []
        stream = model.stream_frames(images(frames, folder))
        for j, result in enumerate(stream):
            assert j == result.frame_idx
            for box, c, s in zip(result.boxes, result.class_ids, result.scores):
                if c not in LIGHTS and min(box[2:] - box[:2]) >= 3:
                    crops.append(patch(result.frame_bgr, box))
                    rows.append((frames[j]["image"], box, c, s))
        assert j + 1 == len(frames)
        for variant in variants:
            classifier = load_verifier((OUT / f"verifier_{variant}/classifier.xml").resolve())
            probs = np.concatenate([classifier([np.stack(crops[k:k+64])])[0] for k in range(0, len(crops), 64)])
            assert probs.shape == (len(rows), 83) and np.isfinite(probs).all()
            for rule in ("original", "nms", "reclassify"):
                pred = {name: [] for name in labels}
                for (name, box, c, s), p in zip(rows, probs):
                    guess = int(p.argmax())
                    if rule == "reclassify" and p[guess] >= .8 and guess < 82 and guess not in LIGHTS:
                        c = guess
                    value = float(np.sqrt(s * p[c]))
                    if value >= CONF:
                        pred[name].append([*box.tolist(), int(c), value])
                if rule != "original":
                    for name, boxes in pred.items():
                        if len(boxes) > 1:
                            rects = [[x, y, r-x, b-y] for x, y, r, b, _, _ in boxes]
                            keep = cv2.dnn.NMSBoxes(rects, [d[5] for d in boxes], 0., .5)
                            pred[name] = [boxes[k] for k in np.asarray(keep).ravel()]
                stats = score(list(labels), labels, pred, False, conf=CONF)
                print(folder.name, variant, rule, stats["hit_tracks"], stats["tp"], stats["fp"])
                keys = ("hit_tracks", "tracks", "tp", "fp", "fn", "precision", "recall")
                results.append(dict(sample=folder.name, verifier=variant, rule=rule, conf=CONF,
                                    **{k: stats[k] for k in keys}))
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
