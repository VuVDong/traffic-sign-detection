"""Evaluate the night clips or the driving course separately. See reports/dashcam_report.md."""
import argparse
import csv
import hashlib
from collections import Counter

import cv2
import numpy as np
import pandas as pd
from pycocotools.coco import COCO

from error_analysis import box_iou_matrix
from evaluate import run_coco_eval
from inference_pipeline import ROOT_DIR, SHORT_QUEUE_REQUESTS, ProducerConsumerPipeline

DATA = ROOT_DIR / "data/dashcam_eval"
COURSE_DATA = ROOT_DIR / "data/course_eval"
ROAD_DATA = ROOT_DIR / "data/roadbuddy_eval"
ROAD_TEST = ROOT_DIR / "data/roadbuddy_test_eval"
CONF = 0.25
LIGHTS = {54, 55}


def load_sample(data=DATA):
    public = data.resolve() in (ROAD_DATA, ROAD_TEST)
    with (data / ("reviewed_frames.csv" if public else "frames.csv")).open(encoding="utf-8-sig") as f:
        frames = list(csv.DictReader(f))
    labels = {row["image"]: [] for row in frames}
    counts = Counter(row["video"] for row in frames)
    clips, size = (1, 156) if data.resolve() == COURSE_DATA else (6, 28)
    if public:
        clips, size = (25 if data.resolve() == ROAD_TEST else 29), 7
        validate_routes(frames)
    if len(labels) != len(frames) or len(counts) != clips or set(counts.values()) != {size}:
        raise ValueError(f"Expected {size} unique frames per clip for {clips} clips")
    tracks = {}
    with (data / "review.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            c, x, y, r, b = (int(row[k]) for k in ("class_id", "x1", "y1", "x2", "y2"))
            if not (-2 <= c < 82 and c not in LIGHTS and 0 <= x < r <= 1280 and 0 <= y < b <= 720):
                raise ValueError(row)
            name, track = row["image"], row["track"]
            if public:
                key = (name.split("_")[0], c)
                if not track or tracks.setdefault(track, key) != key or any(t == track for t, _ in labels[name]):
                    raise ValueError(f"Inconsistent track {row}")
            labels[name].append((track, [x, y, r, b, c]))
    return frames, labels


def validate_routes(frames):
    seen = set()
    clips = {}
    for row in frames:
        clip = row["image"].split("_")[0]
        j = int(row["frame_index_0"])
        key = (row["video"], row["source"], row["group"])
        if (row["group"] not in {"day", "night", "wet_road", "bright_sky"}
                or clips.setdefault(clip, key) != key or j not in range(7)
                or row["image"] != f"{clip}_{j}.png" or row["image_sha256"] in seen
                or int(row["min_phash_distance"]) <= 6):
            raise ValueError(f"Unexpected or duplicate frame {row}")
        seen.add(row["image_sha256"])
    if len(clips) != len({r["video"] for r in frames}):
        raise ValueError("Repeated source clip")


def images(frames, folder=DATA):
    for row in frames:
        path = folder / "images" / row["image"]
        if path.parent.resolve() != (folder / "images").resolve():
            raise ValueError(path)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Changed image {path}")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (720, 1280, 3):
            raise ValueError(path)
        yield image


def predict(frames, level, folder=DATA, *, model="yolo26n", tiled=False, manifest=None):
    opts = dict(queue_size=1, num_requests=SHORT_QUEUE_REQUESTS.get(model, 4)) if level == "openvino_int8" else {}
    pipe = ProducerConsumerPipeline(model, level, conf_thres=0.001, tiled=tiled, manifest=manifest, **opts)
    predictions = {}
    for result in pipe.stream_frames(images(frames, folder)):
        if result.frame_idx != len(predictions):
            raise RuntimeError("Frames out of order")
        name = frames[result.frame_idx]["image"]
        predictions[name] = np.column_stack((result.boxes, result.class_ids, result.scores)).tolist()
    if len(predictions) != len(frames):
        raise RuntimeError("Incomplete inference")
    return predictions


def score(names, labels, predictions, localization, *, conf=CONF, small=False):
    """References are xyxy + ID. Predictions append confidence. -1 unknown, -2 outside taxonomy."""
    annotations, detections, tracks = [], [], []
    ignored = outside = unknown = 0
    for idx, name in enumerate(names, 1):
        refs = np.asarray([box for _, box in labels[name]]).reshape(-1, 5)
        tracks.extend((name.split("_")[0], track) for track, box in labels[name]
                      if localization or box[4] >= 0)
        pred = np.asarray(predictions[name]).reshape(-1, 6)
        pred = pred[~np.isin(pred[:, 4], list(LIGHTS))]
        uncertain = refs[:, 4] == -1
        unknown += int(uncertain.sum())
        outside += int((refs[:, 4] == -2).sum())
        if not localization:
            # Keep confusions on out-of-taxonomy signs and give known boxes priority over masks.
            hits = box_iou_matrix(pred[:, :4], refs[:, :4]) >= 0.5
            mask = hits[:, uncertain].any(axis=1) & ~hits[:, ~uncertain].any(axis=1)
            ignored += int((pred[mask, 5] >= conf).sum())
            pred = pred[~mask]
            refs = refs[refs[:, 4] >= 0]
        for x, y, r, b, c in refs:
            annotations.append(dict(id=len(annotations) + 1, image_id=idx, iscrowd=0,
                                    category_id=1 if localization else int(c) + 1,
                                    bbox=[x, y, r - x, b - y], area=(r - x) * (b - y)))
        for x, y, r, b, c, prob in pred:
            detections.append(dict(image_id=idx, category_id=1 if localization else int(c) + 1,
                                   bbox=[x, y, r - x, b - y], score=prob))

    gt = COCO()
    categories = {item["category_id"] for item in annotations + detections}
    gt.dataset = dict(images=[dict(id=i + 1) for i in range(len(names))],
                      annotations=annotations, categories=[dict(id=c) for c in sorted(categories)])
    gt.createIndex()
    metrics, ev = run_coco_eval(gt, detections)
    # Reuse COCO's one-to-one matches at IoU 0.50, all areas, including negative images.
    matched = []
    # At the common 640 reference width, 64 px in a 1280 frame correspond to 32 px.
    small_ids = {a["id"] for a in annotations if a["area"] < 64**2} if small else None
    found = sum(1 for d in detections if d["score"] >= conf
                and (not small or d["bbox"][2] * d["bbox"][3] < 64**2))
    if ev is not None:
        for img in ev.evalImgs:
            if img and img["aRng"] == ev.params.areaRng[0]:
                for prob, match, det in zip(img["dtScores"], img["dtMatches"][0], img["dtIds"]):
                    if prob < conf or not match:
                        continue
                    if small:
                        # Matched detections inherit the reference size. Unmatched ones keep their own.
                        found += int(match in small_ids) - int(ev.cocoDt.anns[det]["area"] < 64**2)
                        if match not in small_ids:
                            continue
                    matched.append(tracks[int(match) - 1])
    tp = len(matched)
    if small:
        tracks = [tracks[i - 1] for i in small_ids]
    total = len(tracks)
    return dict(task="location" if localization else "class", frames=len(names), gt=total,
                tracks=len(set(tracks)), hit_tracks=len(set(matched)),
                uncertain=unknown, outside=outside, ignored_predictions=ignored,
                tp=tp, fp=found - tp, fn=total - tp,
                precision=tp / found if found else None, recall=tp / total if total else None,
                f1=2 * tp / (found + total) if total else None,
                map50=metrics["mAP50"] if total and not small else None,
                map50_95=metrics["mAP50_95"] if total and not small else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", action="store_true", help="Evaluate the separate driving course sample")
    args = parser.parse_args()
    data = COURSE_DATA if args.course else DATA
    frames, labels = load_sample(data)
    groups = {"all": list(labels)}
    if not args.course:
        for row in frames:
            groups.setdefault(row["video"].split("_")[0], []).append(row["image"])
    results = []
    for level in ("pytorch_fp32", "openvino_int8"):
        predictions = predict(frames, level, data)
        for clip, names in groups.items():
            for locate in (False, True):
                results.append(dict(level=level, clip=clip, **score(names, labels, predictions, locate)))
    table = pd.DataFrame(results)
    print(table[table["clip"] == "all"].to_string(index=False))
    filename = "course_accuracy.csv" if args.course else "dashcam_accuracy.csv"
    table.to_csv(ROOT_DIR / "reports/benchmark" / filename, index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
