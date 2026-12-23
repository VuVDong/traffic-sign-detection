"""Run the public PHENIKAA rain sample from the project root, with a new output directory."""
import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np
import psutil

import roadbuddy_video as video
from evaluate_dashcam import LIGHTS
from sequence import Sequence
from sign_verifier import load_verifier, patch

DATA = Path("data/generalization/phenikaa")
WORK = video.MODEL.parent


def read(name, digest):
    path = DATA / name
    video.verify(path, digest)
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def save(path, rows):
    with path.open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def veto(result, verifier):
    idx = np.flatnonzero(~np.isin(result.class_ids, list(LIGHTS)))
    if not len(idx):
        return
    crops = np.stack([patch(result.frame_bgr, result.boxes[i]) for i in idx])
    probs = verifier([crops])[0]
    if probs.shape != (len(idx), 83) or not np.isfinite(probs).all():
        raise ValueError("Invalid contrast classifier output")
    keep = np.ones(len(result.scores), dtype=bool)
    keep[idx] = (probs.argmax(1) == result.class_ids[idx]) | (probs.max(1) < .8)
    result.boxes = result.boxes[keep]
    result.class_ids = result.class_ids[keep]
    result.scores = result.scores[keep]


def frames(rows):
    for row in rows:
        im = cv2.imread(str(DATA / row["file"]))
        if im is None or im.shape != (1536, 1920, 3):
            raise ValueError(row["file"])
        yield im


def run(pipe, rows, verifier=None):
    pred = {}
    stream = pipe.stream_frames(frames(rows))
    start = time.perf_counter()
    try:
        for n, result in enumerate(stream, 1):
            assert result.frame_idx == n - 1
            if verifier is not None:
                veto(result, verifier)
            name = rows[n - 1]["image"]
            if name:
                pred[name] = np.column_stack((result.boxes * (1280 / 1920),
                                              result.class_ids, result.scores)).tolist()
    finally:
        stream.close()
    elapsed = time.perf_counter() - start
    assert n == len(rows) and len(pred) == sum(bool(r["image"]) for r in rows)
    return pred, elapsed


def main(out):
    video.verify(video.MODEL, "513094e16ce97c6343603688e86d0a36bd8c760ef69c1f9e0e9374a33a3195df")
    video.verify(WORK / "sequence.py", "4c93dae12a07a90970929f293f86ec1ec5681b1d7dedf5c83644fd13d146d5d0")
    ledger = read("ledger.csv", "6eef35fdf3386d48d9e9f65fbe565a43f28548ad4fa03d526c64f217270e66fb")
    reviews = read("review.csv", "b9d0d25bb051f5865635ded4bd986b9519b257d638b99d0b98347e453023af2e")
    labels = {r["image"]: [] for r in ledger if r["image"]}
    assert len(ledger) == 407 and len(labels) == 51 and len(reviews) == 63
    for row in ledger:
        video.verify(DATA / row["file"], row["sha256"])
    for r in reviews:
        box = [int(r[k]) * (1280 / 1920) for k in ("x1", "y1", "x2", "y2")]
        labels[r["image"]].append((r["track"], [*box, int(r["class_id"])]))
    xml = WORK / "verifier_contrast/classifier.xml"
    video.verify(xml, "9ac090ee20120dfbfee0c4c8ae9a5b425718375ee089392cc56639cfac6cf622")
    video.verify(xml.with_suffix(".bin"), "34fce97da0692c8bd5a6203a8bab7b339a7d28b20bf1584b52f8bb156bf13f5b")
    contrast = load_verifier(xml.resolve())
    out.mkdir(exist_ok=False)
    stats, boxes = [], []
    for mode in ("yolo26n", "video_selected", "sequence", "veto"):
        temporal = mode in ("sequence", "veto")
        if temporal:
            pipe = Sequence()
        else:
            selected = mode == "video_selected"
            pipe = video.ProducerConsumerPipeline(
                mode, "openvino_int8", video.CONF if selected else .25,
                manifest=video.load_export_manifest(video.MODEL) if selected else None,
                num_requests=6 if selected else 4, queue_size=1)
        for view, gt, tracks in (("rain", 9, 1), ("cross", 35, 3), ("cross_right", 13, 2)):
            if temporal and view == "cross_right":
                continue
            rows = [r for r in ledger if r["view"] == view]
            front = view != "cross_right"
            if front:
                assert [int(r["idx"]) for r in rows] == list(range(200))
                run(pipe, rows[:12], contrast if mode == "veto" else None)
            busy = psutil.cpu_percent(interval=.5)
            battery = psutil.sensors_battery()
            pred, seconds = run(pipe, rows, contrast if mode == "veto" else None)
            for k, values in pred.items():
                for x, y, u, v, c, s in values:
                    if c not in LIGHTS:
                        boxes.append(dict(mode=mode, image=k, x1=x, y1=y, x2=u, y2=v, class_id=int(c), score=s))
            for small in (False, True):
                z = video.score(list(pred), labels, pred, False, conf=0, small=small)
                if not small:
                    assert z["gt"] == gt and z["tracks"] == tracks and z["tp"] + z["fn"] == gt
                stats.append(dict(mode=mode, view=view, small=small, processed=len(rows),
                                  seconds=seconds if front else None, fps=len(rows)/seconds if front else None,
                                  busy_before=busy, plugged=battery.power_plugged if battery else None,
                                  **{k:v for k,v in z.items() if not k.startswith("map")}))
            print(mode, view, stats[-2]["hit_tracks"], stats[-2]["tp"], stats[-2]["fp"], flush=True)
    save(out / "scores.csv", stats)
    if boxes:
        save(out / "predictions.csv", boxes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
