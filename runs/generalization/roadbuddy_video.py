"""Run the frozen protocol at source resolution from the project root."""
import argparse
import csv
import hashlib
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import psutil

sys.path.insert(0, "src")
from evaluate_routes import ROAD_DATA, ROAD_TEST, groups, load_routes
from evaluate_dashcam import images, score
from inference_pipeline import ProducerConsumerPipeline, load_export_manifest

DATA = Path("data/generalization")
MODEL = Path("runs/generalization/video_selected.json")
OUT = Path("reports/benchmark")
CONF = 0.275


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Digest mismatch: {path}")


def run_clip(pipe, entry, rows, predictions, folder):
    media, source = ("roadbuddy_video", "rb_test") if folder == ROAD_TEST else ("roadbuddy_video_a", "roadbuddy")
    path = DATA / media / (entry["video"] + ".mp4")
    verify(path, entry["sha256"])
    total = int(entry["frames"])
    assert [int(r["frame_index_0"]) for r in rows] == list(range(7))
    indices = [j * (total - 1) // 6 for j in range(7)]
    if folder == ROAD_DATA:
        # The seven reference JPEGs in A are not uniformly spaced.
        alignment = Path(__file__).with_name("a_video_nearest.csv")
        verify(alignment, "9ac5a46bdb624da09c7a23153b98442a661c57ab0e38ca1474c82698d27e393e")
        with alignment.open(encoding="utf8", newline="") as f:
            mapping = [r for r in csv.DictReader(f) if r["video"] == entry["video"]]
        assert [int(r["sample"]) for r in mapping] == list(range(7))
        indices = [int(r["idx"]) for r in mapping]
    assert len(set(indices)) == 7 and indices == sorted(indices) and 0 <= indices[0] < indices[-1] < total
    selected, latency, starts = {}, [], deque()
    busy = psutil.cpu_percent(interval=0.5)
    battery = psutil.sensors_battery()
    pipe.process_video(path, max_frames=20, draw=False)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(path)

    def feed():
        while True:
            start = time.perf_counter()
            ok, image = cap.read()
            if not ok:
                break
            starts.append(start)
            yield image

    stream = pipe.stream_frames(feed())
    start = time.perf_counter()
    try:
        for result in stream:
            assert result.frame_idx == len(latency)
            latency.append((time.perf_counter() - starts.popleft()) * 1000)
            if result.frame_idx in indices:
                selected[result.frame_idx] = result
        elapsed = time.perf_counter() - start
    finally:
        stream.close()
        cap.release()
    assert len(latency) == total and len(selected) == 7
    errors = []
    for index, row, png in zip(indices, rows, images(rows, folder)):
        res = selected[index]
        name = f'{entry["video"]}_frame_{row["frame_index_0"]}.jpg'
        jpg = cv2.imread(str(DATA / source / "frames" / name))
        h, w = jpg.shape[:2]
        assert res.frame_bgr.shape == jpg.shape
        errors.append(float(cv2.absdiff(res.frame_bgr, jpg).mean()))
        width = round(w * 720 / h)
        offset = (1280 - width) // 2
        assert np.array_equal(cv2.resize(jpg, (width, 720), interpolation=cv2.INTER_AREA),
                              png[:, offset:offset+width])
        boxes = res.boxes * (720 / h)
        boxes[:, [0, 2]] += offset
        predictions[row["image"]] = np.column_stack((boxes, res.class_ids, res.scores)).tolist()
    assert max(errors) < 2, (path, errors)
    return dict(video=entry["video"], group=entry["group"], source=entry["source"],
                frames=total, seconds=elapsed, fps=total/elapsed, p95_ms=np.percentile(latency, 95),
                busy_before=busy, plugged=battery.power_plugged if battery else None,
                max_jpeg_mae=max(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", choices=["a", "b"], default="b")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    folder = ROAD_TEST if args.sample == "b" else ROAD_DATA
    prefix = f"roadbuddy_{args.sample}_video"
    verify(MODEL, "513094e16ce97c6343603688e86d0a36bd8c760ef69c1f9e0e9374a33a3195df")
    if folder == ROAD_TEST:
        ledger = DATA / "roadbuddy_video" / "sources.csv"
        verify(ledger, "402b3e3ad6056443ebb5baa78d45f69fc8a1430eaa4298903991517357d0d615")
    else:
        ledger = DATA / "roadbuddy_video_a" / "sources.csv"
        verify(ledger, "bbeefa59aaffcb6ae5d6883ede42ad78b33a7d0c8c2d6757d76c55063384ab1d")
    with ledger.open(encoding="utf-8-sig", newline="") as f:
        entries = list(csv.DictReader(f))
    frames, labels = load_routes(folder)
    assert len(entries)*7 == len(frames) and {e["video"] for e in entries} == {r["video"] for r in frames}
    pipe = ProducerConsumerPipeline("video_selected", "openvino_int8", async_ov=True,
                                    manifest=load_export_manifest(MODEL), num_requests=6,
                                    queue_size=1, conf_thres=CONF)
    predictions, speed = {}, []
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{prefix}_speed.csv").open("x", newline="", encoding="utf8") as f:
        for entry in entries:
            rows = [r for r in frames if r["video"] == entry["video"]]
            assert all((r["source"], r["group"]) == (entry["source"], entry["group"]) for r in rows)
            stats = run_clip(pipe, entry, rows, predictions, folder)
            if not speed:
                writer = csv.DictWriter(f, fieldnames=stats)
                writer.writeheader()
            writer.writerow(stats)
            f.flush()
            speed.append(stats)
            print(len(speed), stats["group"], round(stats["fps"], 2), stats["max_jpeg_mae"])
    assert len(predictions) == len(frames)
    with (args.out / f"{prefix}_accuracy.csv").open("x", newline="", encoding="utf8") as f:
        for i, (group, rows) in enumerate(groups(frames)):
            result = score([r["image"] for r in rows], labels, predictions, False,
                           conf=CONF, small=group == "small")
            result = {k:v for k,v in result.items() if not k.startswith("map")}
            clips = [s for s in speed if s["video"] in {r["video"] for r in rows}]
            n = sum(s["frames"] for s in clips)
            row = dict(group=group, **result, video_frames=n,
                       fps=n / sum(s["seconds"] for s in clips))
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            print(row)


if __name__ == "__main__":
    main()
