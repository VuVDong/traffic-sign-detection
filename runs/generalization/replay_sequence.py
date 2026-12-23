"""Replay a frozen sequence trial from the project root. No project files are written."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

import roadbuddy_video as video
from evaluate_dashcam import COURSE_DATA, DATA, images, load_sample, score
from sequence import Sequence


def run_dev(pipe, folder):
    frames, labels = load_sample(folder)
    demo = Path("reports/demo") / ("course" if folder == COURSE_DATA else "dashcam")
    predictions = {}
    for name in dict.fromkeys(r["video"] for r in frames):
        rows = [r for r in frames if r["video"] == name]
        path = demo / name
        if "video_sha256" in rows[0]:
            video.verify(path, rows[0]["video_sha256"])
        pipe.process_video(path, max_frames=20, draw=False)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise OSError(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        targets = {int(r["frame_index_0"]):r for r in rows}

        def source():
            for _ in range(total):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(path)
                yield frame

        stream = pipe.stream_frames(source())
        try:
            for j, result in enumerate(stream):
                assert result.frame_idx == j
                if j in targets:
                    row = targets[j]
                    assert np.array_equal(result.frame_bgr, next(images([row], folder)))
                    predictions[row["image"]] = np.column_stack(
                        (result.boxes, result.class_ids, result.scores)).tolist()
        finally:
            stream.close()
            cap.release()
    assert len(predictions) == len(frames)
    for small in (False, True):
        yield folder.name, small, score(list(labels), labels, predictions, False, conf=0, small=small)


def run_public(pipe, sample):
    if sample == "a":
        folder = video.ROAD_DATA
        ledger = video.DATA / "roadbuddy_video_a" / "sources.csv"
        video.verify(ledger, "bbeefa59aaffcb6ae5d6883ede42ad78b33a7d0c8c2d6757d76c55063384ab1d")
    else:
        folder = video.ROAD_TEST
        ledger = video.DATA / "roadbuddy_video" / "sources.csv"
        video.verify(ledger, "402b3e3ad6056443ebb5baa78d45f69fc8a1430eaa4298903991517357d0d615")
    frames, labels = video.load_routes(folder)
    predictions = {}
    with ledger.open(encoding="utf-8-sig", newline="") as f:
        for entry in csv.DictReader(f):
            rows = [r for r in frames if r["video"] == entry["video"]]
            print(video.run_clip(pipe, entry, rows, predictions, folder))
    assert len(predictions) == len(frames)
    for group, rows in video.groups(frames):
        small = group == "small"
        names = [r["image"] for r in rows]
        yield group, small, score(names, labels, predictions, False, conf=0, small=small)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=("course", "night", "a", "b"))
    sample = parser.parse_args().sample
    model = Sequence()
    if sample in ("course", "night"):
        results = run_dev(model, COURSE_DATA if sample == "course" else DATA)
        reference = "dev"
    else:
        results = run_public(model, sample)
        reference = sample
    trial = Path(__file__).with_name("sequence_trial")
    with (trial / f"{reference}.csv").open(encoding="utf8") as f:
        records = {(r["group"],r["small"]):r for r in csv.DictReader(f)}
    for group, small, stats in results:
        counts = {key:stats[key] for key in ("tp","fp","fn","tracks","hit_tracks","frames")}
        print(group, small, counts)
        assert all(int(records[group,str(small)][k]) == v for k,v in counts.items())
