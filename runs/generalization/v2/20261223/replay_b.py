"""Recover missing RoadBuddy B predictions with the frozen three-frame context."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "runs/generalization")
import roadbuddy_video as video
from sequence import Sequence


def main():
    folder = video.DATA / "roadbuddy_video"
    ledger = folder / "sources.csv"
    video.verify(ledger, "402b3e3ad6056443ebb5baa78d45f69fc8a1430eaa4298903991517357d0d615")
    frames, labels = video.load_routes(video.ROAD_TEST)
    pipe = Sequence()
    predictions = {}
    processed = 0
    with ledger.open(encoding="utf-8-sig", newline="") as f:
        entries = list(csv.DictReader(f))
    for entry in entries:
        path = folder / (entry["video"] + ".mp4")
        video.verify(path, entry["sha256"])
        rows = [r for r in frames if r["video"] == entry["video"]]
        assert [int(r["frame_index_0"]) for r in rows] == list(range(7))
        total = int(entry["frames"])
        cap = cv2.VideoCapture(str(path))
        cursor = 0
        try:
            for j, (row, png) in enumerate(zip(rows, video.images(rows, video.ROAD_TEST), strict=True)):
                target = j * (total - 1) // 6
                first = max(target - 3, 0)
                assert first >= cursor
                while cursor < first:
                    if not cap.grab():
                        raise ValueError(f"Cannot skip frame {cursor} in {path.name}")
                    cursor += 1
                window = []
                while cursor <= target:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Cannot decode frame {cursor} in {path.name}")
                    window.append(frame)
                    cursor += 1
                # Reset the history across gaps in the sampled stream.
                results = list(pipe.stream_frames(iter(window)))
                assert [r.frame_idx for r in results] == list(range(len(window)))
                processed += len(results)
                result = results[-1]
                jpg = cv2.imread(str(video.DATA / "rb_test/frames" / f'{entry["video"]}_frame_{j}.jpg'))
                assert result.frame_bgr.shape == jpg.shape and cv2.absdiff(result.frame_bgr, jpg).mean() < 2
                h, w = jpg.shape[:2]
                width = round(w * 720 / h)
                offset = (1280 - width) // 2
                assert np.array_equal(cv2.resize(jpg, (width, 720), interpolation=cv2.INTER_AREA),
                                      png[:, offset:offset+width])
                boxes = result.boxes * (720 / h)
                boxes[:, [0, 2]] += offset
                predictions[row["image"]] = np.column_stack((boxes, result.class_ids, result.scores)).tolist()
            assert cursor == total and not cap.grab()
        finally:
            cap.release()
    assert len(entries) == 25 and len(predictions) == len(frames) == 175 and processed == 625
    with Path(__file__).with_name("b_predictions.json").open("x", encoding="utf-8") as f:
        json.dump(predictions, f, allow_nan=False)
    score_predictions(frames, labels, predictions)


def score_predictions(frames, labels, predictions):
    with Path("reports/scene_review/roadbuddy_camera_days.csv").open(encoding="utf-8-sig") as f:
        days = {(r["sample"], r["video"]): r["overlay_day"] for r in csv.DictReader(f)}
    seen = {day for (sample, _), day in days.items() if sample == "A"}
    strata = {key: [] for key in ("same_overlay_day", "different_overlay_day")}
    for row in frames:
        key = "same_overlay_day" if days["B", row["video"]] in seen else "different_overlay_day"
        strata[key].append(row)
    assert [len(rows) for rows in strata.values()] == [147, 28]
    records = []
    for mode, conf, table in (
        ("PA1", .275, video.OUT / "roadbuddy_b_video_accuracy.csv"),
        ("Sequence", 0, Path("runs/generalization/sequence_trial/b.csv")),
    ):
        with table.open(encoding="utf-8-sig", newline="") as f:
            reference = {r["group"]: r for r in csv.DictReader(f)}
        for group, subset in [*video.groups(frames), *strata.items()]:
            stats = video.score([r["image"] for r in subset], labels, predictions, False,
                                conf=conf, small=group == "small")
            # The shared scorer computes COCO AP before applying the operating threshold.
            del stats["map50"], stats["map50_95"]
            matches = "" if group in strata else all(stats[k] == int(reference[group][k]) for k in
                          ("tp", "fp", "fn", "tracks", "hit_tracks", "ignored_predictions", "frames"))
            records.append(dict(mode=mode, group=group, matches_v1=matches, **stats))
            print(mode, group, matches, stats["tp"], stats["fp"], stats["fn"], flush=True)
    with Path(__file__).with_name("b_counts.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
