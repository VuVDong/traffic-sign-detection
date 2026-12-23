"""Replay the two public front-camera clips and compare with the saved experiment."""
from collections import deque
import csv

import cv2
import numpy as np

import phenikaa_eval as pe
from rain_trial import RainTrial, select


def check_filter():
    history = deque(maxlen=5)
    box = np.array([[0, 0, 12, 12]], np.float32)
    p = np.zeros((1, 83), np.float32)
    p[0, 2] = .99

    def count(x=box, cls=2, score=.01):
        return len(select(x, np.array([score]), np.array([cls]), p, history)[0])

    assert count() == 0 and count() == 1
    assert count(box + 50) == 0 and count(cls=3) == 0
    for _ in range(5):
        select(box[:0], np.empty(0), np.array([], int), p[:0], history)
    assert count() == 0 and count(cls=3, score=.6) == 1
    try:
        select(box, np.array([.5]), np.array([2]), p[:, :82], history)
    except ValueError:
        return
    raise AssertionError("Expected rejection of invalid verifier shape")


def replay():
    ledger = pe.read("ledger.csv", "6eef35fdf3386d48d9e9f65fbe565a43f28548ad4fa03d526c64f217270e66fb")
    refs = pe.read("review.csv", "b9d0d25bb051f5865635ded4bd986b9519b257d638b99d0b98347e453023af2e")
    labels = {r["image"]: [] for r in ledger if r["image"]}
    for r in refs:
        box = [int(r[k]) * (1280 / 1920) for k in ("x1", "y1", "x2", "y2")]
        labels[r["image"]].append((r["track"], [*box, int(r["class_id"])]))
    with (pe.WORK / "sequence_trial/rain/replay.csv").open(encoding="utf8", newline="") as f:
        expected = {(r["view"], r["small"]): r for r in csv.DictReader(f)}
    pipe = RainTrial()
    for view in ("rain", "cross"):
        rows = [r for r in ledger if r["view"] == view]
        assert [int(r["idx"]) for r in rows] == list(range(200))
        for r in rows:
            pe.video.verify(pe.DATA / r["file"], r["sha256"])
        pe.run(pipe, rows[:12])
        pred, seconds = pe.run(pipe, rows)
        for small in (False, True):
            z = pe.video.score(list(pred), labels, pred, False, conf=0, small=small)
            ref = expected[view, str(small)]
            assert all(z[k] == int(ref[k]) for k in ("frames", "gt", "tracks", "hit_tracks", "tp", "fp", "fn"))
        print(view, len(rows), round(len(rows)/seconds, 2), "frames/s, both checks passed")


if __name__ == "__main__":
    cv2.setNumThreads(2)
    check_filter()
    replay()
