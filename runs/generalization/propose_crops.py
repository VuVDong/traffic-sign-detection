"""Propose traffic sign crops for human/AI review, excluding all evaluation source IDs."""
import csv
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np

WORK = Path("runs/generalization")
DATA = Path("data")
sys.path.insert(0, str(Path("src").resolve()))
from inference_pipeline import ProducerConsumerPipeline, load_export_manifest


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sources():
    reserved = [r for folder in ("roadbuddy_eval", "roadbuddy_test_eval")
                for r in read(DATA / folder / "reviewed_frames.csv")]
    excluded = {r["source"] for r in reserved}
    hashes = [int(r["phash"], 16) for r in reserved]
    seen = set()
    for row in read(WORK / "roadbuddy_index.csv"):
        if (row["source"] in excluded or int(row["distance"]) < 10
                or min((int(row["phash"], 16) ^ h).bit_count() for h in hashes) < 12):
            continue
        path = DATA / "generalization/roadbuddy" / row["file"]
        if (path.parent.resolve() != (DATA / "generalization/roadbuddy/frames").resolve()
                or path.name.split("_")[1] != row["source"] or not path.name.endswith("_frame_3.jpg")):
            raise ValueError(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha in seen or any(sha == r["original_sha256"] for r in reserved):
            continue
        seen.add(sha)
        yield path, sha


def main():
    cv2.setNumThreads(1)
    files = list(sources())
    out = WORK / "proposals"
    out.mkdir(exist_ok=False)
    mf = load_export_manifest(WORK / "export/p2p5_best_wide/export_manifest.json")
    pipe = ProducerConsumerPipeline("p2p5_best_wide", "openvino_int8", .045, queue_size=1, num_requests=3,
                                    tiled=True, manifest=mf)
    tiles, rows = [], []
    frames = (cv2.imread(str(path)) for path, _ in files)
    idx = -1
    for idx, result in enumerate(pipe.stream_frames(frames)):
        assert idx == result.frame_idx
        path, sha = files[idx]
        im = cv2.imread(str(path))
        h, w = im.shape[:2]
        for box, cls, conf in zip(result.boxes, result.class_ids, result.scores):
            if cls in (54, 55):
                continue
            x, y, r, b = map(round, box)
            if min(r-x, b-y) < 9:
                continue
            k = len(rows)
            rows.append(dict(id=k, file=path.name, sha256=sha, x=x, y=y, r=r, b=b,
                             model_class=int(cls), conf=round(float(conf), 5)))
            pad = max(3, round(.24*max(r-x, b-y)))
            roi = im[max(0, y-pad):min(h, b+pad), max(0, x-pad):min(w, r+pad)]
            tile = cv2.copyMakeBorder(cv2.resize(roi, (82, 82)), 18, 0, 0, 0, 0)
            cv2.putText(tile, str(k), (2, 14), 0, .48, (190, 250, 240), 1, cv2.LINE_AA)
            tiles.append(tile)
        if idx % 50 == 0:
            print(idx, len(rows), flush=True)
    assert idx + 1 == len(files) and len(rows) == len(tiles) > 0
    with (out / "proposals.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    while len(tiles) % 12:
        tiles.append(np.zeros_like(tiles[0]))
    for start in range(0, len(tiles), 120):
        block = tiles[start:start+120]
        assert cv2.imwrite(str(out / f"grid{start}.jpg"),
                           np.vstack([np.hstack(block[i:i+12]) for i in range(0, len(block), 12)]))
    print(len(files), len(rows), len({p.name.split("_")[1] for p, _ in files}))


if __name__ == "__main__":
    main()
