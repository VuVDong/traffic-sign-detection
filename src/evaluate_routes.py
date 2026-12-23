"""Evaluate a fixed OpenVINO candidate on the independently annotated, sparse RoadBuddy sample."""
import argparse
import csv
import hashlib
import time
from pathlib import Path

from evaluate_dashcam import ROAD_DATA, ROAD_TEST, images, load_sample, predict, score
from inference_pipeline import SHORT_QUEUE_REQUESTS, ProducerConsumerPipeline, load_export_manifest


def load_routes(folder=ROAD_DATA):
    source, frames_hash, labels_hash = {
        ROAD_DATA: ("roadbuddy", "3e1dbcedcec518938c23d0b7d25f0cdcfef7bffc1098fb51b0e80e8f43b83576",
                    "317eefaaf3c763beb2c1d1cd4b9bfb48339ba143710d7816b3fca806bed9f233"),
        ROAD_TEST: ("rb_test", "d6aea1becfb11f566e91db8daa747549fa762ae6e8987aabf712eda578b6b038",
                    "0a0ad4d744269b4346cefc446b6ff86d8e3cfd5ca1cca3dd54ecd2bdb6013bdc"),
    }[folder]
    for name, digest in (("reviewed_frames.csv", frames_hash), ("review.csv", labels_hash)):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed review protocol: {name}")
    frames, labels = load_sample(folder)
    for row in frames:
        name = f'{row["video"]}_frame_{row["frame_index_0"]}.jpg'
        src = folder.parent / "generalization" / source / "frames" / name
        if hashlib.sha256(src.read_bytes()).hexdigest() != row["original_sha256"]:
            raise ValueError(f"Changed source {src}")
    return frames, labels


def groups(frames):
    yield "street_all", frames
    yield "day_all", [r for r in frames if r["group"] != "night"]
    for group in sorted({r["group"] for r in frames}):
        yield group, [r for r in frames if r["group"] == group]
    yield "small", frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--conf", required=True, type=float)
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--second", action="store_true", help="Score the separate RoadBuddy B holdout")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not .001 <= args.conf <= 1:
        parser.error("conf must be in [0.001, 1]")
    folder = ROAD_TEST if args.second else ROAD_DATA
    frames, labels = load_routes(folder)
    manifest = load_export_manifest(args.manifest)
    level = "openvino_int8"
    opts = dict(model=args.model, tiled=args.tiled, manifest=manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        pred = predict(frames, level, folder, **opts)
        pipe = ProducerConsumerPipeline(args.model, level, args.conf, queue_size=1,
                                        num_requests=SHORT_QUEUE_REQUESTS.get(args.model, 4),
                                        tiled=args.tiled, manifest=manifest)
        list(pipe.stream_frames(images(frames[:12], folder)))
        writer = None
        for group, subset in groups(frames):
            names = [r["image"] for r in subset]
            stats = score(names, labels, pred, False, conf=args.conf, small=group == "small")
            # The source provides sampled images. This timing includes PNG reads, SHA and decode.
            start = time.perf_counter()
            n = sum(1 for _ in pipe.stream_frames(images(subset, folder)))
            elapsed = time.perf_counter() - start
            if n != len(names):
                raise RuntimeError("Incomplete throughput measurement")
            recall = stats["hit_tracks"] / stats["tracks"] if stats["tracks"] else None
            row = dict(model=args.model, level=level, conf=args.conf, tiled=args.tiled, group=group,
                       nreq=pipe.num_requests, queue_size=pipe.queue_size,
                       clips=len({r["video"] for r in subset}), sources=len({r["source"] for r in subset}),
                       track_recall=recall, png_fps=n / elapsed, **stats)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(group, stats["hit_tracks"], stats["tracks"], stats["precision"], round(n / elapsed, 2))


if __name__ == "__main__":
    main()
